"""Collect broad HN story candidates and add constrained Teacher silver relevance labels."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.prepare import API, atomic_write, clean_html, fetch_json, json_bytes, load_cli_config, project_path
from lib.api.teacher import STORY_INPUT_HASH_VERSION, story_input_hash
from lib.cli.helpers import write_json
from lib.ml.sentiment import CHOICES


def story_record(hit):
    story_id = str(hit.get("objectID") or hit.get("id") or "")
    title = clean_html(hit.get("title"))
    text = clean_html(hit.get("story_text") or hit.get("text"))
    stamp = hit.get("created_at_i")
    if not story_id.isdecimal() or not title or type(stamp) is not int:
        return None
    return {
        "id": story_id, "published_at": datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(),
        "title": title, "text": text, "url": f"https://news.ycombinator.com/item?id={story_id}",
        "source": "hacker_news",
    }


def snapshot_candidates(path):
    records = []
    for story in json.loads(path.read_text(encoding="utf-8")):
        comments = story.get("comments") or []
        if not comments:
            continue
        row = story_record({
            "id": comments[0]["story_id"], "title": story["title"],
            "text": story.get("description", ""), "created_at_i": int(datetime.fromisoformat(story["date"]).timestamp()),
        })
        if row is not None:
            records.append(row)
    return records


def split_roles(records, seed, validation_fraction=0.2):
    groups = {}
    for row in records:
        groups.setdefault(row["label"], []).append(row)
    for label, rows in groups.items():
        if len(rows) < 2:
            raise ValueError(f"Story class {label} needs at least two examples for a disjoint holdout")
        rows.sort(key=lambda row: hashlib.sha256(f"{seed}:split:{row['id']}".encode()).digest())
        holdout = min(len(rows) - 1, max(1, round(len(rows) * validation_fraction)))
        for index, row in enumerate(rows):
            row["split"] = "holdout" if index < holdout else "train"


def collect(config):
    timeout = int(config["request_timeout"])
    start = int(datetime.fromisoformat(config["start"]).timestamp())
    end = int(datetime.fromisoformat(config["end"]).timestamp())
    saved = snapshot_candidates(project_path(config["output"]))
    saved_ids = {row["id"] for row in saved}
    candidates = {}
    for page in range(int(config["story_pages"])):
        query = {
            "tags": "story", "hitsPerPage": 100, "page": page,
            "numericFilters": f"created_at_i>={start},created_at_i<{end}",
        }
        from urllib.parse import urlencode
        response = fetch_json(f"{API}/search_by_date?{urlencode(query)}", timeout=timeout)
        for hit in response["hits"]:
            row = story_record(hit)
            if row is not None and row["id"] not in saved_ids:
                candidates[row["id"]] = row
        time.sleep(0.1)
    seed = config["story_selection_version"]
    broad = sorted(candidates.values(),
                   key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
    broad = broad[:int(config["story_broad_limit"])]
    records = sorted(saved + broad, key=lambda row: row["id"])
    for row in records:
        row["entity"] = config["entity"]
        digest = hashlib.sha256(f"{seed}:initial:{row['id']}".encode()).digest()
        row["split"] = "holdout" if digest[0] < 52 else "train"
    if not {row["split"] for row in records} == {"train", "holdout"}:
        raise ValueError("The broad story sample did not produce both initial splits")
    output = project_path(config["story_raw_output"])
    atomic_write(output, json_bytes(records))
    return {"output": str(output), "stories": len(records), "comment_snapshot_stories": len(saved)}


def add_origins(records, snapshot_ids):
    for row in records:
        row["origin"] = "comment_snapshot" if row["id"] in snapshot_ids else "broad_hn"


def origin_summary(records):
    groups = {}
    for row in records:
        groups.setdefault(row["origin"], []).append(row)
    return {
        origin: {
            "stories": len(rows),
            "classes": dict(Counter(row["label"] for row in rows)),
            "splits": {f"{split}:{label}": count for (split, label), count in Counter(
                (row["split"], row["label"]) for row in rows).items()},
            "min_published_at": min(row["published_at"] for row in rows),
            "max_published_at": max(row["published_at"] for row in rows),
        }
        for origin, rows in sorted(groups.items())
    }


def label(config):
    source = project_path(config["story_raw_output"])
    raw = source.read_bytes()
    records = json.loads(raw)
    teacher_url = config["teacher_url"].rstrip("/")
    timeout = int(config["request_timeout"])
    teacher = fetch_json(teacher_url + "/metadata", timeout=timeout)
    revision = teacher["revision"]
    aliases = config.get("aliases", [])
    identity = {
        "revision": revision, "source_sha256": hashlib.sha256(raw).hexdigest(),
        "entity": config["entity"], "aliases": aliases, "input_hash_version": STORY_INPUT_HASH_VERSION,
    }
    cache_path = project_path(config["story_label_cache"])
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if any(cache.get(key) != value for key, value in identity.items()):
            raise ValueError("Story label cache identity mismatch; use a new label cache")
    else:
        cache = {**identity, "labels": {}}
    by_id = {row["id"]: row for row in records}
    for row in records:
        digest = story_input_hash(config["entity"], row, aliases)
        saved = cache["labels"].get(row["id"])
        if saved is not None and saved.get("input_hash") != digest:
            raise ValueError(f"Stale cached story label for {row['id']}")
    pending = [row for row in records if row["id"] not in cache["labels"]]
    batch_size = int(config["label_batch_size"])
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        response = fetch_json(teacher_url + "/stories/label", timeout=max(timeout, 1200), body={
            "entity": config["entity"], "aliases": aliases, "items": batch,
        })
        if response["revision"] != revision:
            raise ValueError("Teacher revision changed during story labelling")
        for item in response["items"]:
            row = by_id[item["story_id"]]
            if item["input_hash"] != story_input_hash(config["entity"], row, aliases):
                raise ValueError("Teacher returned a mismatched story input hash")
            cache["labels"][row["id"]] = {
                "probabilities": item["probabilities"], "input_hash": item["input_hash"],
            }
        atomic_write(cache_path, json_bytes(cache))
    counts = Counter()
    for row in records:
        saved = cache["labels"][row["id"]]
        probabilities = saved["probabilities"]
        name = CHOICES[max(range(len(CHOICES)), key=probabilities.__getitem__)]
        if name not in {"C", "F"}:
            raise ValueError("Story Teacher returned a non-relevance class")
        row.update(label=name, label_probabilities=probabilities, label_entity=config["entity"],
                   label_source=revision, label_input_hash=saved["input_hash"],
                   label_hash_version=STORY_INPUT_HASH_VERSION)
        counts[name] += 1
    snapshot_ids = {row["id"] for row in snapshot_candidates(project_path(config["output"]))}
    add_origins(records, snapshot_ids)
    split_roles(records, config["story_selection_version"], float(config.get("validation_fraction", 0.2)))
    records.sort(key=lambda row: row["id"])
    output = project_path(config["story_output"])
    payload = json_bytes(records)
    atomic_write(output, payload)
    metadata = {
        "dataset_kind": "teacher_silver_story_relevance", "entity": config["entity"],
        "source_api": API, "stories": len(records), "classes": dict(counts),
        "splits": dict(Counter((row["split"], row["label"]) for row in records)),
        "origins": origin_summary(records),
        "teacher_revision": revision, "sha256": hashlib.sha256(payload).hexdigest(),
        "selection": "Comment-snapshot stories and broad HN candidates are all classified by Teacher C/F; broad candidates are sampled by SHA-256 without entity query.",
        "limitation": "Title and HN self-text only; external articles are not fetched. Broad candidates come from configured chronological pages rather than the full window, so origin and class can be correlated. Enriched Teacher silver sample, not live prevalence or human gold.",
    }
    metadata["splits"] = {f"{split}:{name}": count for (split, name), count in metadata["splits"].items()}
    atomic_write(output.with_suffix(".metadata.json"), json_bytes(metadata))
    return {"output": str(output), "stories": len(records), "classes": dict(counts),
            "splits": metadata["splits"]}


def main():
    _, config = load_cli_config(Path(__file__).with_name("prepare.yaml"))
    operation = config.get("story_operation", "all")
    if operation not in {"collect", "label", "all"}:
        raise ValueError("story_operation must be collect, label or all")
    result = collect(config) if operation in {"collect", "all"} else {"status": "cached"}
    if operation in {"label", "all"}:
        result = label(config)
    write_json(result)


if __name__ == "__main__":
    main()
