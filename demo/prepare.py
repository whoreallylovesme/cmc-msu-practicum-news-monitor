"""Build a reproducible, teacher-labelled Hacker News snapshot."""

import copy
import hashlib
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.api.teacher import INPUT_HASH_VERSION, input_hash
from lib.cli.helpers import load_cli_config, write_json
from lib.ml.fingerprints import LABEL_CONTEXT_FIELDS, label_context_fingerprint
from lib.ml.sentiment import CHOICES

API = "https://hn.algolia.com/api/v1"


class TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"p", "br", "div", "li", "tr"}:
            self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def clean_html(value):
    parser = TextParser()
    parser.feed(value or "")
    return " ".join("".join(parser.parts).split())


def fetch_json(url, *, timeout, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = Request(url, data=data, headers={
        "Accept": "application/json", "Content-Type": "application/json",
        "User-Agent": "kubernetes-news-monitor/1.0",
    })
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def select_stories(hits, *, limit, minimum_comments):
    unique = {}
    for hit in hits:
        story_id = str(hit.get("objectID") or "")
        comments = hit.get("num_comments")
        if story_id.isdecimal() and type(comments) is int and comments >= minimum_comments:
            current = unique.get(story_id)
            if current is None or comments > current["num_comments"]:
                unique[story_id] = hit
    return sorted(unique.values(), key=lambda hit: (-hit["num_comments"], int(hit["objectID"])))[:limit]


def flatten_story(story):
    story_id = str(story["id"])
    title = clean_html(story.get("title"))
    date = datetime.fromtimestamp(story["created_at_i"], tz=timezone.utc).isoformat()
    rows = []
    pending = [(child, story_id, None) for child in reversed(story.get("children") or [])]
    while pending:
        node, parent_id, parent_text = pending.pop()
        text = clean_html(node.get("text"))
        for child in reversed(node.get("children") or []):
            pending.append((child, str(node["id"]), text or None))
        if not text or not 25 <= len(text) <= 1500 or len(parent_text or "") > 1800:
            continue
        rows.append({
            "id": str(node["id"]), "story_id": story_id, "parent_id": str(parent_id),
            "published_at": datetime.fromtimestamp(node["created_at_i"], tz=timezone.utc).isoformat(),
            "story_title": title, "text": text, "parent_text": parent_text,
            "url": f"https://news.ycombinator.com/item?id={node['id']}", "source": "hacker_news",
        })
    return {
        "title": title, "date": date,
        "url": f"https://news.ycombinator.com/item?id={story_id}",
        "comments": sorted(rows, key=lambda row: (row["published_at"], int(row["id"]))),
    }


def select_comments(stories, *, limit, seed):
    selected = copy.deepcopy(stories)
    identifiers = [row["id"] for story in selected for row in story["comments"]]
    if len(identifiers) > limit:
        identifiers = sorted(identifiers, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).digest())[:limit]
    keep = set(identifiers)
    result = []
    for story in selected:
        story["comments"] = [row for row in story["comments"] if row["id"] in keep]
        if story["comments"]:
            result.append(story)
    return sorted(result, key=lambda story: (story["date"], story["comments"][0]["story_id"]))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def collect(config):
    timeout = int(config["request_timeout"])
    start = int(datetime.fromisoformat(config["start"]).timestamp())
    end = int(datetime.fromisoformat(config["end"]).timestamp())
    hits = []
    for term in [config["entity"], *config.get("aliases", [])]:
        query = urlencode({
            "query": term, "tags": "story", "hitsPerPage": 100,
            "numericFilters": f"created_at_i>={start},created_at_i<{end}",
        })
        hits.extend(fetch_json(f"{API}/search?{query}", timeout=timeout)["hits"])
    selected = select_stories(hits, limit=int(config["story_limit"]),
                              minimum_comments=int(config["minimum_story_comments"]))
    if not selected:
        raise ValueError("No Hacker News stories match the configured window")
    stories = []
    for hit in selected:
        stories.append(flatten_story(fetch_json(f"{API}/items/{hit['objectID']}", timeout=timeout)))
        time.sleep(0.1)
    stories = select_comments(stories, limit=int(config["comment_limit"]), seed=config["selection_version"])
    if not stories:
        raise ValueError("The selected discussions contain no usable comments")
    rows = [row for story in stories for row in story["comments"]]
    raw = json_bytes(stories)
    output = project_path(config["raw_output"])
    atomic_write(output, raw)
    weeks = Counter()
    for row in rows:
        published = datetime.fromisoformat(row["published_at"])
        monday = published.date().fromordinal(published.date().toordinal() - published.weekday())
        weeks[monday.isoformat()] += 1
    metadata = {
        "dataset_kind": "public_discussion_snapshot", "source_api": API,
        "entity": config["entity"], "aliases": config.get("aliases", []),
        "window": {"start_inclusive": config["start"], "end_exclusive": config["end"]},
        "selection": {
            "version": config["selection_version"], "stories": "most_commented_first_100_hits_per_term",
            "story_limit": config["story_limit"], "comment_cap": "global_sha256",
            "comment_limit": config["comment_limit"],
        },
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "thread_count": len(stories), "comment_count": len(rows),
        "min_comment_date": min(row["published_at"] for row in rows),
        "max_comment_date": max(row["published_at"] for row in rows),
        "weekly_comment_counts": dict(sorted(weeks.items())),
        "limitation": "Purposive public HN sample; labels added later are model-generated silver, not human gold.",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    atomic_write(output.with_suffix(".metadata.json"), json_bytes(metadata))
    return output


def validate_cached_labels(cache, rows, entity, aliases):
    hashes = {}
    for row in rows:
        digest = input_hash(entity, row, aliases)
        saved = cache["labels"].get(row["id"])
        if saved is not None and saved.get("input_hash") != digest:
            raise ValueError("Cached label input hash mismatch; use a new label cache")
        hashes[row["id"]] = digest
    return hashes


def label(config):
    source = project_path(config["raw_output"])
    raw = source.read_bytes()
    metadata = json.loads(source.with_suffix(".metadata.json").read_text())
    raw_digest = hashlib.sha256(raw).hexdigest()
    if raw_digest != metadata["sha256"]:
        raise ValueError("Raw snapshot SHA-256 mismatch")
    stories = json.loads(raw)
    teacher_url = config["teacher_url"].rstrip("/")
    timeout = int(config["request_timeout"])
    teacher = fetch_json(teacher_url + "/metadata", timeout=timeout)
    revision = teacher["revision"]
    aliases = config.get("aliases", [])
    identity = {
        "revision": revision, "source_sha256": raw_digest, "entity": config["entity"],
        "aliases": aliases, "input_hash_version": INPUT_HASH_VERSION,
    }
    cache_path = project_path(config["label_cache"])
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        if any(cache.get(key) != value for key, value in identity.items()):
            raise ValueError("Label cache identity mismatch; use a new label cache")
    else:
        cache = {**identity, "labels": {}}
    rows = [row for story in stories for row in story["comments"]]
    hashes = validate_cached_labels(cache, rows, config["entity"], aliases)
    batch_size = int(config["label_batch_size"])
    pending = [row for row in rows if row["id"] not in cache["labels"]]
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        response = fetch_json(teacher_url + "/label", timeout=max(timeout, 1200), body={
            "entity": config["entity"], "aliases": aliases, "items": batch,
        })
        if response["revision"] != revision:
            raise ValueError("Teacher revision changed during labelling")
        expected = {row["id"]: row for row in batch}
        for item in response["items"]:
            row = expected[item["comment_id"]]
            if item["input_hash"] != input_hash(config["entity"], row, aliases):
                raise ValueError("Teacher returned a mismatched input hash")
            cache["labels"][row["id"]] = {
                "probabilities": item["probabilities"], "input_hash": item["input_hash"],
            }
        atomic_write(cache_path, json_bytes(cache))
    counts = Counter()
    for row in rows:
        saved = cache["labels"][row["id"]]
        probabilities = saved["probabilities"]
        label_name = CHOICES[max(range(6), key=probabilities.__getitem__)]
        row.update(
            label=label_name, label_probabilities=probabilities,
            label_entity=config["entity"], label_source=revision,
            label_fingerprint=label_context_fingerprint(row), label_input_hash=saved["input_hash"],
        )
        counts[label_name] += 1
    output = project_path(config["output"])
    payload = json_bytes(stories)
    atomic_write(output, payload)
    metadata.update(
        sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
        prepared_labels={
            "kind": "model_generated_silver", "teacher_revision": revision,
            "input_hash_version": INPUT_HASH_VERSION, "fingerprint_fields": list(LABEL_CONTEXT_FIELDS),
            "classes": dict(counts), "comments": len(rows),
        },
    )
    atomic_write(output.with_suffix(".metadata.json"), json_bytes(metadata))
    return {"output": str(output), "comments": len(rows), "classes": dict(counts)}


def main():
    _, config = load_cli_config(Path(__file__).with_name("prepare.yaml"))
    operation = config.get("operation", "all")
    if operation not in {"collect", "label", "all"}:
        raise ValueError("operation must be collect, label or all")
    if operation in {"collect", "all"}:
        collect(config)
    if operation in {"label", "all"}:
        write_json(label(config))
    else:
        write_json({"raw_output": config["raw_output"], "status": "collected"})


if __name__ == "__main__":
    main()
