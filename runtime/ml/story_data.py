"""Validated story-level silver labels and stable train/holdout roles."""

import hashlib
import json
import math
from pathlib import Path

from lib.api.teacher import STORY_INPUT_HASH_VERSION, story_input_hash
from lib.ml.sentiment import CHOICES


def load_story_snapshot(path, entity, aliases=(), labeled=True):
    raw = Path(path).read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("Story dataset must be a nonempty list")
    checksum = hashlib.sha256(raw).hexdigest()
    items = []
    seen = set()
    for row in records:
        story_id = str(row.get("id") or "")
        title = row.get("title")
        text = row.get("text") or ""
        if (not story_id or story_id in seen or not isinstance(title, str) or not title.strip()
                or not isinstance(text, str) or row.get("split") not in {"train", "holdout"}):
            raise ValueError("Each story needs a unique ID, title, text and train/holdout split")
        seen.add(story_id)
        subject = row.get("label_entity") or row.get("entity") or ""
        if not isinstance(subject, str) or subject.casefold() != entity.casefold():
            raise ValueError(f"Story labels are not for {entity!r}")
        item = {
            "id": story_id, "story_id": story_id, "title": title, "story_title": title,
            "text": text, "description": text, "published_at": row.get("published_at", ""),
            "url": row.get("url") or f"https://news.ycombinator.com/item?id={story_id}",
            "source": row.get("source") or "hacker_news",
            "split": row["split"],
        }
        if labeled:
            digest = story_input_hash(entity, item, aliases)
            if row.get("label_input_hash") != digest or row.get("label_hash_version") != STORY_INPUT_HASH_VERSION:
                raise ValueError(f"Stale story label for {story_id}; relabel the full title and text")
            probabilities = row.get("label_probabilities")
            if (not isinstance(probabilities, list) or len(probabilities) != len(CHOICES)
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           or not 0 <= value <= 1 for value in probabilities)
                    or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6)
                    or row.get("label") not in {"C", "F"}
                    or CHOICES[max(range(len(CHOICES)), key=probabilities.__getitem__)] != row["label"]):
                raise ValueError(f"Invalid story Teacher distribution for {story_id}")
            item["teacher_probabilities"] = probabilities
            item["label_source"] = row.get("label_source")
        items.append(item)
    if {item["split"] for item in items} != {"train", "holdout"}:
        raise ValueError("Story dataset needs both train and holdout records")
    return {
        "items": items, "sha256": checksum,
        "namespace": ("story-dataset-" if labeled else "story-input-") + checksum,
    }


def story_roles(snapshot, comment_holdout_ids=(), comment_train_ids=(), previous=None):
    comment_holdout = set(comment_holdout_ids)
    comment_train = set(comment_train_ids)
    if comment_holdout & comment_train:
        raise ValueError("Comment train and holdout threads must not overlap")
    if previous is not None:
        if previous.get("source_sha256") != snapshot["sha256"]:
            raise ValueError("Story dataset changed; train a new model from scratch")
        roles = dict(previous["roles"])
        excluded = dict(previous.get("excluded", {}))
    else:
        roles = {item["id"]: item["split"] for item in snapshot["items"]}
        excluded = {}
    for story_id in comment_holdout:
        if roles.get(story_id) != "train":
            continue
        if previous is not None:
            raise ValueError("A story-training thread entered comment holdout; train from scratch")
        roles[story_id] = "holdout"
    for story_id in comment_train:
        if roles.get(story_id) == "holdout":
            excluded[story_id] = "present_in_comment_train"
    roles = {story_id: role for story_id, role in roles.items() if story_id not in excluded}
    by_id = {item["id"]: item for item in snapshot["items"]}
    if (not roles or set(roles) - set(by_id) or set(excluded) - set(by_id)
            or any(role not in {"train", "holdout"} for role in roles.values())):
        raise ValueError("Story training roles do not match the dataset")
    train = [by_id[story_id] for story_id, role in roles.items() if role == "train"]
    holdout = [by_id[story_id] for story_id, role in roles.items() if role == "holdout"]
    if not train or not holdout:
        raise ValueError("Story training and holdout sets must both be nonempty")
    if {item["id"] for item in train} & comment_holdout or {item["id"] for item in holdout} & comment_train:
        raise ValueError("Story and comment splits must not contaminate each other")
    return train, holdout, {
        "source_sha256": snapshot["sha256"], "roles": roles, "excluded": excluded,
    }


def story_targets(items):
    return [item["teacher_probabilities"] for item in items]
