"""Verify the prelabelled Hacker News demo through the real five-service API."""

import json
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.api.client import all_items, assert_status, call, monitoring_options, train_model, wait_job, wait_ready
from lib.cli.helpers import configure_logging, load_cli_config, write_json
from lib.config.loader import load_project_config
from lib.ml.quality import assess
from lib.ml.fingerprints import label_context_fingerprint as context_fingerprint
from lib.ml.sentiment import SCORE_MAX, SCORE_MIN
from runtime.ml.story_data import load_story_snapshot


LOGGER = logging.getLogger(__name__)


def validate_dataset(document):
    assert isinstance(document, list), "The demo dataset must contain a list of Hacker News stories"
    assert all(
        isinstance(story, dict) and isinstance(story.get("comments"), list) for story in document
    ), "Every demo story must contain a comments list"
    rows = [row for story in document for row in story["comments"]]
    assert rows, "The demo dataset must not be empty"
    ids = set()
    entities = set()
    sources = Counter()
    classes = Counter()
    for row in rows:
        assert isinstance(row, dict), "A dataset comment is not an object"
        cid = row.get("id")
        assert isinstance(cid, str) and cid and cid not in ids, "Dataset comment IDs must be nonempty and unique"
        ids.add(cid)
        label = row.get("label")
        assert isinstance(label, str) and label in tuple("ABCDEF"), f"Missing or invalid A-F label for {cid}"
        entity = row.get("label_entity")
        assert isinstance(entity, str) and entity.strip(), f"Missing label_entity for {cid}"
        entities.add(entity.strip())
        source = row.get("label_source")
        assert isinstance(source, str) and source.strip(), f"Missing label_source for {cid}"
        assert row.get("label_fingerprint") == context_fingerprint(row), f"Stale dataset label context for {cid}"
        sources[source] += 1
        classes[label] += 1
    assert len(entities) == 1, "Demo labels must refer to exactly one entity"
    return {"items": rows, "entity": entities.pop(), "sources": dict(sources), "classes": dict(classes)}


def load_dataset():
    path = Path(load_project_config()["snapshot_path"])
    result = validate_dataset(json.loads(path.read_text(encoding="utf-8")))
    result["name"] = path.stem
    return result


def validate_prediction(prediction, comment_id, scale):
    assert prediction.get("comment_id") == comment_id, "Prediction returned an unexpected comment ID"
    values = prediction.get("probabilities")
    assert (
        isinstance(values, list) and len(values) == 6
        and all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in values)
    ), "Prediction requires six finite nonnegative probabilities"
    assert math.isclose(sum(values), 1, abs_tol=1e-5), "Prediction probabilities do not sum to one"
    score = prediction.get("score")
    relevant = prediction.get("relevant")
    assert isinstance(relevant, bool), "Prediction must state whether the target is relevant"
    if not relevant:
        assert score is None, "An irrelevant comment must not receive a sentiment score"
        return
    assert (
        isinstance(score, (int, float)) and math.isfinite(score)
        and scale["min"] <= score <= scale["max"]
    ), "A relevant prediction requires a finite public-scale score"


def validate_story_prediction(prediction, story_id):
    assert prediction.get("story_id") == story_id, "Story prediction returned an unexpected ID"
    assert "score" not in prediction, "Story relevance must not produce a sentiment score"
    values = prediction.get("probabilities")
    assert (
        isinstance(values, list) and len(values) == 2
        and all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in values)
        and math.isclose(sum(values), 1, abs_tol=1e-5)
    ), "Story prediction needs normalized relevance/off-topic probabilities"
    assert prediction.get("relevant") == (values[0] > 0.5), "Story relevance decision is inconsistent"
    assert prediction.get("relevance") == values[0], "Story relevance probability is inconsistent"


def main(argv=None):
    _, config = load_cli_config(ROOT / "demo/kubernetes.yaml", argv)
    args = SimpleNamespace(**config["check"])
    args.url = os.environ.get("MONITOR_E2E_URL", args.url)
    args.ui_url = os.environ.get("MONITOR_E2E_UI_URL", args.ui_url)
    os.environ.setdefault("MONITOR_HTTP_TIMEOUT", str(args.timeout))
    if args.pages < 1 or not 1 <= args.batch_size <= 100:
        raise ValueError("Use at least one page and a batch size between 1 and 100")
    dataset = load_dataset()
    expected_items = len(dataset["items"])
    project = load_project_config()
    story_path = project.get("story_snapshot_path")
    assert story_path, "The two-level demo needs story_snapshot_path"
    stories = load_story_snapshot(story_path, dataset["entity"], project["monitoring"]["aliases"])
    expected_story_items = len(stories["items"])
    wait_ready(args.url, args.timeout)
    entity, source, teacher = monitoring_options(
        args.url, entity=args.entity, source="hn_snapshot", teacher="dataset",
    )
    assert entity.strip().casefold() == dataset["entity"].casefold(), "Configured entity does not match dataset labels"
    config = call(args.url, "/api/config")
    if args.training_limit is None:
        args.training_limit = config["pipeline"]["training_limit"]
    if not expected_items <= args.training_limit <= 10000:
        raise ValueError(f"The complete dataset demo needs check.training_limit between {expected_items} and 10000")
    scale = config.get("score_scale", {"min": SCORE_MIN, "max": SCORE_MAX})
    assert scale == {"min": SCORE_MIN, "max": SCORE_MAX}, "The public score scale must be 0–1"
    batch_request = {"entity": entity, "limit": args.batch_size}
    assert_status(args.url, 401, "/api/config", role=None)
    assert_status(args.url, 403, "/api/import", body=batch_request, role="viewer")
    cursor = None
    seen_cursors = set()
    received = 0
    batches = 0
    for _ in range(args.pages):
        result = call(args.url, "/api/import", body={**batch_request, "cursor": cursor})
        assert result["source"] == "hn_snapshot", "Collector returned a different source"
        received += result["received"]
        batches += 1
        cursor = result["next_cursor"]
        if not cursor:
            break
        assert cursor not in seen_cursors, "Collector repeated its continuation cursor"
        seen_cursors.add(cursor)
    assert not cursor, "Snapshot import stopped before the final cursor; increase check.pages"
    assert received == expected_items, f"Expected {expected_items} imported rows, received {received}"
    stored = list(all_items(args.url, "/api/comments", {"entity": entity}))
    ids = [row["id"] for row in stored]
    expected = {row["id"]: row for row in dataset["items"]}
    assert (
        len(ids) == len(set(ids)) == expected_items and set(ids) == set(expected)
    ), "Imported comments are duplicated, missing, or mixed with unrelated entity data"
    assert all(
        context_fingerprint(row) == expected[row["id"]]["label_fingerprint"] for row in stored
    ), "Imported raw context differs from its prelabelled dataset fingerprint"
    results = []
    registered_model_id = getattr(args, "model_id", None)
    model = (call(args.url, f"/services/ml/models/{registered_model_id}/summary") if registered_model_id
             else train_model(args.url, entity, teacher, args.training_limit, args.timeout))
    model_id = model["id"]
    metrics = model.get("metrics") or {}
    holdout = metrics.get("holdout") or {}
    labelled = metrics.get("training_items", 0) + holdout.get("items", 0)
    assert (
        model.get("kind") == "encoder" and model.get("teacher") == "dataset"
    ), "Model did not use the selected small dataset classifier"
    story_holdout = metrics.get("story_holdout") or {}
    evaluated_stories = metrics.get("story_training_items", 0) + story_holdout.get("items", 0)
    assert (
        evaluated_stories + metrics.get("story_excluded_items", 0) == expected_story_items
        and metrics.get("story_labels_from_dataset") == evaluated_stories
    ), "Story train, holdout and explicit exclusions do not cover the dataset"
    for name, quality in (("comment", holdout), ("story", story_holdout)):
        silver = quality.get("teacher_silver") or {}
        assert quality.get("items", 0) > 0 and silver.get("items") == quality["items"], f"Missing {name} silver holdout"
        for metric in ("relevance_accuracy", "relevance_precision", "relevance_recall", "relevance_f1"):
            assert isinstance(silver.get(metric), (int, float)) and math.isfinite(silver[metric]), f"Missing {name} {metric}"
    if registered_model_id:
        assert model.get("status") == "ready" and model.get("version") is not None, "Registered model is not ready"
    assert (
        labelled == expected_items and metrics.get("labels_from_dataset") == labelled
    ), "Dataset labels must cover every training and held-out row"
    assert metrics.get("teacher_inference_items") == 0, "Dataset demo unexpectedly invoked a teacher model"
    scored = call(args.url, "/api/score", body={"model_id": model_id, "entity": entity, "limit": expected_items})
    assert (
        scored["processed"] == scored["stored"] == expected_items
    ), f"The model did not score all {expected_items} comments"
    params = {"entity": entity, "model_id": model_id}
    analytics = call(args.url, "/api/analytics", query=params, role="viewer")
    assert (
        analytics["summary"]["comments"] == expected_items
        and analytics["summary"]["scored"] == expected_items
    ), f"Analytics did not retain all {expected_items} comments and predictions"
    periods = analytics["periods"]
    assert (
        periods and sum(row["scored"] for row in periods) == expected_items
    ), "Timeline does not cover the full scored dataset"
    evidence = list(all_items(args.url, "/api/comments", params))
    evidence_ids = [row["comment_id"] for row in evidence]
    assert (
        len(evidence_ids) == len(set(evidence_ids)) == expected_items and set(evidence_ids) == set(expected)
    ), "Evidence omits or duplicates scored comments"
    expected_mentions = sum(row["relevant"] for row in evidence)
    assert analytics["summary"]["mentions"] == expected_mentions, "Mention counts differ from learned relevance"
    report = call(args.url, "/api/report", query=params, role="viewer", raw=True)
    assert (
        "<table" in report and "Настроение обсуждений" in report and "{{" not in report
    ), "The rendered HTML report is incomplete"
    outer_report = call(args.ui_url, "/api/report", query=params, role="viewer", raw=True)
    assert outer_report == report, "Visualization did not forward the report correctly"
    assert_status(args.ui_url, 401, "/api/report", query=params, role=None, raw=True)
    outer_config = call(args.ui_url, "/api/config", role="viewer")
    assert outer_config["monitoring"]["query"] == entity
    nonce = uuid4().hex
    novel = {"id": "demo-new-" + nonce, "story_id": "demo-story-" + nonce,
             "text": f"{entity} explains useful examples, and I check the answers myself. New input {nonce}."}
    prediction = call(args.url, f"/services/ml/models/{model_id}/predict", body={
        "version": model["version"], "items": [novel],
    })
    assert len(prediction["items"]) == 1, "New-text prediction returned an incorrect number of rows"
    validate_prediction(prediction["items"][0], novel["id"], scale)
    story_inputs = [{key: item[key] for key in ("id", "title", "text", "published_at", "url", "source")}
                    for item in stories["items"] if item["split"] == "holdout"][:2]
    story_prediction = call(args.url, f"/services/ml/models/{model_id}/predict/stories", body={
        "version": model["version"], "items": story_inputs,
    })
    assert story_prediction["version"] == model["version"] and len(story_prediction["items"]) == len(story_inputs), \
        "Story inference did not use the same pinned model version"
    for item, result in zip(story_inputs, story_prediction["items"]):
        validate_story_prediction(result, item["id"])
    job = call(args.url, f"/services/ml/models/{model_id}/train", body={
        "teacher": "dataset", "mode": "incremental", "limit": args.training_limit,
    })
    skipped = wait_job(args.url, job["job_id"], args.timeout)
    assert (
        skipped["status"] == "skipped" and skipped.get("version") == model["version"]
    ), "Unchanged dataset incremental training must skip without creating a version"
    current = call(args.url, f"/services/ml/models/{model_id}/summary")
    assert (
        current["status"] == "ready" and current["version"] == model["version"]
        and len(current["versions"]) == len(model["versions"])
    ), "Skipped training changed the ready model or version history"
    results.append({"kind": "encoder", "model_id": model_id, "version": model["version"],
                    "dataset_labels": labelled, "story_dataset_labels": evaluated_stories,
                    "story_excluded": metrics.get("story_excluded_items", 0),
                    "teacher_inference_items": 0, "scored": scored["stored"],
                    "mentions": analytics["summary"]["mentions"], "timeline_periods": len(periods),
                    "evidence": len(evidence), "new_text_score": prediction["items"][0]["score"],
                    "comment_holdout": holdout["teacher_silver"], "story_holdout": story_holdout["teacher_silver"],
                    "quality_targets": assess(holdout["teacher_silver"], story_holdout["teacher_silver"]),
                    "story_inference": len(story_inputs), "incremental": "skipped"})
    proof = {"status": "passed", "dataset": dataset["name"], "entity": entity, "source": "hn_snapshot", "label_source": "dataset",
             "dataset_rows": len(expected), "story_dataset_rows": expected_story_items,
             "label_sources": dataset["sources"], "labels": dataset["classes"],
             "reference_kind": "prelabelled silver dataset; not independent human gold",
             "imported": received, "import_batches": batches, "unique_stored_ids": len(set(ids)),
             "anonymous_HTTP": 401, "viewer_write_HTTP": 403, "models": results}
    write_json(proof)
    return proof


if __name__ == "__main__":
    configure_logging()
    try:
        main()
    except Exception:
        LOGGER.exception("Snapshot E2E failed")
        sys.exit(1)
