"""The 27 quality targets, separate from successful API/contract execution."""

import argparse
import json
import math
from pathlib import Path


COMMENT_METRICS = (
    "class_accuracy", "class_macro_f1", "relevance_accuracy", "relevance_precision",
    "relevance_recall", "relevance_f1", "relevance_macro_f1",
    "sentiment_polarity_accuracy", "sentiment_polarity_macro_f1",
    "gold_relevant_joint_polarity_accuracy", "gold_relevant_joint_polarity_macro_f1",
)
STORY_METRICS = ("relevance_accuracy", "relevance_precision", "relevance_recall", "relevance_f1")
CLASSES = ("negative", "neutral", "positive", "off-topic")


def percentage_metrics(comment, story):
    metrics = {name: comment.get(name) for name in COMMENT_METRICS}
    metrics.update({"story_" + name: story.get(name) for name in STORY_METRICS})
    for label in CLASSES:
        values = comment.get("per_class", {}).get(label, {})
        metrics.update({label + "_" + name: values.get(name) for name in ("precision", "recall", "f1-score")})
    return metrics


def assess(comment, story, target=.7):
    if type(target) not in (int, float) or not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Quality target must be a finite number in [0, 1]")
    metrics = percentage_metrics(comment, story)
    valid = lambda value: type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
    missing = [name for name, value in metrics.items() if not valid(value)]
    failing = {name: value for name, value in metrics.items() if valid(value) and value < target}
    return {
        "reference": "Teacher silver agreement, not human accuracy",
        "target": target, "metric_count": len(metrics),
        "passing_count": len(metrics) - len(missing) - len(failing),
        "all_targets_met": not missing and not failing,
        "minimum_metric": min(metrics.values()) if not missing else None,
        "metrics": {name: value if valid(value) else None for name, value in metrics.items()},
        "failing_metrics": failing, "missing_or_invalid_metrics": missing,
        "comment_items": comment.get("items"), "story_items": story.get("items"),
        "comment_class_support": {
            label: comment.get("per_class", {}).get(label, {}).get("support") for label in CLASSES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Public API E2E JSON proof")
    args = parser.parse_args()
    proof = json.loads(args.report.read_text())
    results = [{
        "model_id": model["model_id"], "version": model["version"],
        **assess(model["comment_holdout"], model["story_holdout"]),
    } for model in proof["models"]]
    print(json.dumps(results, indent=2, allow_nan=False))
    return 0 if results and all(result["all_targets_met"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
