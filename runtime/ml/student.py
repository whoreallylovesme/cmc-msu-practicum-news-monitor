"""Two-level entity-conditioned student and public prediction metrics."""

import sys
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)

from lib.ml.sentiment import CHOICES, OFF_TOPIC, SCORE_LEVELS


SCORES = np.asarray(SCORE_LEVELS)
COARSE_NAMES = ["negative", "neutral", "positive", "off-topic"]


def _backend(architecture):
    if architecture == "cascade":
        import cascade

        return cascade
    if architecture != "joint":
        raise ValueError("Student architecture must be joint or cascade")
    if "cascade" in sys.modules:
        sys.modules["cascade"].clear_cache()
    import neural

    return neural


def normalized_distribution(values):
    distribution = np.asarray(values, dtype=np.float64)
    if distribution.shape != (len(CHOICES),) or not np.isfinite(distribution).all():
        raise ValueError("Expected six finite class probabilities")
    if (distribution < 0).any() or distribution.sum() <= 0:
        raise ValueError("Class probabilities must be nonnegative and have positive mass")
    return distribution / distribution.sum()


def split_threads(items, validation_fraction):
    latest = {}
    for item in items:
        story_id = item["story_id"]
        latest[story_id] = max(latest.get(story_id, ""), item["published_at"])
    if len(latest) < 2:
        raise ValueError("Training needs comments from at least two distinct threads")
    groups = sorted(latest, key=lambda story: (latest[story], story))
    holdout_size = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    held_out = set(groups[-holdout_size:])
    train = [i for i, item in enumerate(items) if item["story_id"] not in held_out]
    test = [i for i, item in enumerate(items) if item["story_id"] in held_out]
    if len(train) < 2:
        raise ValueError("The training split needs at least two comments")
    return train, test


def fit(items, targets, kind, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    if kind != "encoder":
        raise ValueError("The supported student kind is encoder")
    if not items or len(items) != len(targets):
        raise ValueError("Training needs one teacher distribution per comment")
    if stories is None or story_targets is None or not stories:
        raise ValueError("Training needs non-empty story examples and teacher targets")
    if len(stories) != len(story_targets):
        raise ValueError("Training needs one teacher distribution per story")
    statistic = config.get("score_statistic", "mean")
    if statistic not in {"mean", "median"}:
        raise ValueError("score_statistic must be mean or median")
    architecture = config.get("architecture", "joint")
    if prior is not None and prior.get("architecture", "joint") != architecture:
        raise ValueError("Student architecture changed; train from scratch")
    backend = _backend(architecture)

    labels = np.stack([normalized_distribution(target) for target in targets]).astype(np.float32)
    story_labels = np.stack([normalized_distribution(target) for target in story_targets]).astype(np.float32)
    artifact, optimization = backend.fit(items, labels, config, prior, on_epoch=on_epoch,
                                        stories=stories, story_targets=story_labels)
    artifact["score_statistic"] = statistic
    optimization.update(
        training_examples=len(items), training_items=len({str(item["id"]) for item in items}),
        story_training_examples=len(stories),
        story_training_items=len({str(item.get("story_id") or item.get("id")) for item in stories}),
    )
    return artifact, optimization


def predict(artifact, items):
    if artifact.get("kind") != "encoder":
        raise ValueError("This artifact is not a supported encoder student")
    return _backend(artifact.get("architecture", "joint")).predict(artifact, items)


def relevant_score(distribution, statistic="mean"):
    sentiment = np.asarray(distribution[:OFF_TOPIC], dtype=np.float64)
    mass = sentiment.sum()
    if mass <= 0:
        return None
    if statistic == "median":
        index = min(int(np.searchsorted(np.cumsum(sentiment), mass / 2)), len(SCORES) - 1)
        return float(SCORES[index])
    return float(np.dot(SCORES, sentiment) / mass)


def score_distribution(distribution, statistic="mean"):
    distribution = normalized_distribution(distribution)
    relevant = bool(distribution[OFF_TOPIC] < 0.5)
    return (relevant_score(distribution, statistic) if relevant else None), relevant


def predictions(artifact, items):
    result = []
    for item, distribution in zip(items, predict(artifact, items)):
        score, relevant = score_distribution(distribution, artifact.get("score_statistic", "mean"))
        prediction = {
            "comment_id": item["id"],
            "probabilities": [float(value) for value in distribution],
            "score": score,
            "relevant": relevant,
        }
        if item.get("content_hash"):
            prediction["content_hash"] = item["content_hash"]
        result.append(prediction)
    return result


def predict_stories(artifact, items):
    if artifact.get("kind") != "encoder":
        raise ValueError("This artifact is not a supported encoder student")
    backend = _backend(artifact.get("architecture", "joint"))

    result = []
    for item, distribution in zip(items, backend.predict_stories(artifact, items)):
        relevant, offtopic = (float(value) for value in distribution)
        prediction = {
            "story_id": item.get("story_id") or item["id"],
            "relevance": relevant,
            "probabilities": [relevant, offtopic],
            "relevant": relevant > 0.5,
        }
        if item.get("content_hash"):
            prediction["content_hash"] = item["content_hash"]
        result.append(prediction)
    return result


def coarse_probabilities(probabilities):
    values = np.stack([normalized_distribution(row) for row in probabilities])
    return np.column_stack((values[:, :2].sum(axis=1), values[:, 2],
                            values[:, 3:OFF_TOPIC].sum(axis=1), values[:, OFF_TOPIC]))


def coarse_decisions(probabilities):
    values = np.asarray(probabilities)
    return np.where(values[:, 3] >= 0.5, 3, values[:, :3].argmax(axis=1))


def coarse_fidelity(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("Reference and prediction counts must match")
    if not len(expected):
        return {"kl_divergence": None, "class_agreement": None, "task": "three-polarities-and-relevance"}
    target, observed = coarse_probabilities(expected), coarse_probabilities(actual)
    divergence = np.sum(target * (np.log(np.clip(target, 1e-12, 1))
                                  - np.log(np.clip(observed, 1e-12, 1))), axis=1).mean()
    return {"kl_divergence": float(divergence),
            "class_agreement": float(np.mean(coarse_decisions(target) == coarse_decisions(observed))),
            "task": "three-polarities-and-relevance",
            "reference": "Teacher silver agreement, not independent human accuracy"}


def coarse_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    if not len(labels) or len(labels) != len(probabilities) or ((labels < 0) | (labels >= 4)).any():
        raise ValueError("Quality evaluation needs matching coarse source labels")
    values = coarse_probabilities(probabilities)
    expected = labels
    observed = coarse_decisions(values)
    relevant = expected != 3
    accepted = observed != 3
    present = sorted(set(expected.tolist()))
    scored = relevant & accepted
    scores = ((values[scored, 1] * 0.5 + values[scored, 2])
              / values[scored, :3].sum(axis=1))
    gold_scores = np.asarray([0, 0.5, 1])[expected[scored]]
    return {
        "items": len(labels), "task": "three-polarities-and-relevance", "score_scale": [0, 1],
        "class_accuracy": float(accuracy_score(expected, observed)),
        "class_macro_f1": float(f1_score(expected, observed, labels=[0, 1, 2, 3], average="macro", zero_division=0)) if len(present) == 4 else None,
        "present_class_macro_f1": float(f1_score(expected, observed, labels=present, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(expected, observed, labels=[0, 1, 2, 3]).tolist(),
        "confusion_matrix_labels": COARSE_NAMES,
        "confusion_matrix_axes": {"rows": "expected", "columns": "predicted"},
        "per_class": classification_report(expected, observed, labels=[0, 1, 2, 3],
                                           target_names=COARSE_NAMES,
                                           zero_division=0, output_dict=True),
        "relevance_accuracy": float(accuracy_score(relevant, accepted)),
        "relevance_precision": float(precision_score(relevant, accepted, zero_division=0)),
        "relevance_recall": float(recall_score(relevant, accepted, zero_division=0)),
        "relevance_f1": float(f1_score(relevant, accepted, zero_division=0)),
        "relevance_macro_f1": float(f1_score(relevant, accepted, labels=[False, True], average="macro", zero_division=0)) if len(set(relevant.tolist())) == 2 else None,
        "sentiment_polarity_accuracy": float(accuracy_score(expected[scored], observed[scored])) if scored.any() else None,
        "sentiment_polarity_macro_f1": float(f1_score(expected[scored], observed[scored], labels=[0, 1, 2], average="macro", zero_division=0)) if all(label in expected[scored] for label in (0, 1, 2)) else None,
        "sentiment_items": int(scored.sum()),
        "gold_relevant_joint_polarity_accuracy": float(accuracy_score(expected[relevant], observed[relevant])) if relevant.any() else None,
        "gold_relevant_joint_polarity_macro_f1": float(f1_score(expected[relevant], observed[relevant], labels=[0, 1, 2], average="macro", zero_division=0)) if all(label in expected[relevant] for label in (0, 1, 2)) else None,
        "score_mae": float(np.abs(scores - gold_scores).mean()) if scored.any() else None,
        "scored_items": int(scored.sum()), "unscored_relevant_items": int((relevant & ~accepted).sum()),
        "score_mae_scope": "Accepted true relevant comments; rejected comments remain classification errors",
    }


def coarse_label_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    if not len(labels) or len(labels) != len(probabilities) or ((labels < 0) | (labels >= 6)).any():
        raise ValueError("Quality evaluation needs matching six-slot source labels")
    expected = np.asarray([0, 0, 1, 2, 2, 3])[labels]
    return coarse_metrics(expected, probabilities)


def evaluate_stories(artifact, items, teacher_probabilities):
    started = time.perf_counter()
    predictions = predict_stories(artifact, items)
    elapsed = time.perf_counter() - started
    report = {
        "items": len(items),
        "student_ms_per_item": elapsed * 1000 / len(items) if items else None,
        "timing_note": "All stories run through the neural student; includes model loading on a cold process",
    }
    teacher = [normalized_distribution(values) for values in teacher_probabilities]
    if len(teacher) != len(items):
        raise ValueError("Reference and prediction counts must match")
    if not items:
        report["teacher_silver"] = {
            "items": 0, "relevance_accuracy": None, "relevance_precision": None,
            "relevance_recall": None, "relevance_f1": None, "relevance_macro_f1": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "confusion_matrix_labels": ["off-topic", "relevant"],
            "confusion_matrix_axes": {"rows": "Teacher silver", "columns": "Student"},
            "teacher_class_counts": {"off-topic": 0, "relevant": 0},
            "reference": "Teacher silver relevance from A-E versus F, not human gold",
        }
        return report
    silver = np.asarray([values[:OFF_TOPIC].sum() > 0.5 for values in teacher])
    predicted = np.asarray([values["probabilities"][0] > 0.5 for values in predictions])
    report["teacher_silver"] = {
        "items": len(items),
        "relevance_accuracy": float(accuracy_score(silver, predicted)),
        "relevance_precision": float(precision_score(silver, predicted, zero_division=0)),
        "relevance_recall": float(recall_score(silver, predicted, zero_division=0)),
        "relevance_f1": float(f1_score(silver, predicted, zero_division=0)),
        "relevance_macro_f1": float(f1_score(silver, predicted, labels=[False, True], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(silver, predicted, labels=[False, True]).tolist(),
        "confusion_matrix_labels": ["off-topic", "relevant"],
        "confusion_matrix_axes": {"rows": "Teacher silver", "columns": "Student"},
        "teacher_class_counts": {"off-topic": int((~silver).sum()), "relevant": int(silver.sum())},
        "reference": "Teacher silver relevance from A-E versus F, not human gold",
    }
    return report


def evaluate(artifact, items, teacher_probabilities=None):
    started = time.perf_counter()
    probabilities = predict(artifact, items)
    elapsed = time.perf_counter() - started
    report = {
        "items": len(items),
        "threads": len({item["story_id"] for item in items}),
        "decision_rule": artifact["decision_rule"],
        "student_ms_per_item": elapsed * 1000 / len(items) if items else None,
        "timing_note": "All comments run through the neural student; includes model loading on a cold process",
    }
    if teacher_probabilities is not None:
        report["teacher_fidelity"] = coarse_fidelity(teacher_probabilities, probabilities)
        if items:
            labels = coarse_decisions(coarse_probabilities(teacher_probabilities))
            report["teacher_silver"] = coarse_metrics(labels, probabilities)
            report["teacher_silver"]["reference"] = "Teacher silver labels from coarse A+B/C/D+E/F decisions, not human gold"
    indices = [index for index, item in enumerate(items) if item.get("human_label") is not None]
    if indices:
        labels = [items[index]["human_label"] for index in indices]
        report["human"] = coarse_label_metrics(labels, probabilities[indices])
        if teacher_probabilities is not None:
            teacher_values = [teacher_probabilities[index] for index in indices]
            report["teacher_human"] = coarse_label_metrics(labels, teacher_values)
    return report
