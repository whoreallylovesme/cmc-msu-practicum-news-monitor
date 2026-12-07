"""Three-way polarity has no intensity agreement requirement."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]

import student


class CoarseMetricTests(unittest.TestCase):
    def test_intensity_slots_collapse_to_the_same_task(self):
        expected = [[0.8, 0, 0.2, 0, 0, 0]]
        actual = [[0, 0.8, 0.2, 0, 0, 0]]
        report = student.coarse_fidelity(expected, actual)
        self.assertEqual(report["class_agreement"], 1)
        self.assertAlmostEqual(report["kl_divergence"], 0)

    def test_binary_relevance_precedes_conditional_polarity(self):
        values = np.asarray([[0.3, 0.2, 0.1, 0.4], [0.1, 0.1, 0.2, 0.6], [.5, 0, 0, .5]])
        self.assertEqual(student.coarse_decisions(values).tolist(), [0, 3, 3])
        score, relevant = student.score_distribution([.5, 0, 0, 0, 0, .5])
        self.assertIsNone(score)
        self.assertFalse(relevant)

    def test_story_prediction_relevance_is_strictly_above_half(self):
        artifact = {"kind": "encoder"}
        items = [{"id": "tie"}, {"id": "relevant"}]
        with patch("neural.predict_stories", return_value=np.asarray([[.5, .5], [.5001, .4999]])):
            records = student.predict_stories(artifact, items)
        self.assertEqual([record["relevant"] for record in records], [False, True])

    def test_coarse_sources_score_zero_half_and_one(self):
        rows = [[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]]
        for row, expected in zip(rows, (0, 0.5, 1)):
            self.assertEqual(student.score_distribution(row), (expected, True))
        report = student.coarse_label_metrics([1, 2, 3], rows)
        self.assertEqual(report["class_accuracy"], 1)
        self.assertEqual(report["score_mae"], 0)
        self.assertIsNone(report["class_macro_f1"])

    def test_coarse_metrics_conditions_polarity_on_scored_comments(self):
        probabilities = [
            [1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ]
        report = student.coarse_metrics([0, 1, 2, 0], probabilities)
        self.assertEqual(report["sentiment_items"], 3)
        self.assertEqual(report["sentiment_polarity_accuracy"], 1)
        self.assertEqual(report["sentiment_polarity_macro_f1"], 1)
        self.assertEqual(report["gold_relevant_joint_polarity_accuracy"], .75)
        self.assertAlmostEqual(report["gold_relevant_joint_polarity_macro_f1"], 8 / 9)
        self.assertEqual(report["scored_items"], 3)
        self.assertEqual(report["unscored_relevant_items"], 1)
        self.assertEqual(report["score_mae"], 0)
        self.assertEqual(report["confusion_matrix"], [
            [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0],
        ])
        self.assertEqual(report["confusion_matrix_labels"], ["negative", "neutral", "positive", "off-topic"])
        self.assertEqual(report["confusion_matrix_axes"], {"rows": "expected", "columns": "predicted"})

    def test_evaluation_uses_coarse_teacher_agreement(self):
        artifact = {"decision_rule": "marginal-relevance-p-f-below-half-v1"}
        actual = np.asarray([[1, 0, 0, 0, 0, 0]])
        with patch.object(student, "predict", return_value=actual):
            report = student.evaluate(artifact, [{"id": "1", "story_id": "s", "human_label": 1}],
                                      [[0, 1, 0, 0, 0, 0]])
        self.assertEqual(report["teacher_fidelity"]["class_agreement"], 1)
        self.assertEqual(report["teacher_silver"]["relevance_accuracy"], 1)
        self.assertEqual(report["teacher_silver"]["sentiment_polarity_accuracy"], 1)
        self.assertIn("Teacher silver", report["teacher_silver"]["reference"])
        self.assertIn("not human gold", report["teacher_silver"]["reference"])
        self.assertEqual(report["human"]["class_accuracy"], 1)
        self.assertEqual(report["human"]["task"], "three-polarities-and-relevance")

    def test_teacher_silver_uses_coarse_decision_not_raw_six_way_argmax(self):
        artifact = {"decision_rule": "marginal-relevance-p-f-below-half-v1"}
        teacher = [[0, .1796, .3863, 0, 0, .4341]]
        actual = np.asarray([[0, 0, .6, 0, 0, .4]])
        with patch.object(student, "predict", return_value=actual):
            report = student.evaluate(artifact, [{"id": "1", "story_id": "s"}], teacher)
        silver = report["teacher_silver"]
        self.assertEqual(report["teacher_fidelity"]["class_agreement"], 1)
        self.assertEqual(silver["class_accuracy"], 1)
        self.assertEqual(silver["relevance_accuracy"], 1)
        self.assertEqual(silver["sentiment_polarity_accuracy"], 1)
        self.assertEqual(silver["sentiment_items"], 1)
        self.assertEqual(silver["confusion_matrix"], [
            [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
        ])
        self.assertIn("coarse", silver["reference"])
        self.assertIn("not human gold", silver["reference"])

    def test_coarse_metrics_does_not_remap_coarse_neutral_to_negative(self):
        report = student.coarse_metrics([1], [[0, 0, .6, 0, 0, .4]])
        self.assertEqual(report["class_accuracy"], 1)
        self.assertEqual(student.coarse_label_metrics([2], [[0, 0, .6, 0, 0, .4]])["class_accuracy"], 1)

    def test_story_evaluation_uses_teacher_silver_relevance(self):
        artifact = {"decision_rule": "marginal-relevance-p-f-below-half-v1"}
        items = [{"story_id": name} for name in ("a", "b", "c", "d")]
        predictions = [
            {"story_id": item["story_id"], "relevance": relevant, "relevant": relevant > .5,
             "probabilities": [relevant, 1 - relevant]}
            for item, relevant in zip(items, (.8, .6, .3, .1))
        ]
        teacher = [
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [.6, 0, 0, 0, 0, .4],
            [.4, 0, 0, 0, 0, .6],
        ]
        with patch.object(student, "predict_stories", return_value=predictions):
            report = student.evaluate_stories(artifact, items, teacher)
        self.assertEqual(report["items"], 4)
        self.assertIsNotNone(report["student_ms_per_item"])
        silver = report["teacher_silver"]
        self.assertEqual(silver["relevance_accuracy"], .5)
        self.assertEqual(silver["relevance_precision"], .5)
        self.assertEqual(silver["relevance_recall"], .5)
        self.assertEqual(silver["relevance_f1"], .5)
        self.assertEqual(silver["relevance_macro_f1"], .5)
        self.assertEqual(silver["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(silver["confusion_matrix_labels"], ["off-topic", "relevant"])
        self.assertEqual(silver["confusion_matrix_axes"], {"rows": "Teacher silver", "columns": "Student"})
        self.assertEqual(silver["teacher_class_counts"], {"off-topic": 2, "relevant": 2})
        self.assertIn("Teacher silver", silver["reference"])
        self.assertIn("not human gold", silver["reference"])
        self.assertNotIn("human", report)

    def test_story_ties_are_offtopic_and_confusion_rows_are_teacher(self):
        artifact = {"decision_rule": "marginal-relevance-p-f-below-half-v1"}
        items = [{"story_id": name} for name in ("tie", "off", "relevant")]
        predictions = [
            {"story_id": item["story_id"], "relevance": relevance, "relevant": relevance > .5,
             "probabilities": [relevance, 1 - relevance]}
            for item, relevance in zip(items, (.5, .6, .7))
        ]
        teacher = [
            [.5, 0, 0, 0, 0, .5],
            [.4, 0, 0, 0, 0, .6],
            [.6, 0, 0, 0, 0, .4],
        ]
        with patch.object(student, "predict_stories", return_value=predictions):
            report = student.evaluate_stories(artifact, items, teacher)
        silver = report["teacher_silver"]
        self.assertEqual(silver["relevance_accuracy"], 2 / 3)
        self.assertEqual(silver["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(silver["confusion_matrix_labels"], ["off-topic", "relevant"])
        self.assertEqual(silver["confusion_matrix_axes"], {"rows": "Teacher silver", "columns": "Student"})
        self.assertEqual(silver["teacher_class_counts"], {"off-topic": 2, "relevant": 1})
