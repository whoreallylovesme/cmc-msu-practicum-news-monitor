"""Quality-target gates must not confuse E2E success or rounded values with 70%."""

import copy
import json
from pathlib import Path
import unittest

from lib.ml.quality import assess, CLASSES, COMMENT_METRICS, percentage_metrics, STORY_METRICS


class QualityTargetsTests(unittest.TestCase):
    def setUp(self):
        self.comment = {name: .7 for name in COMMENT_METRICS}
        self.comment.update(items=504, per_class={
            label: {"precision": .7, "recall": .7, "f1-score": .7, "support": 10} for label in CLASSES
        })
        self.story = {name: .7 for name in STORY_METRICS}
        self.story["items"] = 27

    def test_all_27_components_are_required(self):
        report = assess(self.comment, self.story)
        self.assertEqual(len(percentage_metrics(self.comment, self.story)), 27)
        self.assertEqual(report["passing_count"], 27)
        self.assertTrue(report["all_targets_met"])
        self.assertEqual(report["minimum_metric"], .7)
        self.assertEqual(report["comment_class_support"]["positive"], 10)

    def test_good_accuracy_does_not_hide_class_recall_or_joint_errors(self):
        self.comment["class_accuracy"] = .99
        self.comment["per_class"]["positive"]["recall"] = .699999
        self.comment["gold_relevant_joint_polarity_macro_f1"] = .6
        report = assess(self.comment, self.story)
        self.assertFalse(report["all_targets_met"])
        self.assertEqual(report["passing_count"], 25)
        self.assertEqual(report["failing_metrics"]["positive_recall"], .699999)
        self.assertIn("gold_relevant_joint_polarity_macro_f1", report["failing_metrics"])

    def test_missing_and_nonfinite_values_never_pass(self):
        for value in (None, float("nan"), float("inf"), -.1, 1.1, True, "0.9"):
            comment = copy.deepcopy(self.comment)
            comment["relevance_f1"] = value
            with self.subTest(value=value):
                report = assess(comment, self.story)
                self.assertFalse(report["all_targets_met"])
                self.assertEqual(report["missing_or_invalid_metrics"], ["relevance_f1"])
                self.assertIsNone(report["minimum_metric"])
                self.assertIsNone(report["metrics"]["relevance_f1"])
        del self.comment["per_class"]
        self.assertEqual(len(assess(self.comment, self.story)["missing_or_invalid_metrics"]), 12)

    def test_target_is_validated(self):
        for value in (True, float("nan"), -.1, 1.1, "0.7"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                assess(self.comment, self.story, value)

    def test_public_assessor_matches_the_pre_final_selection_objective(self):
        path = Path(__file__).resolve().parents[1] / "docs/benchmarks/student-selection-freeze.json"
        best = json.loads(path.read_text())["development"]
        report = assess(best["comment"], best["story"])
        self.assertEqual(report["metrics"], best["acceptance_metrics"])
        self.assertEqual(report["passing_count"], best["metrics_at_70"])
        self.assertEqual(report["minimum_metric"], best["minimum_metric"])


if __name__ == "__main__":
    unittest.main()
