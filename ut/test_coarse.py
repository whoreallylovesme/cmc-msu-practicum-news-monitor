"""The student snapshot preserves four-logit coarse probabilities and versioned state."""

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
import neural
import student
from registry import Registry, serialize
from ut import test_student as student_fixtures


class CoarseSnapshotTests(unittest.TestCase):
    def setUp(self):
        student_fixtures.StudentTests.setUp(self)
        self.config["student_encoder"]["max_steps"] = 1

    def test_four_class_snapshot_registry_reload_and_six_slot_contract(self):
        artifact, optimization = neural.fit(self.items, self.targets, self.config,
                           stories=self.stories, story_targets=self.story_targets)
        self.assertEqual(artifact["probability_model"], "coarse-factorized")
        self.assertEqual(artifact["input_format"], neural.INPUT_FORMAT)
        self.assertEqual(artifact["format_version"], neural.FORMAT_VERSION)
        self.assertNotEqual(artifact["input_format"], "target-comment-parent-title-v1")
        self.assertIn("Story relevance", optimization["training_method"])
        self.assertIn("comment joint", optimization["training_method"])
        self.assertEqual(optimization["probability_model"], "coarse-factorized")
        self.assertEqual(neural._RUNTIME[1].config.num_labels, 4)
        self.assertNotIn("encoder_state", artifact)
        self.assertTrue(optimization["base_encoder_frozen"])
        expected = student.predict(artifact, self.items)
        self.assertEqual(expected.shape, (len(self.items), 6))
        np.testing.assert_array_equal(expected[:, [1, 3]], np.zeros((len(self.items), 2)))
        np.testing.assert_allclose(expected.sum(-1), np.ones(len(self.items)), atol=1e-6)
        payload, checksum = serialize(artifact)
        registry = Registry(self.root / "registry.sqlite3")
        registry.save({"models": {}, "jobs": {}}, ("coarse", 1, checksum, payload))
        restored = registry.load("coarse", 1)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(restored, self.items), expected, rtol=0, atol=1e-6)

    def test_flat_and_backbone_override_artifacts_are_not_loadable(self):
        artifact, _ = neural.fit(self.items, self.targets, self.config,
                           stories=self.stories, story_targets=self.story_targets)
        for name, change in (
            ("flat", {"probability_model": "flat"}),
            ("legacy flat", {"probability_model": None}),
            ("legacy input", {"input_format": "target-comment-parent-title-v1", "format_version": 2}),
            ("legacy version", {"format_version": 2}),
            ("encoder override", {"encoder_state": {
                "asset": {"sha256": "0" * 64, "size_bytes": 1}, "keys": [], "layers": [],
            }}),
        ):
            with self.subTest(kind=name):
                changed = copy.deepcopy(artifact)
                if change.get("probability_model") is None and "probability_model" in change:
                    changed.pop("probability_model", None)
                else:
                    changed.update(change)
                neural._RUNTIME = None
                with self.assertRaisesRegex(ValueError, "coarse-factorized|input_format/format_version|[Ee]ncoder overrides"):
                    student.predict(changed, self.items)
                with self.assertRaisesRegex(ValueError, "coarse-factorized|input_format/format_version|[Ee]ncoder overrides"):
                    student.predict(changed, [])
                with self.assertRaisesRegex(ValueError, "coarse-factorized|input_format/format_version|[Ee]ncoder overrides"):
                    student.predict_stories(changed, [])
                with self.assertRaisesRegex(ValueError, "train from scratch|input_format/format_version|[Ee]ncoder overrides"):
                    neural.fit(self.items, self.targets, self.config, prior=changed,
                               stories=self.stories, story_targets=self.story_targets)

    def test_two_level_format_changes_artifact_identity(self):
        artifact, _ = neural.fit(self.items, self.targets, self.config,
                                 stories=self.stories, story_targets=self.story_targets)
        legacy = copy.deepcopy(artifact)
        legacy.update(input_format="target-comment-parent-title-v1", format_version=2)
        self.assertNotEqual(neural._identity(artifact), neural._identity(legacy))


if __name__ == "__main__":
    unittest.main()
