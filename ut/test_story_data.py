import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]

from lib.api.teacher import STORY_INPUT_HASH_VERSION, story_input_hash
from story_data import load_story_snapshot, story_roles, story_targets


def story(story_id, label, split, aliases=("K8s",)):
    row = {
        "id": story_id, "title": f"Story {story_id}", "text": "",
        "published_at": "2026-01-01T00:00:00+00:00", "entity": "Kubernetes", "split": split,
    }
    probabilities = [0, 0, 0.8, 0, 0, 0.2] if label == "C" else [0, 0, 0.1, 0, 0, 0.9]
    return {
        **row, "label": label, "label_probabilities": probabilities,
        "label_entity": "Kubernetes", "label_source": "teacher-test",
        "label_input_hash": story_input_hash("Kubernetes", row, aliases),
        "label_hash_version": STORY_INPUT_HASH_VERSION,
    }


class StoryDataTests(unittest.TestCase):
    def write(self, directory, rows):
        path = Path(directory) / "stories.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    def test_validated_labels_and_stable_roles(self):
        rows = [story("1", "C", "train"), story("2", "C", "holdout"),
                story("3", "F", "train"), story("4", "F", "holdout")]
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write(temporary, rows)
            snapshot = load_story_snapshot(path, "Kubernetes", ["K8s"])
            train, holdout, history = story_roles(snapshot, comment_holdout_ids={"1"})
            again = story_roles(snapshot, comment_holdout_ids={"1"}, previous=history)
        self.assertEqual([row["id"] for row in train], ["3"])
        self.assertEqual({row["id"] for row in holdout}, {"1", "2", "4"})
        self.assertEqual(len(story_targets(train + holdout)), 4)
        self.assertEqual([row["id"] for row in again[0]], ["3"])
        changed = dict(snapshot, sha256=hashlib.sha256(b"changed").hexdigest())
        with self.assertRaisesRegex(ValueError, "from scratch"):
            story_roles(changed, previous=history)

    def test_cross_level_holdout_excludes_comment_train_and_rejects_warm_start_conflicts(self):
        rows = [story("1", "C", "train"), story("2", "C", "holdout"),
                story("3", "F", "train"), story("4", "F", "holdout")]
        with tempfile.TemporaryDirectory() as temporary:
            snapshot = load_story_snapshot(self.write(temporary, rows), "Kubernetes", ["K8s"])
            train, holdout, history = story_roles(
                snapshot, comment_holdout_ids={"1"}, comment_train_ids={"2", "3"},
            )
            self.assertEqual([row["id"] for row in train], ["3"])
            self.assertEqual([row["id"] for row in holdout], ["1", "4"])
            self.assertEqual(history["excluded"], {"2": "present_in_comment_train"})
            self.assertEqual(
                story_roles(snapshot, comment_holdout_ids={"1"}, comment_train_ids={"2", "3"}, previous=history)[2],
                history,
            )
            legacy = {"source_sha256": snapshot["sha256"],
                      "roles": {"1": "train", "2": "holdout", "3": "train", "4": "holdout"}}
            with self.assertRaisesRegex(ValueError, "from scratch"):
                story_roles(snapshot, comment_holdout_ids={"1"}, previous=legacy)
            _, _, cleaned = story_roles(snapshot, comment_train_ids={"2", "3"}, previous=legacy)
            self.assertEqual(cleaned["excluded"], {"2": "present_in_comment_train"})

    def test_unlabelled_service_inputs_and_stale_dataset_labels(self):
        rows = [story("1", "C", "train"), story("2", "C", "holdout")]
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write(temporary, rows)
            snapshot = load_story_snapshot(path, "Kubernetes", ["K8s"], labeled=False)
            self.assertNotIn("teacher_probabilities", snapshot["items"][0])
            changed = [dict(rows[0]), dict(rows[1])]
            changed[0]["title"] = "Changed after labeling"
            path = self.write(temporary, changed)
            with self.assertRaisesRegex(ValueError, "Stale story label"):
                load_story_snapshot(path, "Kubernetes", ["K8s"])


if __name__ == "__main__":
    unittest.main()
