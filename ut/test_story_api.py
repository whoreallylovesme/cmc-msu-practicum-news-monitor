"""Comment and story API calls must use the same explicitly selected model version."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
TEMP = tempfile.TemporaryDirectory()
SPEC = importlib.util.spec_from_file_location("ml_api_under_test", ROOT / "runtime/ml/main.py")
ml = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"MONITOR_DATA_DIR": TEMP.name}):
    SPEC.loader.exec_module(ml)


class ModelApiTests(unittest.TestCase):
    def test_comment_and_story_share_pinned_artifact(self):
        artifact = {"kind": "encoder"}
        comment = ml.Inference.model_validate({
            "version": 7, "items": [{"id": "c1", "story_id": "s1", "text": "Kubernetes"}],
        })
        story = ml.StoryInference.model_validate({
            "version": 7, "items": [{
                "id": "s1", "title": "Kubernetes", "text": "",
                "published_at": "2026-01-01T00:00:00Z",
                "url": "https://example.test/s1", "source": "hacker_news",
            }],
        })
        with patch.object(ml, "load_artifact", return_value=(artifact, 7)) as load, patch.object(
            ml.student, "predictions", return_value=[{"comment_id": "c1", "relevant": True}],
        ) as predict_comment, patch.object(
            ml.student, "predict_stories", return_value=[{"story_id": "s1", "relevant": True}],
        ) as predict_story:
            self.assertEqual(ml.predict("m1", comment)["version"], 7)
            self.assertEqual(ml.predict_stories("m1", story)["version"], 7)
        self.assertEqual(load.call_args_list, [call("m1", 7), call("m1", 7)])
        self.assertIs(predict_comment.call_args.args[0], artifact)
        self.assertIs(predict_story.call_args.args[0], artifact)
    def test_cascade_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "joint"):
            ml.configured_metadata({
                "architecture": "cascade", "student_relevance": {}, "student_sentiment": {},
            })


if __name__ == "__main__":
    unittest.main()
