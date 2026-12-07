import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]

TEMP = tempfile.TemporaryDirectory()
SPEC = importlib.util.spec_from_file_location("ml_story_api_under_test", ROOT / "runtime/ml/main.py")
ml = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"MONITOR_DATA_DIR": TEMP.name}):
    SPEC.loader.exec_module(ml)


class StoryApiTests(unittest.TestCase):
    def test_story_and_comment_routes_share_the_same_artifact_version(self):
        artifact = {"kind": "encoder", "input_format": "two-level-test"}
        story_payload = ml.StoryInference.model_validate({
            "version": 7,
            "items": [{
                "id": "s1", "title": "A story", "text": "Self text",
                "published_at": "2026-01-01T00:00:00+00:00",
                "url": "https://example/story", "source": "hacker_news",
            }],
        })
        story_result = [{"story_id": "s1", "relevant": True, "relevance": 0.8,
                         "probabilities": [0.8, 0.2]}]
        with patch.object(ml, "load_artifact", return_value=(artifact, 7)) as load, patch.object(
            ml.student, "predict_stories", return_value=story_result,
        ) as predict:
            response = ml.predict_stories("model", story_payload)
        load.assert_called_once_with("model", 7)
        self.assertIs(predict.call_args.args[0], artifact)
        self.assertEqual(predict.call_args.args[1][0]["story_id"], "s1")
        self.assertEqual(predict.call_args.args[1][0]["story_title"], "A story")
        self.assertEqual(response["version"], 7)

        comment_payload = ml.Inference.model_validate({
            "version": 7, "items": [{"id": "c1", "story_id": "s1", "text": "A comment"}],
        })
        with patch.object(ml, "load_artifact", return_value=(artifact, 7)), patch.object(
            ml.student, "predictions", return_value=[{"comment_id": "c1", "relevant": True}],
        ) as predict:
            response = ml.predict("model", comment_payload)
        self.assertIs(predict.call_args.args[0], artifact)
        self.assertEqual(response["version"], 7)
    def test_incremental_rejects_changed_story_dataset_before_skipping(self):
        model = {"entity": "Kubernetes", "kind": "encoder", "version": 1,
                 "status": "training", "versions": []}
        job = {"model_id": "m", "teacher": "dataset", "mode": "incremental",
               "limit": 10, "status": "queued"}
        state = {"models": {"m": model}, "jobs": {"j": job}}
        prior = {"training_history": {}, "story_training": {"source_sha256": "old"}}
        with patch.object(ml, "STATE", state), patch.object(ml.REGISTRY, "load", return_value=prior), patch.object(
            ml, "persist",
        ), patch.object(ml.requests, "Session"), patch.object(
            ml, "teacher_snapshot", return_value=None,
        ), patch.object(ml, "story_snapshot", return_value={"sha256": "new"}), patch.object(
            ml, "eligible_comments", side_effect=AssertionError("Comments must not be fetched before story validation"),
        ), patch.object(ml.LOGGER, "exception"):
            ml.train_job("j")
        self.assertEqual(job["status"], "failed")
        self.assertIn("Story dataset changed", job["error"])
        self.assertEqual(model["status"], "ready")


if __name__ == "__main__":
    unittest.main()
