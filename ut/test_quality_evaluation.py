import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo" / "quality"))

from metrics import save_result


class QualityEvaluationTests(unittest.TestCase):
    def test_save_result_finalizes_protocol_and_lazy_timing_before_writing(self):
        rows = [{"id": "row", "dataset": "weather_sentiment", "split": "dev", "group_id": "group",
                 "gold_relevant": True, "gold_polarity": "positive"}]
        predictions = [{"id": "row", "dataset": "weather_sentiment", "split": "dev", "revision": "revision",
                        "protocol_sha256": "protocol", "probabilities": [0, 0, 0, .5, .5, 0],
                        "cached": False, "inference_seconds": .25}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            try:
                report = save_result(path, rows, predictions, 0, protocol={"kind": "test"},
                                     initialization_note="Lazy initialization included")
            except TypeError as error:
                self.fail(f"save_result does not accept report metadata: {error}")
            written = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(written, report)
        self.assertEqual(report["model_protocol"], {"kind": "test"})
        self.assertEqual(report["timing"]["callback_seconds_including_lazy_load"], .25)
        self.assertEqual(report["timing"]["note"], "Lazy initialization included")
        self.assertNotIn("warm_inference_seconds", report["timing"])

    def test_shared_evaluation_loop_preserves_result_metadata(self):
        try:
            import evaluation
        except ImportError as error:
            self.fail(f"Shared quality evaluation is unavailable: {error}")
        row = {"id": "row", "split": "dev"}
        predictions = [{"protocol_sha256": "1234567890abcdef"}]
        report = {"metrics": {"score": 1.0}}
        config = {"datasets": ["weather_sentiment"], "split": "dev", "mark_target": False,
                  "bootstrap_samples": 0}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "reports"
            with patch.object(evaluation, "read_split", return_value=[row]), patch.object(
                evaluation, "label_with", return_value=predictions
            ) as label, patch.object(evaluation, "save_result", return_value=report) as save:
                results = evaluation.evaluate_datasets(
                    config, Path(temporary), output, revision="revision", protocol={"kind": "test"},
                    predict=lambda *_args: [0, 0, 1, 0, 0, 0], initialization_note="Lazy model",
                    result_metadata={"model_id": "model", "version": 3},
                )
            self.assertTrue(output.is_dir())
            self.assertEqual(label.call_args.kwargs["mark_target"], False)
            self.assertEqual(label.call_args.kwargs["protocol"], {"kind": "test"})
            self.assertEqual(save.call_args.args[3], 0)
            self.assertEqual(save.call_args.kwargs["protocol"], {"kind": "test"})
            self.assertEqual(save.call_args.kwargs["initialization_note"], "Lazy model")
            self.assertEqual(results, [{
                "dataset": "weather_sentiment", "split": "dev",
                "result": str(output / "weather_sentiment_dev_revision_1234567890ab.json"),
                "metrics": {"score": 1.0}, "model_id": "model", "version": 3,
            }])


if __name__ == "__main__":
    unittest.main()
