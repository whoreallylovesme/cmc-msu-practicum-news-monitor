from pathlib import Path
import tempfile
import unittest


class DemoSupportTests(unittest.TestCase):
    def test_load_demo_config_reads_yaml_and_validates_dataset(self):
        try:
            from demo.support import load_demo_config
        except ImportError as error:
            self.fail(f"demo.support is unavailable: {error}")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "demo.yaml"
            path.write_text("dataset: 1k\nwith_teacher: false\n", encoding="utf-8")
            selected, settings = load_demo_config(path, [])
            self.assertEqual(selected, path.resolve())
            self.assertEqual(settings, {"dataset": "1k", "with_teacher": False})
            path.write_text("dataset: other\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset must be 1k or 10k"):
                load_demo_config(path, [])

    def test_demo_support_is_available_in_ml_image(self):
        root = Path(__file__).resolve().parents[1]
        dockerfile = (root / "runtime/ml/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY demo/support.py ./demo/support.py", dockerfile)


if __name__ == "__main__":
    unittest.main()
