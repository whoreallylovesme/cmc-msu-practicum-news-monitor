import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lib.config.loader import load_project_config


class ProjectConfigTests(unittest.TestCase):
    def test_source_is_single_selector_and_snapshot_is_root_relative(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.json").write_text("[]", encoding="utf-8")
            config = root / "config.yaml"
            config.write_text(
                "monitoring:\n  query: Kubernetes\n  aliases: [K8s]\n  source: hn_snapshot\n"
                "pipeline:\n  teacher: dataset\nsnapshot_path: data.json\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MONITORING_CONFIG": str(config)}, clear=False), patch.dict(
                os.environ, {"MONITOR_DATASET_PATH": ""}, clear=False
            ):
                try:
                    loaded = load_project_config()
                except (KeyError, ValueError) as error:
                    self.fail(f"Single-source config is not supported: {error}")
            self.assertEqual(loaded["monitoring"]["source"], "hn_snapshot")
            self.assertEqual(loaded["snapshot_path"], str((root / "data.json").resolve()))
            self.assertNotIn("offline_demo", loaded)

    def test_live_source_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_text(
                "monitoring:\n  query: Kubernetes\n  source: hacker_news\n"
                "snapshot_path: data.json\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MONITORING_CONFIG": str(config), "MONITOR_DATASET_PATH": ""}):
                try:
                    loaded = load_project_config()
                except (KeyError, ValueError) as error:
                    self.fail(f"Live source config is not supported: {error}")
            self.assertEqual(loaded["monitoring"]["source"], "hacker_news")


if __name__ == "__main__":
    unittest.main()
