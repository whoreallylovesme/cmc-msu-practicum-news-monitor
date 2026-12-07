import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/collector"))
sys.path.insert(0, str(ROOT / "runtime/web_master"))

TEMP = tempfile.TemporaryDirectory()
SPEC = importlib.util.spec_from_file_location(
    "collector_source_under_test", ROOT / "runtime/collector/main.py",
)
collector = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"MONITOR_DATA_DIR": TEMP.name}):
    SPEC.loader.exec_module(collector)
from runtime.web_master import main as web


class SourceDefaultTests(unittest.TestCase):
    def test_collector_uses_configured_source_when_request_omits_it(self):
        class Provider:
            requires_network = False
            def batch(self, terms, cursor, limit):
                return [], None
        with patch.dict(collector.SOURCES, {"configured": Provider()}), patch.dict(
            collector.PROJECT["monitoring"], {"source": "configured"}
        ):
            result = collector.get_batch(collector.BatchRequest(entity="Kubernetes"))
        self.assertEqual(result["source"], "configured")

    def test_web_master_forwards_configured_source_when_request_omits_it(self):
        response = {"items": [], "next_cursor": None, "source": "configured"}
        with patch.object(web, "upstream", return_value=response) as upstream, patch.dict(
            web.MONITORING, {"source": "configured"}
        ):
            result = web.import_batch(web.ImportRequest(entity="Kubernetes"))
        self.assertEqual(upstream.call_args.kwargs["data"]["source"], "configured")
        self.assertEqual(result["received"], 0)


if __name__ == "__main__":
    unittest.main()
