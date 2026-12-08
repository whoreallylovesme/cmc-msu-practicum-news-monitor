"""Download absent or corrupt pinned model files, and reuse a verified cache."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from lib.ml.assets import asset_spec, ensure_asset


class ModelAssetTests(unittest.TestCase):
    def test_missing_model_is_downloaded_once_and_corrupt_cache_is_replaced(self):
        data = b"pinned model weights"
        spec = asset_spec({
            "path": "https://huggingface.co/example/model/resolve/" + "a" * 40 + "/pytorch_model.bin",
            "is_local": False, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
        })
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.side_effect = lambda _size: iter([data])
        with tempfile.TemporaryDirectory() as temporary, patch(
            "lib.ml.assets.requests.get", return_value=response,
        ) as download:
            first = ensure_asset(spec, temporary)
            self.assertEqual(first.read_bytes(), data)
            self.assertEqual(ensure_asset(spec, temporary), first)
            self.assertEqual(download.call_count, 1)
            first.write_bytes(b"corrupt")
            self.assertEqual(ensure_asset(spec, temporary).read_bytes(), data)
            self.assertEqual(download.call_count, 2)

    def test_bad_download_is_not_published(self):
        spec = asset_spec({
            "path": "https://example.test/model.safetensors", "is_local": False,
            "sha256": hashlib.sha256(b"expected").hexdigest(),
        })
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = iter([b"wrong weights"])
        with tempfile.TemporaryDirectory() as temporary, patch(
            "lib.ml.assets.requests.get", return_value=response,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure_asset(spec, temporary)
            self.assertFalse(list(Path(temporary).glob("*.bin")))
            self.assertFalse(list(Path(temporary).glob("*.part")))
