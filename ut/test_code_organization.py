import hashlib
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CodeOrganizationTests(unittest.TestCase):
    def test_all_package_initializers_are_empty(self):
        for directory in ("lib", "runtime", "demo", "ut"):
            for path in (ROOT / directory).rglob("__init__.py"):
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertEqual(path.read_bytes(), b"")

    def test_lib_root_contains_only_its_package_initializer(self):
        self.assertEqual([path.name for path in (ROOT / "lib").glob("*.py")], ["__init__.py"])

    def test_domain_modules_and_shared_demo_modules_exist(self):
        paths = (
            "lib/api/client.py",
            "lib/api/contracts.py",
            "lib/api/http.py",
            "lib/api/teacher.py",
            "lib/cli/helpers.py",
            "lib/config/loader.py",
            "lib/io/hashing.py",
            "lib/io/paths.py",
            "lib/io/prompts.py",
            "lib/ml/assets.py",
            "lib/ml/fingerprints.py",
            "lib/ml/inference.py",
            "lib/ml/sentiment.py",
            "lib/ml/supervision.py",
            "lib/ml/training_sources.py",
            "lib/news/models.py",
            "demo/support.py",
            "demo/quality/evaluation.py",
        )
        for relative in paths:
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).is_file())

    def test_datasets_and_manifests_live_under_demo_data(self):
        names = (
            "hn_1k.json", "hn_10k.json", "hn_1k.metadata.json", "hn_10k.metadata.json",
            "newsmtsc_train.jsonl", "newsmtsc_train.metadata.yaml",
            "training_sources.yaml", "weather_benchmark.yaml",
        )
        for name in names:
            with self.subTest(path=name):
                self.assertTrue((ROOT / "demo/data" / name).is_file())
        for name in names[:-1]:
            with self.subTest(old_path=name):
                self.assertFalse((ROOT / "demo" / name).exists())
        self.assertFalse((ROOT / "demo/quality/weather_benchmark.yaml").exists())

    def test_ml_image_contains_complete_demo_data_directory(self):
        dockerfile = (ROOT / "runtime/ml/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("COPY demo/data ./demo/data", dockerfile)

    def test_runtime_common_is_removed_from_source_and_images(self):
        self.assertFalse((ROOT / "runtime/common").exists())
        for service in ("ml", "storage", "teacher"):
            with self.subTest(service=service):
                dockerfile = (ROOT / "runtime" / service / "Dockerfile").read_text(encoding="utf-8")
                self.assertIn("COPY lib ./lib", dockerfile)
                self.assertNotIn("COPY runtime/common ./runtime/common", dockerfile)

    def test_bytes_sha256_hashes_raw_bytes(self):
        try:
            from lib.io.hashing import bytes_sha256
        except ImportError as error:
            self.fail(f"lib.io.hashing is unavailable: {error}")
        self.assertEqual(bytes_sha256(b"model\x00bytes"), hashlib.sha256(b"model\x00bytes").hexdigest())

    def test_resolve_path_uses_project_root_only_for_relative_paths(self):
        try:
            from lib.io.paths import resolve_path
        except ImportError as error:
            self.fail(f"lib.io.paths is unavailable: {error}")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            absolute = root / "absolute.yaml"
            self.assertEqual(resolve_path("relative.yaml", root), root / "relative.yaml")
            self.assertEqual(resolve_path(absolute, Path("unused")), absolute)

    def test_forwarded_headers_exclude_unrelated_headers(self):
        try:
            from lib.api.http import forwarded_headers
        except ImportError as error:
            self.fail(f"lib.api.http is unavailable: {error}")
        headers = {
            "content-type": "application/json",
            "content-disposition": "attachment",
            "www-authenticate": "Basic",
            "x-internal": "hidden",
        }
        self.assertEqual(forwarded_headers(headers), {
            "content-type": "application/json",
            "content-disposition": "attachment",
            "www-authenticate": "Basic",
        })


if __name__ == "__main__":
    unittest.main()
