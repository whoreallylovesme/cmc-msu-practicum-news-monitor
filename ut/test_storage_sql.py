"""Storage lifecycle: import, search, scoring and invalidation after editing."""

from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/storage")]
from runtime.storage.main import Settings, create_app


class StorageTests(unittest.TestCase):
    def test_comment_lifecycle_invalidates_stale_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            settings = Settings(
                host="127.0.0.1", port=8000, data_dir=Path(temporary),
                database=Path("monitor.sqlite3"), log=Path("storage.jsonl"),
                busy_timeout_seconds=1, log_max_bytes=10000, log_backups=1,
            )
            with TestClient(create_app(settings)) as client:
                comment = {
                    "id": "c1", "story_id": "s1", "parent_id": None,
                    "published_at": "2026-01-01T00:00:00Z", "story_title": "Kubernetes",
                    "text": "Kubernetes release", "parent_text": None,
                    "url": "https://example.test/c1", "source": "hacker_news",
                }
                response = client.post("/comments/batch", json={"entity": "Kubernetes", "items": [comment]})
                self.assertEqual(response.status_code, 200, response.text)
                found = client.get("/comments", params={"entity": "Kubernetes", "query": "release"}).json()
                self.assertEqual(found["total"], 1)
                current = client.get("/comments/c1", params={"entity": "Kubernetes"}).json()
                response = client.post("/predictions/batch", json={
                    "entity": "Kubernetes", "model_id": "m1", "items": [{
                        "comment_id": "c1", "probabilities": [0, 0, 1, 0, 0, 0],
                        "score": .5, "relevant": True, "content_hash": current["content_hash"],
                    }],
                })
                self.assertEqual(response.status_code, 200, response.text)
                params = {"entity": "Kubernetes", "model_id": "m1"}
                self.assertEqual(client.get("/predictions", params=params).json()["total"], 1)
                response = client.put("/comments/c1", params={"entity": "Kubernetes"},
                                      json={**comment, "text": "Updated Kubernetes release"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(client.get("/predictions", params=params).json()["total"], 0)
                self.assertEqual(client.delete("/comments/c1", params={"entity": "Kubernetes"}).status_code, 200)
                self.assertEqual(client.get("/comments/c1", params={"entity": "Kubernetes"}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
