"""Storage SQL resources preserve packaging and SQLite behavior."""

import importlib.util
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
STORAGE = ROOT / "runtime/storage"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STORAGE))

from runtime.storage import main as storage


RESOURCES = {
    "schema.sql": "SCHEMA",
    "legacy_score_migration.sql": "LEGACY_SCORE_MIGRATION",
    "upsert_comment.sql": "UPSERT_COMMENT",
    "upsert_prediction.sql": "UPSERT_PREDICTION",
    "upsert_label.sql": "UPSERT_LABEL",
    "select_comment_content_hash.sql": "SELECT_COMMENT_CONTENT_HASH",
    "health.sql": "HEALTH_CHECK",
    "count_comments.sql": "COUNT_COMMENTS",
    "list_comments.sql": "LIST_COMMENTS",
    "get_comment.sql": "GET_COMMENT",
    "delete_comment.sql": "DELETE_COMMENT",
    "count_predictions.sql": "COUNT_PREDICTIONS",
    "list_predictions.sql": "LIST_PREDICTIONS",
    "analytics.sql": "ANALYTICS",
    "count_labels.sql": "COUNT_LABELS",
    "list_labels.sql": "LIST_LABELS",
}


class SqlResourceTests(unittest.TestCase):
    def test_complete_resources_load_relative_to_database_module(self):
        missing = [filename for filename in RESOURCES if not (STORAGE / "sql" / filename).is_file()]
        self.assertFalse(missing, f"Missing SQL resources: {missing}")
        for filename in RESOURCES:
            with self.subTest(resource=filename):
                path = STORAGE / "sql" / filename
                self.assertTrue(sqlite3.complete_statement(path.read_text(encoding="utf-8")))

        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as working_directory:
            copied = Path(temporary) / "storage"
            copied.mkdir()
            shutil.copy2(STORAGE / "database.py", copied / "database.py")
            shutil.copytree(STORAGE / "sql", copied / "sql")
            schema_path = copied / "sql/schema.sql"
            schema_path.write_text(schema_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

            spec = importlib.util.spec_from_file_location("packaged_storage_database", copied / "database.py")
            module = importlib.util.module_from_spec(spec)
            previous_directory = Path.cwd()
            try:
                os.chdir(working_directory)
                spec.loader.exec_module(module)
            finally:
                os.chdir(previous_directory)

            for filename, constant in RESOURCES.items():
                with self.subTest(constant=constant):
                    self.assertEqual(
                        getattr(module, constant),
                        (copied / "sql" / filename).read_text(encoding="utf-8"),
                    )

            database = module.Database(Path(temporary) / "packaged.sqlite3", 1)
            database.initialize()
            record = {
                "entity": "ChatGPT", "id": "c", "story_id": "s", "parent_id": None,
                "published_at": "2026-01-01T00:00:00.000000Z", "story_title": "Story",
                "text": "Comment", "parent_text": None, "url": "https://example.test",
                "source": "hacker_news", "content_hash": "hash",
            }
            with database.connect(write=True) as connection:
                connection.execute(module.UPSERT_COMMENT, record)
            with database.connect() as connection:
                row = connection.execute(
                    module.GET_COMMENT, {"entity": "ChatGPT", "comment_id": "c"}
                ).fetchone()
            self.assertEqual(row["text"], "Comment")


class StorageApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data_dir = Path(temporary.name)
        settings = storage.Settings(
            host="127.0.0.1",
            port=8000,
            data_dir=self.data_dir,
            database=Path("monitor.sqlite3"),
            log=Path("storage.jsonl"),
            busy_timeout_seconds=1,
            log_max_bytes=10000,
            log_backups=1,
        )
        self.client = TestClient(storage.create_app(settings))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def comment(self, comment_id, published_at, text, parent_text=None, source="hacker_news"):
        return {
            "id": comment_id,
            "story_id": "story",
            "parent_id": "parent" if parent_text is not None else None,
            "published_at": published_at,
            "story_title": "Story",
            "text": text,
            "parent_text": parent_text,
            "url": f"https://example.test/{comment_id}",
            "source": source,
        }

    def save_comments(self, items):
        response = self.client.post("/comments/batch", json={"entity": "ChatGPT", "items": items})
        self.assertEqual(response.status_code, 200, response.text)

    def prediction(self, comment_id, score=None, content_hash=None):
        relevant = score is not None
        return {
            "comment_id": comment_id,
            "probabilities": [0, 0, 1, 0, 0, 0] if relevant else [0, 0, 0, 0, 0, 1],
            "score": score,
            "relevant": relevant,
            "content_hash": content_hash,
        }

    def label(self, comment_id, content_hash=None):
        return {
            "comment_id": comment_id,
            "probabilities": [0, 0, 1, 0, 0, 0],
            "content_hash": content_hash,
            "input_hash": "input",
        }

    def content_hash(self, comment_id):
        response = self.client.get(f"/comments/{comment_id}", params={"entity": "ChatGPT"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["content_hash"]

    def test_pagination_fts_punctuation_and_null_parent_updates(self):
        original = self.comment("a", "2026-01-01T00:00:00Z", "Alpha")
        self.save_comments([
            original,
            self.comment("b", "2026-01-02T00:00:00Z", "Beta", "Shared parent"),
            self.comment("c", "2026-01-03T00:00:00Z", "Gamma"),
        ])

        response = self.client.put(
            "/comments/a", params={"entity": "ChatGPT"},
            json=self.comment("a", "2026-01-01T00:00:00Z", "Alpha", "Recovered parent"),
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = self.client.get("/comments", params={"entity": "ChatGPT", "query": "Recovered"}).json()
        self.assertEqual([item["id"] for item in result["items"]], ["a"])
        response = self.client.put("/comments/a", params={"entity": "ChatGPT"}, json=original)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            self.client.get("/comments", params={"entity": "ChatGPT", "query": "Recovered"}).json()["total"],
            0,
        )

        first_page = self.client.get(
            "/comments", params={"entity": "ChatGPT", "limit": 2, "offset": 0}
        ).json()
        second_page = self.client.get(
            "/comments", params={"entity": "ChatGPT", "limit": 2, "offset": 2}
        ).json()
        self.assertEqual(first_page["total"], 3)
        self.assertEqual([item["id"] for item in first_page["items"]], ["c", "b"])
        self.assertEqual([item["id"] for item in second_page["items"]], ["a"])
        dates = self.client.get("/comments", params={
            "entity": "ChatGPT", "from_date": "2026-01-02", "to_date": "2026-01-03",
        }).json()
        self.assertEqual([item["id"] for item in dates["items"]], ["b"])

        response = self.client.post("/predictions/batch", json={
            "entity": "ChatGPT", "model_id": "m",
            "items": [self.prediction("a", .5), self.prediction("b"), self.prediction("c", 1)],
        })
        self.assertEqual(response.status_code, 200, response.text)
        parameters = {"entity": "ChatGPT", "model_id": "m"}
        self.assertEqual(self.client.get("/predictions", params={**parameters, "query": "!!!"}).json()["total"], 0)
        parent = self.client.get("/predictions", params={**parameters, "query": "parent"}).json()
        self.assertEqual([item["id"] for item in parent["items"]], ["b"])
        page = self.client.get("/predictions", params={**parameters, "limit": 2, "offset": 1}).json()
        self.assertEqual(page["total"], 3)
        self.assertEqual([item["id"] for item in page["items"]], ["b", "a"])

        response = self.client.delete("/comments/b", params={"entity": "ChatGPT"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get("/comments/b", params={"entity": "ChatGPT"}).status_code, 404)
        self.assertEqual(self.client.get("/comments", params={"entity": "ChatGPT", "query": "parent"}).json()["total"], 0)
        self.assertEqual(self.client.get("/predictions", params=parameters).json()["total"], 2)

    def test_stale_batches_are_atomic_and_content_changes_invalidate_scores(self):
        self.save_comments([
            self.comment("a", "2026-01-01T00:00:00Z", "Alpha"),
            self.comment("b", "2026-01-02T00:00:00Z", "Beta"),
        ])
        valid_hash = self.content_hash("a")
        stale_hash = "0" * 64
        prediction_parameters = {"entity": "ChatGPT", "model_id": "m"}
        label_parameters = {"entity": "ChatGPT", "teacher": "teacher"}

        response = self.client.post("/predictions/batch", json={
            **prediction_parameters,
            "items": [
                self.prediction("a", .5, valid_hash),
                self.prediction("b", .5, stale_hash),
            ],
        })
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.client.get("/predictions", params=prediction_parameters).json()["total"], 0)

        response = self.client.post("/labels/batch", json={
            **label_parameters,
            "items": [self.label("a", valid_hash), self.label("b", stale_hash)],
        })
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.client.get("/labels", params=label_parameters).json()["total"], 0)

        response = self.client.post("/predictions/batch", json={
            **prediction_parameters, "items": [self.prediction("a", .5)],
        })
        self.assertEqual(response.status_code, 200, response.text)
        response = self.client.post("/labels/batch", json={
            **label_parameters, "items": [self.label("a")],
        })
        self.assertEqual(response.status_code, 200, response.text)
        labels = self.client.get(
            "/labels", params={**label_parameters, "limit": 1, "offset": 0}
        ).json()
        self.assertEqual(labels["total"], 1)
        self.assertEqual(labels["items"][0]["comment_id"], "a")
        self.assertEqual(labels["items"][0]["probabilities"], [0, 0, 1, 0, 0, 0])
        self.assertEqual(labels["items"][0]["content_hash"], valid_hash)
        response = self.client.put(
            "/comments/a", params={"entity": "ChatGPT"},
            json=self.comment("a", "2026-01-01T00:00:00Z", "Changed"),
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get("/predictions", params=prediction_parameters).json()["total"], 0)
        self.assertEqual(self.client.get("/labels", params=label_parameters).json()["total"], 0)

    def test_health_and_analytics_keep_monday_buckets_shape_and_order(self):
        self.save_comments([
            self.comment("sunday", "2026-01-04T12:00:00Z", "Sunday", source="zeta"),
            self.comment("monday", "2026-01-05T12:00:00Z", "Monday", source="alpha"),
            self.comment("tuesday", "2026-01-06T12:00:00Z", "Tuesday", source="zeta"),
            self.comment("next", "2026-01-12T12:00:00Z", "Next", source="beta"),
        ])
        response = self.client.post("/predictions/batch", json={
            "entity": "ChatGPT", "model_id": "m",
            "items": [
                self.prediction("sunday", .5),
                self.prediction("monday"),
                self.prediction("tuesday", 1),
            ],
        })
        self.assertEqual(response.status_code, 200, response.text)

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200, health.text)
        self.assertEqual(health.json(), {"status": "ok", "service": "storage"})
        response = self.client.get(
            "/analytics", params={"entity": "ChatGPT", "model_id": "m", "bucket": "week"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "summary": {"comments": 4, "mentions": 2, "scored": 3, "relevant": 2, "score": .75},
            "periods": [
                {"date": "2025-12-29", "comments": 1, "mentions": 1, "scored": 1, "relevant": 1, "score": .5},
                {"date": "2026-01-05", "comments": 2, "mentions": 1, "scored": 2, "relevant": 1, "score": 1},
                {"date": "2026-01-12", "comments": 1, "mentions": 0, "scored": 0, "relevant": 0, "score": None},
            ],
            "sources": [
                {"source": "zeta", "comments": 2, "mentions": 2, "scored": 2, "relevant": 2, "score": .75},
                {"source": "alpha", "comments": 1, "mentions": 0, "scored": 1, "relevant": 0, "score": None},
                {"source": "beta", "comments": 1, "mentions": 0, "scored": 0, "relevant": 0, "score": None},
            ],
        })
        days = self.client.get(
            "/analytics", params={"entity": "ChatGPT", "model_id": "m", "bucket": "day"}
        ).json()
        self.assertEqual(
            [period["date"] for period in days["periods"]],
            ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-12"],
        )


if __name__ == "__main__":
    unittest.main()
