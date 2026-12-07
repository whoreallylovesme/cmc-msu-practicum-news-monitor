import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from demo import prepare_stories as prepare


class PrepareStoriesTests(unittest.TestCase):
    def test_snapshot_stories_are_candidates_without_title_gate(self):
        document = [{
            "title": "A title without the target name", "date": "2026-01-01T00:00:00+00:00",
            "comments": [{"story_id": "42"}],
        }]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "comments.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            rows = prepare.snapshot_candidates(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "42")

    def test_broad_collection_has_no_entity_query(self):
        saved = [{"id": str(index), "title": f"Saved {index}", "text": "",
                  "published_at": "2026-01-01T00:00:00+00:00"} for index in range(4)]
        calls = []

        def fetch(url, **kwargs):
            calls.append(url)
            page = parse_qs(urlsplit(url).query)["page"][0]
            offset = int(page) * 15
            return {"hits": [{"objectID": str(100 + offset + index), "title": f"Broad {offset + index}",
                              "created_at_i": 1767225600} for index in range(15)]}

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stories.json"
            config = {
                "request_timeout": 1, "start": "2025-01-01T00:00:00+00:00",
                "end": "2025-07-01T00:00:00+00:00", "output": "unused.json",
                "story_pages": 2, "story_broad_limit": 20, "story_selection_version": "test-v1",
                "story_raw_output": str(output), "entity": "Kubernetes",
            }
            with patch.object(prepare, "snapshot_candidates", return_value=saved), patch.object(
                prepare, "fetch_json", side_effect=fetch,
            ), patch.object(prepare.time, "sleep"):
                result = prepare.collect(config)
            rows = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["comment_snapshot_stories"], 4)
        self.assertEqual(len(rows), 24)
        self.assertEqual({row["split"] for row in rows}, {"train", "holdout"})
        for url in calls:
            query = parse_qs(urlsplit(url).query)
            self.assertNotIn("query", query)
            self.assertEqual(query["tags"], ["story"])

    def test_split_is_deterministic_and_contains_both_classes(self):
        rows = [{"id": f"{label}-{index}", "label": label} for label in ("C", "F") for index in range(10)]
        first = [dict(row) for row in rows]
        second = [dict(row) for row in rows]
        prepare.split_roles(first, "split-v1")
        prepare.split_roles(second, "split-v1")
        self.assertEqual(first, second)
        for label in ("C", "F"):
            selected = [row for row in first if row["label"] == label]
            self.assertEqual({row["split"] for row in selected}, {"train", "holdout"})
    def test_origin_metadata_exposes_sampling_limitations(self):
        rows = [
            {"id": "1", "label": "C", "split": "train", "published_at": "2025-01-01"},
            {"id": "2", "label": "F", "split": "holdout", "published_at": "2025-02-01"},
            {"id": "3", "label": "F", "split": "train", "published_at": "2025-06-30"},
        ]
        prepare.add_origins(rows, {"1", "2"})
        summary = prepare.origin_summary(rows)
        self.assertEqual(summary["comment_snapshot"]["classes"], {"C": 1, "F": 1})
        self.assertEqual(summary["broad_hn"]["stories"], 1)
        self.assertEqual(summary["broad_hn"]["min_published_at"], "2025-06-30")


if __name__ == "__main__":
    unittest.main()
