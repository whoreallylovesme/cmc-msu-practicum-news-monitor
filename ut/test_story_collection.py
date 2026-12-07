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
    "story_collector_under_test", ROOT / "runtime/collector/main.py",
)
collector = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"MONITOR_DATA_DIR": TEMP.name}):
    SPEC.loader.exec_module(collector)
from runtime.web_master import main as web
from sources import HackerNewsSource


CONFIG = {
    "base_url": "https://hn.algolia.com/api/v1",
    "lookback_days": 30,
    "timeout_seconds": 8,
    "min_request_interval_seconds": 0,
    "stories_per_page": 15,
    "requests_per_batch": 12,
    "max_response_bytes": 16000000,
}


class StoryCandidateTests(unittest.TestCase):
    def test_search_is_broad_and_does_not_lexically_filter_titles(self):
        source = HackerNewsSource(CONFIG)
        hits = [
            {"objectID": "1", "title": "Scheduling containers at scale", "created_at_i": 1999999999},
            {"objectID": "2", "title": "Kubernetes is also a Greek word", "created_at_i": 1999999998},
        ]
        with patch.object(source, "get", return_value={"hits": hits, "nbPages": 1}) as get:
            stories, cursor = source.stories(["Kubernetes", "K8s"], None, 10)
        self.assertIsNone(cursor)
        self.assertEqual([story.id for story in stories], ["1", "2"])
        self.assertNotIn("query", get.call_args.args[1])
        self.assertEqual(get.call_args.args[1]["tags"], "story")

    def test_story_limit_and_cursor_preserve_the_remaining_hit(self):
        source = HackerNewsSource({**CONFIG, "stories_per_page": 3, "requests_per_batch": 3})
        hits = [{"objectID": str(index), "title": f"Story {index}", "created_at_i": 1999999998}
                for index in range(3)]
        with patch.object(source, "get", return_value={"hits": hits, "nbPages": 1}) as get, patch(
            "sources.time.time", return_value=1999999999,
        ):
            first, cursor = source.stories(["Kubernetes"], None, 10)
            second, final = source.stories(["Kubernetes"], cursor, 10)
        self.assertEqual([story.id for story in first], ["0", "1"])
        self.assertEqual([story.id for story in second], ["2"])
        self.assertIsNotNone(cursor)
        self.assertIsNone(final)
        self.assertEqual(get.call_count, 2)
        self.assertTrue(all(call.args[1]["page"] == 0 for call in get.call_args_list))

    def test_only_a_selected_thread_is_fetched(self):
        source = HackerNewsSource(CONFIG)
        response = {
            "id": 42, "title": "A semantically relevant story", "created_at_i": 1999999999,
            "children": [{
                "id": 43, "created_at_i": 1999999999, "text": "A useful technical comment",
            }],
        }
        with patch.object(source, "get", return_value=response) as get, patch("sources.time.time", return_value=1999999999):
            story = source.thread("42")
        get.assert_called_once_with("/items/42")
        self.assertEqual([comment.id for comment in story.comments], ["43"])


class LiveImportTests(unittest.TestCase):
    def test_one_model_selects_stories_before_thread_download(self):
        candidates = [
            {"id": "1", "title": "Scheduling containers at scale", "text": "",
             "published_at": "2026-01-01T00:00:00+00:00", "url": "https://example/1", "source": "hacker_news"},
            {"id": "2", "title": "An unrelated story", "text": "A different subject",
             "published_at": "2026-01-01T00:00:00+00:00", "url": "https://example/2", "source": "hacker_news"},
        ]
        calls = []

        def upstream(service, method, path, **kwargs):
            calls.append((service, method, path, kwargs))
            if path == "/models/m/summary":
                return {"id": "m", "entity": "Kubernetes", "version": 3}
            if service == "storage" and path == "/comments":
                return {"items": [], "total": 0}
            if service == "collector" and path == "/stories":
                return {"items": candidates, "next_cursor": "next", "source": "hacker_news"}
            if service == "ml" and path == "/models/m/predict/stories":
                return {"items": [
                    {"story_id": "1", "relevant": True, "relevance": 0.9, "probabilities": [0.9, 0.1]},
                    {"story_id": "2", "relevant": False, "relevance": 0.1, "probabilities": [0.1, 0.9]},
                ]}
            if service == "collector" and path == "/threads":
                return {"items": [{
                    "id": "c1", "story_id": "1", "published_at": "2026-01-01T00:00:00+00:00",
                    "story_title": candidates[0]["title"], "text": "A comment", "parent_text": None,
                    "url": "https://example/c1", "source": "hacker_news",
                }]}
            if service == "storage" and path == "/comments/batch":
                return {"stored": len(kwargs["data"]["items"])}
            raise AssertionError((service, method, path))

        with patch.object(web, "upstream", side_effect=upstream):
            result = web.import_batch(web.ImportRequest(
                entity="Kubernetes", source="hacker_news", model_id="m", limit=10,
            ))
        self.assertEqual(result["candidate_stories"], 2)
        self.assertEqual(result["relevant_stories"], 1)
        self.assertEqual(result["received"], 1)
        threads = next(call for call in calls if call[2] == "/threads")
        self.assertEqual(threads[3]["data"]["story_ids"], ["1"])
        prediction = next(call for call in calls if call[2] == "/models/m/predict/stories")
        self.assertEqual(prediction[3]["data"]["version"], 3)

    def test_live_import_requires_a_trained_model(self):
        with self.assertRaisesRegex(Exception, "model_id"):
            web.import_batch(web.ImportRequest(entity="Kubernetes", source="hacker_news"))

    def test_large_comment_import_is_split_for_storage_contract(self):
        sizes = []

        def upstream(service, method, path, **kwargs):
            size = len(kwargs["data"]["items"])
            sizes.append(size)
            return {"stored": size}

        items = [{"id": str(index)} for index in range(5001)]
        with patch.object(web, "upstream", side_effect=upstream):
            result = web.save_comments("Kubernetes", items)
        self.assertEqual(sizes, [5000, 1])
        self.assertEqual(result["stored"], 5001)


if __name__ == "__main__":
    unittest.main()
