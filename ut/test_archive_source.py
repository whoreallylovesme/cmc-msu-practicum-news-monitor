import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/collector"))

from sources import ArchiveSource


class ArchiveSourceTests(unittest.TestCase):
    def test_prepared_snapshot_replays_all_selected_stories_without_title_gate(self):
        story = {
            "title": "A title selected through another searchable field",
            "date": "2025-01-01T00:00:00+00:00",
            "url": "https://news.ycombinator.com/item?id=1",
            "comments": [{
                "id": "2", "story_id": "1", "parent_id": "1",
                "published_at": "2025-01-01T00:00:00+00:00",
                "story_title": "A title selected through another searchable field",
                "text": "A comment selected for the prepared snapshot", "parent_text": None,
                "url": "https://news.ycombinator.com/item?id=2", "source": "hacker_news",
            }],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "snapshot.json"
            path.write_text(json.dumps([story]), encoding="utf-8")
            source = ArchiveSource(path, name="hn_snapshot")
            news, cursor = source.batch(["Kubernetes"], None, 10)
        self.assertIsNone(cursor)
        self.assertEqual(len(news), 1)
        self.assertEqual(len(news[0].comments), 1)


if __name__ == "__main__":
    unittest.main()
