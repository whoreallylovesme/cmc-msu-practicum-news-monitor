import unittest


class PrepareDatasetTests(unittest.TestCase):
    def module(self):
        try:
            import demo.prepare as prepare
        except ImportError as error:
            self.fail(f"demo.prepare is unavailable: {error}")
        return prepare

    def test_clean_html_preserves_text_not_markup(self):
        prepare = self.module()
        self.assertEqual(
            prepare.clean_html("<p>Hello &amp; goodbye</p><p>Second   line</p>"),
            "Hello & goodbye Second line",
        )

    def test_story_selection_uses_comment_count_with_stable_ties(self):
        prepare = self.module()
        hits = [
            {"objectID": "2", "num_comments": 30},
            {"objectID": "1", "num_comments": 30},
            {"objectID": "3", "num_comments": 5},
        ]
        selected = prepare.select_stories(hits, limit=2, minimum_comments=20)
        self.assertEqual([hit["objectID"] for hit in selected], ["1", "2"])

    def test_comment_cap_is_global_deterministic_and_not_per_story(self):
        prepare = self.module()
        stories = [
            {"title": "A", "date": "2025-01-01T00:00:00+00:00", "comments": [
                {"id": str(index), "story_id": "a", "published_at": "2025-01-01T00:00:00+00:00"}
                for index in range(10)
            ]},
            {"title": "B", "date": "2025-01-02T00:00:00+00:00", "comments": [
                {"id": str(index + 10), "story_id": "b", "published_at": "2025-01-02T00:00:00+00:00"}
                for index in range(2)
            ]},
        ]
        first = prepare.select_comments(stories, limit=4, seed="test-v1")
        second = prepare.select_comments(stories, limit=4, seed="test-v1")
        self.assertEqual(first, second)
        self.assertEqual(sum(len(story["comments"]) for story in first), 4)
        self.assertEqual(first[0]["title"], "A")
    def test_cached_input_hash_mismatch_is_rejected(self):
        prepare = self.module()
        if not hasattr(prepare, "validate_cached_labels"):
            self.fail("Cached labels are not validated against current full inputs")
        row = {"id": "1", "story_id": "s", "parent_id": None, "text": "Kubernetes is useful",
               "story_title": "Kubernetes", "parent_text": ""}
        digest = prepare.input_hash("Kubernetes", row, ["K8s"])
        cache = {"labels": {"1": {"input_hash": digest}}}
        self.assertEqual(prepare.validate_cached_labels(cache, [row], "Kubernetes", ["K8s"])["1"], digest)
        with self.assertRaisesRegex(ValueError, "input hash"):
            prepare.validate_cached_labels(cache, [{**row, "text": "Changed"}], "Kubernetes", ["K8s"])

    def test_deleted_intermediate_comment_does_not_become_grandparent_text(self):
        prepare = self.module()
        grandchild = {"id": 4, "created_at_i": 4,
                      "text": "A sufficiently long child comment about Kubernetes"}
        deleted = {"id": 3, "created_at_i": 3, "text": "", "children": [grandchild]}
        root = {"id": 2, "created_at_i": 2, "text": "root comment", "children": [deleted]}
        story = {"id": 1, "title": "Kubernetes", "created_at_i": 1, "children": [root]}
        rows = prepare.flatten_story(story)["comments"]
        child = next(row for row in rows if row["id"] == "4")
        self.assertEqual(child["parent_id"], "3")
        self.assertIsNone(child["parent_text"])


if __name__ == "__main__":
    unittest.main()
