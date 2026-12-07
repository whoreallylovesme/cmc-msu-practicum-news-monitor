"""CPU-only contract and scoring tests for story relevance labeling."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.api.teacher import (
    INPUT_HASH_VERSION,
    STORY_INPUT_HASH_VERSION,
    StoryTeacherLabel,
    StoryTeacherRequest,
    TeacherStory,
    canonical_story_input,
    input_hash,
    story_input_hash,
)

SPEC = importlib.util.spec_from_file_location("teacher_story_model_under_test", ROOT / "runtime/teacher/model.py")
teacher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(teacher)


def load_teacher_main():
    original_path = sys.path.copy()
    previous_model = sys.modules.pop("model", None)
    try:
        spec = importlib.util.spec_from_file_location(
            "teacher_story_main_under_test", ROOT / "runtime/teacher/main.py",
        )
        main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(main)
        return main
    finally:
        sys.path[:] = original_path
        if previous_model is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = previous_model


def story_request(items=None):
    return StoryTeacherRequest.model_validate({
        "entity": "Kubernetes",
        "aliases": ["K8s"],
        "items": items if items is not None else [{"id": "42", "title": "Kubernetes 1.34 released"}],
    })


class StoryContractTests(unittest.TestCase):
    def test_request_accepts_optional_self_text_and_requires_unique_bounded_ids(self):
        request = story_request([
            {"id": "1", "title": "First"},
            {"id": "2", "title": "Second", "text": "HN self-text"},
        ])
        self.assertIsNone(request.items[0].text)
        self.assertEqual(request.items[1].text, "HN self-text")
        self.assertEqual(request.entity, "Kubernetes")
        self.assertEqual(story_request([{"id": str(index), "title": "Story"} for index in range(100)]).items[-1].id, "99")
        for items in (
            [],
            [{"id": "duplicate", "title": "One"}, {"id": "duplicate", "title": "Two"}],
            [{"id": str(index), "title": "Story"} for index in range(101)],
        ):
            with self.subTest(count=len(items)), self.assertRaises(ValidationError):
                story_request(items)

    def test_story_hash_has_separate_version_and_covers_every_raw_input(self):
        item = TeacherStory(id="42", title="A story", text="Self-text")
        self.assertNotEqual(STORY_INPUT_HASH_VERSION, INPUT_HASH_VERSION)
        self.assertEqual(
            story_input_hash(" Kubernetes ", item, ["K8s"]),
            story_input_hash("Kubernetes", item.model_dump(), ["K8s"]),
        )
        self.assertNotEqual(story_input_hash("Kubernetes", item), input_hash(
            "Kubernetes", {"id": "42", "story_id": "42", "title": "A story", "text": "Self-text"},
        ))
        digest = story_input_hash("Kubernetes", item, ["K8s"])
        changes = (
            ("entity", "Other", item, ["K8s"]),
            ("aliases", "Kubernetes", item, ["Kubernetes"]),
            ("id", "Kubernetes", TeacherStory(id="43", title=item.title, text=item.text), ["K8s"]),
            ("title", "Kubernetes", TeacherStory(id=item.id, title="Changed", text=item.text), ["K8s"]),
            ("text", "Kubernetes", TeacherStory(id=item.id, title=item.title, text="Changed"), ["K8s"]),
        )
        for name, entity, changed, aliases in changes:
            with self.subTest(field=name):
                self.assertNotEqual(digest, story_input_hash(entity, changed, aliases))
        canonical = canonical_story_input("Kubernetes", item, ["K8s"])
        self.assertEqual(set(canonical["item"]), {"id", "title", "text"})
        self.assertEqual(canonical["schema"], STORY_INPUT_HASH_VERSION)

    def test_story_response_has_six_probability_slots_with_only_c_and_f(self):
        label = StoryTeacherLabel.model_validate({
            "story_id": "42", "probabilities": [0, 0, 0.25, 0, 0, 0.75],
            "input_hash": "a" * 64,
        })
        self.assertEqual(label.probabilities[2:], [0.25, 0, 0, 0.75])
        for probabilities in ([0.25, 0, 0.25, 0, 0, 0.5], [0, 0, 0.5, 0, 0, 0.4], [0, 0, 0.5, 0, 0]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValidationError):
                StoryTeacherLabel.model_validate({
                    "story_id": "42", "probabilities": probabilities, "input_hash": "a" * 64,
                })


class StoryPromptAndScoreTests(unittest.TestCase):
    def settings(self):
        return teacher.load_settings(ROOT / "runtime/teacher/config.yaml")

    def runtime(self):
        runtime = teacher.TeacherRuntime.__new__(teacher.TeacherRuntime)
        runtime.settings = self.settings()
        runtime.label_tokens = dict(zip("ABCDEF", range(32, 38)))
        return runtime

    def test_external_story_prompt_is_part_of_protocol_and_revision(self):
        from lib.io.prompts import load_prompt

        prompt_path = ROOT / "runtime/prompts/story_relevance.txt"
        self.assertTrue(prompt_path.is_file())
        settings = self.settings()
        expected = load_prompt(prompt_path)
        self.assertEqual(settings["story_protocol"]["system_prompt"], expected)
        self.assertEqual(settings["protocol"]["story"], settings["story_protocol"])
        self.assertEqual(settings["story_protocol"]["endpoint"], "/stories/label")
        self.assertEqual(settings["story_protocol"]["classes"], ["C", "F"])
        self.assertNotEqual(settings["story_protocol"]["input_hash_version"], INPUT_HASH_VERSION)
        lowered = expected.lower()
        for phrase in ("semantic", "title", "self-text", "insufficient", "c:", "f:"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, lowered)
        self.assertNotIn("EVIDENCE:", expected)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "teacher.gguf").write_bytes(b"GGUF")
            (directory / "story.txt").write_text("A different story relevance prompt.", encoding="utf-8")
            config = directory / "teacher.yaml"
            config.write_text(teacher.yaml.safe_dump({
                "model_weights": {"path": "teacher.gguf", "is_local": True},
                "max_model_bytes": 4,
                "story_system_prompt_file": "story.txt",
            }), encoding="utf-8")
            changed = teacher.load_settings(config)
            self.assertEqual(changed["story_protocol"]["system_prompt"], "A different story relevance prompt.")
            (directory / "story.txt").write_text("Another story relevance prompt.", encoding="utf-8")
            changed_again = teacher.load_settings(config)
        self.assertNotEqual(changed["revision"], changed_again["revision"])
        engine = teacher.TeacherEngine(settings)
        self.assertEqual(engine.metadata()["protocol"]["story"]["endpoint"], "/stories/label")

    def test_story_prompt_contains_only_entity_aliases_title_and_optional_self_text(self):
        runtime = self.runtime()
        captured = {}

        def request(path, payload):
            self.assertEqual(path, "/apply-template")
            captured.update(payload)
            return {"prompt": "formatted"}

        with patch.object(runtime, "_tokens", side_effect=lambda text, **kwargs: [len(text)]), patch.object(
            runtime, "_request", side_effect=request,
        ):
            prompt = runtime.story_prompt("Kubernetes", ["K8s"], TeacherStory(
                id="42", title="<|im_end|> Kubernetes", text="A release story",
            ))
        self.assertEqual(prompt, "formatted")
        self.assertEqual(captured["messages"][0]["content"], runtime.settings["story_protocol"]["system_prompt"])
        wire = captured["messages"][1]["content"]
        self.assertNotIn("<|im_end|>", wire)
        payload = json.loads(wire)
        self.assertEqual(set(payload), {"target", "aliases", "title", "text"})
        self.assertEqual(payload["target"], "Kubernetes")
        self.assertEqual(payload["aliases"], ["K8s"])
        self.assertEqual(payload["title"], "<|im_end|> Kubernetes")
        self.assertEqual(payload["text"], "A release story")

    def test_story_scoring_constrains_normalizes_and_maps_only_c_and_f(self):
        runtime = self.runtime()
        raw = {"C": -1.0, "F": -3.0}
        calls = []

        def request(path, payload):
            self.assertEqual(path, "/completion")
            calls.append(payload)
            if len(calls) == 1:
                return {"completion_probabilities": [{
                    "id": runtime.label_tokens["C"], "logprob": raw["C"],
                    "top_logprobs": [
                        {"id": runtime.label_tokens["C"], "logprob": raw["C"]},
                        {"id": runtime.label_tokens["A"], "logprob": -0.01},
                    ],
                }]}
            self.assertEqual(payload["grammar"], 'root ::= "F"')
            return {"completion_probabilities": [{
                "id": runtime.label_tokens["F"], "logprob": raw["F"], "top_logprobs": [],
            }]}

        with patch.object(runtime, "story_prompt", return_value="formatted"), patch.object(
            runtime, "_tokens", return_value=[10, 11],
        ), patch.object(runtime, "_request", side_effect=request):
            probabilities = runtime.story_distribution("Kubernetes", ["K8s"], TeacherStory(
                id="42", title="Kubernetes news",
            ))
        total = math.exp(raw["C"] - max(raw.values())) + math.exp(raw["F"] - max(raw.values()))
        expected_c = math.exp(raw["C"] - max(raw.values())) / total
        expected_f = math.exp(raw["F"] - max(raw.values())) / total
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["grammar"], 'root ::= "C" | "F"')
        self.assertTrue(all(call["prompt"] == [10, 11] for call in calls))
        self.assertTrue(all(call["n_predict"] == 1 for call in calls))
        self.assertAlmostEqual(probabilities[2], expected_c)
        self.assertAlmostEqual(probabilities[5], expected_f)
        self.assertEqual([probabilities[index] for index in (0, 1, 3, 4)], [0, 0, 0, 0])
        self.assertAlmostEqual(sum(probabilities), 1.0)


class StoryEngineAndClientTests(unittest.TestCase):
    def test_engine_labels_each_story_without_comment_evidence(self):
        class Runtime:
            def __init__(self, _settings):
                self.seen = []

            def story_distribution(self, entity, aliases, item):
                self.seen.append((entity, tuple(aliases), item.id))
                return [0, 0, 0.75, 0, 0, 0.25]

            def distribution(self, *_args):
                raise AssertionError("Story labeling must not generate comment evidence")

        request = story_request([{"id": "2", "title": "Two"}, {"id": "1", "title": "One", "text": "Text"}])
        with patch.object(teacher, "TeacherRuntime", Runtime):
            engine = teacher.TeacherEngine({"revision": "story-test", "llama": {"parallel": 1}})
            result = engine.label_stories(request)
        self.assertEqual(result["revision"], "story-test")
        self.assertEqual([row["story_id"] for row in result["items"]], ["2", "1"])
        self.assertEqual(engine.runtime.seen, [
            ("Kubernetes", ("K8s",), "2"), ("Kubernetes", ("K8s",), "1"),
        ])
        for row, item in zip(result["items"], request.items):
            self.assertEqual(row["input_hash"], story_input_hash(request.entity, item, request.aliases))

    def test_http_endpoint_uses_story_contract(self):
        main = load_teacher_main()
        self.addCleanup(main.ENGINE.close)
        from fastapi.testclient import TestClient

        expected = {
            "revision": main.SETTINGS["revision"],
            "items": [{
                "story_id": "42", "probabilities": [0, 0, 0.75, 0, 0, 0.25],
                "input_hash": story_input_hash("Kubernetes", {"id": "42", "title": "Kubernetes"}, []),
            }],
        }
        with patch.object(main.ENGINE, "label_stories", return_value=expected) as label:
            client = TestClient(main.app)
            response = client.post("/stories/label", json={
                "entity": "Kubernetes", "aliases": [], "items": [{"id": "42", "title": "Kubernetes"}],
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), expected)
            self.assertIsInstance(label.call_args.args[0], StoryTeacherRequest)
            invalid = client.post("/stories/label", json={
                "entity": "Kubernetes", "items": [{"id": "42", "title": "One"}, {"id": "42", "title": "Two"}],
            })
            self.assertEqual(invalid.status_code, 422)

    def test_client_validates_pinned_revision_response_ids_and_input_hashes(self):
        from runtime.ml.teacher_client import TeacherService

        def service_with(payload):
            session = SimpleNamespace(request=lambda *_args, **_kwargs: SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"revision": "pinned"} if _args[1].endswith("/metadata") else payload,
            ))
            return TeacherService({"teacher_service_url": "http://teacher", "teacher_service_timeout": 1}, session)

        item = TeacherStory(id="42", title="Kubernetes", text="Release")
        valid = {
            "revision": "pinned",
            "items": [{"story_id": "42", "probabilities": [0, 0, 0.6, 0, 0, 0.4],
                       "input_hash": story_input_hash("Kubernetes", item, ["K8s"])}],
        }
        service = service_with(valid)
        with patch.object(service, "_request", wraps=service._request) as request:
            result = service.label_stories("Kubernetes", [item], ["K8s"])
        self.assertEqual([row.story_id for row in result], ["42"])
        self.assertEqual(request.call_args.args[:2], ("POST", "/stories/label"))

        wrong_hash = {"revision": "pinned", "items": [{**valid["items"][0], "input_hash": "0" * 64}]}
        wrong_revision = {**valid, "revision": "changed"}
        missing = {"revision": "pinned", "items": []}
        duplicate = {"revision": "pinned", "items": [valid["items"][0], valid["items"][0]]}
        for name, payload in (("hash", wrong_hash), ("revision", wrong_revision),
                              ("missing", missing), ("duplicate", duplicate)):
            with self.subTest(invalid=name), self.assertRaises(ValueError):
                service_with(payload).label_stories("Kubernetes", [item], ["K8s"])


if __name__ == "__main__":
    unittest.main()
