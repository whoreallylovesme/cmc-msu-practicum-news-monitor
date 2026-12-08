"""Offline service metadata and CI resource-limit contracts; no model weights."""

from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import asyncio
import importlib.util
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
TEMP = tempfile.TemporaryDirectory()
SPEC = importlib.util.spec_from_file_location("ml_metadata_under_test", ROOT / "runtime/ml/main.py")
ml = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"MONITOR_DATA_DIR": TEMP.name}):
    SPEC.loader.exec_module(ml)


class UntouchableState:
    def __deepcopy__(self, memo):
        raise AssertionError("Metadata must not copy model state")

    def __iter__(self):
        raise AssertionError("Metadata must not traverse model state")


class ObservedAdmission:
    """Signal attempted admissions, including waiters, without timing-based sleeps."""

    def __init__(self):
        self.lock = threading.RLock()
        self.attempts = Queue()
        self.owner = None
        self.depth = 0

    def acquire(self, blocking=True):
        self.attempts.put((threading.get_ident(), blocking))
        acquired = self.lock.acquire(blocking=blocking)
        if acquired:
            self.owner = threading.get_ident()
            self.depth += 1
        return acquired

    def release(self):
        self.depth -= 1
        if not self.depth:
            self.owner = None
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


def encoder(name, revision, mode, filename="model.safetensors"):
    return {
        "files": {filename: {
            "path": f"https://huggingface.co/example/{name}/resolve/{revision}/{filename}",
            "is_local": False, "sha256": revision * 64, "size_bytes": 500_000_000,
        }},
        "training_mode": mode, "input_order": "document_target",
    }


def cascade_artifact():
    import cascade

    roles = {}
    for name, revision, mode, method in (
        ("relevance", "a", "lora", "Binary Teacher relevance BCE"),
        ("sentiment", "b", "full", "Teacher-relevant conditional three-polarity KL"),
    ):
        roles[name] = {
            "role": name, "kind": "encoder", "format_version": cascade.FORMAT_VERSION,
            "input_format": cascade.INPUT_FORMAT, "labels": list(cascade.LABELS[name]),
            "encoder": encoder(name, revision, mode),
            "optimization": {"training_method": method, "optimizer_steps": 2},
            "state": UntouchableState(),
        }
    return {
        "kind": "encoder", "architecture": "cascade", "format_version": cascade.FORMAT_VERSION,
        "input_format": cascade.INPUT_FORMAT, "probability_model": "coarse-factorized",
        "decision_rule": "marginal-relevance-p-f-below-half-v1",
        "score_statistic": "median", "roles": roles,
    }


class MlMetadataTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in ("requests.get", "neural.prepare", "neural._load"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("Metadata must stay offline")))

    def test_cascade_metadata_has_exact_independent_role_provenance_without_state(self):
        artifact = cascade_artifact()
        metadata = ml.artifact_metadata(artifact)
        self.assertEqual(metadata["architecture"], "cascade")
        self.assertEqual(metadata["format_version"], 4)
        self.assertEqual(metadata["input_format"], artifact["input_format"])
        self.assertEqual(metadata["score_statistic"], "median")
        self.assertEqual(set(metadata["roles"]), {"relevance", "sentiment"})
        for name, role in metadata["roles"].items():
            original = artifact["roles"][name]
            self.assertEqual(role["role"], name)
            self.assertEqual(role["labels"], original["labels"])
            self.assertEqual(role["format_version"], original["format_version"])
            self.assertEqual(role["input_format"], original["input_format"])
            self.assertEqual(role["training_method"], original["optimization"]["training_method"])
            self.assertEqual(role["encoder"]["model_id"], f"example/{name}")
            self.assertEqual(role["encoder"]["model_revision"], "a" if name == "relevance" else "b")
            self.assertEqual(role["encoder"]["training_mode"], "lora" if name == "relevance" else "full")
            self.assertEqual(role["encoder"]["weights_format"], "safetensors")
            self.assertEqual(role["encoder"]["model_weights"], original["encoder"]["files"]["model.safetensors"])
        self.assertLess(len(json.dumps(metadata)), 4000)

    def test_joint_without_architecture_preserves_binary_checkpoint_and_training_method(self):
        import neural

        artifact = {
            "kind": "encoder", "format_version": neural.FORMAT_VERSION,
            "input_format": neural.INPUT_FORMAT, "probability_model": neural.PROBABILITY_MODEL,
            "encoder": encoder("joint", "c", "full", "pytorch_model.bin"),
            "state": UntouchableState(),
        }
        method = "Story relevance soft binary Teacher F; comment joint Teacher A-F coarse KL distillation"
        metadata = ml.artifact_metadata(artifact, {"training_method": method})
        self.assertEqual(metadata["architecture"], "joint")
        self.assertEqual(metadata["training_method"], method)
        self.assertEqual(metadata["encoder"]["model_id"], "example/joint")
        self.assertEqual(metadata["encoder"]["model_revision"], "c")
        self.assertEqual(metadata["encoder"]["weights_format"], "pytorch_bin")
        self.assertNotIn("roles", metadata)
        json.dumps(metadata)

    def test_local_or_other_remote_sources_do_not_invent_hugging_face_identity(self):
        for path, local in (
            ("/missing/local-model-directory", True),
            ("/missing/local.bin", True),
            ("https://example.org/owner/model/resolve/main/model.safetensors", False),
        ):
            with self.subTest(path=path):
                metadata = ml.encoder_metadata({"model_weights": {"path": path, "is_local": local}})
                self.assertIsNone(metadata["model_id"])
                self.assertIsNone(metadata["model_revision"])
                self.assertEqual(metadata["model_weights"]["path"], path)

    def test_create_model_marks_untrained_configuration_and_keeps_default_joint(self):
        for architecture in ("joint", "cascade"):
            with self.subTest(architecture=architecture):
                config = {"score_statistic": "mean"}
                if architecture == "joint":
                    config["student_encoder"] = {
                        "model_weights": encoder("joint", "c", "full")["files"]["model.safetensors"],
                        "training_mode": "full",
                    }
                else:
                    config["architecture"] = "cascade"
                    for name, role in cascade_artifact()["roles"].items():
                        config["student_" + name] = {
                            "model_weights": role["encoder"]["files"]["model.safetensors"],
                        }
                state = {"models": {}, "jobs": {}}
                with patch.object(ml, "CONFIG", config), patch.object(ml, "STATE", state), patch.object(
                    ml, "persist",
                ), patch.object(ml.REGISTRY, "load", side_effect=AssertionError("No artifact should be loaded")):
                    model = ml.create_model(ml.CreateModel(entity="Kubernetes"))
                    result = ml.summary(model["id"])
                self.assertIsNone(result["version"])
                self.assertEqual(result["architecture"], architecture)
                self.assertEqual(result["metadata"]["source"], "configuration")
                self.assertEqual(result["metadata"]["architecture"], architecture)
                if architecture == "cascade":
                    roles = result["metadata"]["roles"]
                    self.assertEqual(roles["relevance"]["encoder"]["training_mode"], "lora")
                    self.assertEqual(roles["sentiment"]["encoder"]["training_mode"], "full")
                    self.assertEqual(roles["relevance"]["encoder"]["input_order"], "document_target")
                else:
                    self.assertEqual(result["metadata"]["encoder"]["training_mode"], "full")
                json.dumps(result)

    def test_old_joint_summaries_do_not_claim_current_config_or_load_artifacts(self):
        legacy = {
            "id": "old", "kind": "encoder", "version": 1,
            "versions": [{"version": 1, "metrics": {}}],
        }
        with patch.object(ml, "STATE", {"models": {"old": legacy}, "jobs": {}}), patch.object(
            ml.REGISTRY, "load", side_effect=AssertionError("Summary must not load old checkpoints"),
        ):
            self.assertEqual(ml.summary("old"), legacy)

    def test_training_persists_artifact_metadata_in_latest_model_and_each_version(self):
        admission = ObservedAdmission()

        def admitted(value):
            def checked(*args, **kwargs):
                self.assertEqual(admission.owner, threading.get_ident())
                return value
            return checked

        artifact = cascade_artifact()
        artifact["training"] = {"roles": {
            name: role["optimization"] for name, role in artifact["roles"].items()
        }}
        train = [{"id": "c1", "story_id": "s1"}]
        holdout = [{"id": "c2", "story_id": "s2"}]
        plan = {
            "train": train, "holdout": holdout, "counts": {},
            "history": {"roles": {"s1": "train", "s2": "holdout"}},
        }
        story_history = {"excluded": [], "roles": {"s1": "train", "s2": "holdout"}}
        old_metadata = {"source": "artifact", "architecture": "joint"}
        old_version = {"version": 1, "metadata": old_metadata}
        model = {
            "id": "m", "entity": "Kubernetes", "kind": "encoder", "version": 1,
            "status": "training", "metadata": old_metadata, "versions": [old_version],
        }
        job = {"model_id": "m", "teacher": "dataset", "limit": 4, "status": "queued"}
        state = {"models": {"m": model}, "jobs": {"j": job}}
        patches = {
            "STATE": state,
            "CONFIG": {**ml.CONFIG, "architecture": "joint"},
        }
        with ExitStack() as stack:
            stack.enter_context(patch.object(ml, "HEAVY_LOCK", admission))
            for name, value in patches.items():
                stack.enter_context(patch.object(ml, name, value))
            stack.enter_context(patch.object(ml, "persist"))
            save = stack.enter_context(patch.object(ml.REGISTRY, "save", side_effect=admitted(None)))
            stack.enter_context(patch.object(ml, "teacher_snapshot", return_value={}))
            stack.enter_context(patch.object(ml, "story_snapshot", return_value={}))
            stack.enter_context(patch.object(ml, "eligible_comments", return_value=train + holdout))
            stack.enter_context(patch.object(ml.selection, "from_scratch", return_value=plan))
            stack.enter_context(patch.object(ml, "labels_for", return_value=([[], []], "teacher", {})))
            stack.enter_context(patch.object(ml, "story_roles", return_value=(
                [{"id": "s1"}], [{"id": "s2"}], story_history,
            )))
            stack.enter_context(patch.object(ml, "labels_for_stories", return_value=([[], []], "stories", {})))
            stack.enter_context(patch.object(ml.student, "fit", side_effect=admitted((artifact, artifact["training"]))))
            stack.enter_context(patch.object(ml.student, "evaluate", side_effect=admitted({})))
            stack.enter_context(patch.object(ml.student, "evaluate_stories", side_effect=admitted({})))
            stack.enter_context(patch.object(ml, "serialize", side_effect=admitted((b"small-checkpoint", "checksum"))))
            ml.train_job("j")
            self.assertEqual(state["jobs"]["j"]["status"], "succeeded")
            with patch.object(ml.REGISTRY, "load", side_effect=AssertionError("Summary must use persisted metadata")):
                summary = ml.summary("m")
        expected = ml.artifact_metadata(artifact, artifact["training"])
        self.assertEqual(summary["architecture"], "cascade")
        self.assertEqual(summary["metadata"], expected)
        self.assertEqual(summary["versions"][-1]["metadata"], expected)
        self.assertEqual(summary["versions"][0], old_version)
        self.assertEqual(summary["versions"][0]["metadata"]["architecture"], "joint")
        self.assertEqual(save.call_args.args[0]["models"]["m"]["metadata"], expected)
        json.dumps(summary)


class MlAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.admission = ObservedAdmission()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(ml, "HEAVY_LOCK", self.admission))
        self.model = {
            "id": "m", "entity": "Kubernetes", "kind": "encoder", "version": 2,
            "status": "ready", "created_at": "2026-01-01", "metadata": {"architecture": "cascade"},
            "versions": [
                {"version": 1, "metrics": {"holdout": {"items": 3}}},
                {"version": 2, "metrics": {"holdout": {"items": 4}}},
            ],
        }
        self.state = {"models": {"m": self.model}, "jobs": {"j": {"status": "queued"}}}
        self.stack.enter_context(patch.object(ml, "STATE", self.state))
        self.comment = ml.Inference(items=[ml.Comment(id="c", story_id="s", text="Text")])
        self.story = ml.StoryInference.model_validate({"items": [{
            "id": "s", "title": "Title", "text": "Text",
            "published_at": "2026-01-01T00:00:00+00:00",
            "url": "https://example.org/s", "source": "hacker_news",
        }]})
        self.validation = ml.Validation(items=[
            ml.Comment(id="c", story_id="s", text="Text", human_label=2),
        ])

    def assert_admitted(self):
        self.assertEqual(self.admission.owner, threading.get_ident())

    def test_all_inference_routes_are_admitted_before_loading_and_through_compute(self):
        def load(*args):
            self.assert_admitted()
            return {}, 2

        def compute(*args):
            self.assert_admitted()
            return []

        with patch.object(ml, "load_artifact", side_effect=load) as loaded, patch.object(
            ml.student, "predictions", side_effect=compute,
        ), patch.object(ml.student, "predict_stories", side_effect=compute), patch.object(
            ml.student, "evaluate", side_effect=compute,
        ):
            for handler, payload in (
                (ml.predict, self.comment), (ml.predict_stories, self.story), (ml.validate, self.validation),
            ):
                with self.subTest(handler=handler.__name__):
                    self.assertEqual(handler("m", payload)["version"], 2)
                    self.assertIsNone(self.admission.owner)
        self.assertEqual(loaded.call_count, 3)

    def test_busy_requests_fail_fast_during_cold_load_and_compute_without_loading(self):
        load_started, allow_load = threading.Event(), threading.Event()
        compute_started, allow_compute = threading.Event(), threading.Event()

        def load(*args):
            self.assert_admitted()
            load_started.set()
            self.assertTrue(allow_load.wait(5), "Test did not release cold load")
            return {}

        def predict(*args):
            self.assert_admitted()
            compute_started.set()
            self.assertTrue(allow_compute.wait(5), "Test did not release compute")
            return []

        def compute(*args):
            self.assert_admitted()
            return []

        with patch.object(ml.REGISTRY, "load", side_effect=load) as loaded, patch.object(
            ml.student, "predictions", side_effect=predict,
        ), patch.object(ml.student, "predict_stories", side_effect=compute), patch.object(
            ml.student, "evaluate", side_effect=compute,
        ), ThreadPoolExecutor(max_workers=8) as executor:
            try:
                first = executor.submit(ml.predict, "m", self.comment)
                self.assertTrue(load_started.wait(2))
                self.admission.attempts.get(timeout=2)
                for stage in ("load", "compute"):
                    if stage == "compute":
                        allow_load.set()
                        self.assertTrue(compute_started.wait(2))
                    busy = [
                        executor.submit(ml.predict_stories, "m", self.story),
                        executor.submit(ml.validate, "m", self.validation),
                        executor.submit(ml.predict, "m", self.comment),
                    ]
                    for future in busy:
                        with self.assertRaises(ml.HTTPException) as caught:
                            future.result(timeout=2)
                        self.assertEqual(caught.exception.status_code, 503)
                        self.assertEqual(caught.exception.headers["Retry-After"], "1")
                        self.assertFalse(self.admission.attempts.get(timeout=2)[1])
                    self.assertEqual(loaded.call_count, 1)
                    for function, args in (
                        (ml.summary, ("m",)), (ml.health, ()), (ml.list_models, ()),
                        (ml.job_status, ("j",)), (ml.validate, ("m",)),
                    ):
                        self.assertIsInstance(executor.submit(function, *args).result(timeout=2), dict)
            finally:
                allow_load.set()
                allow_compute.set()
            self.assertEqual(first.result(timeout=2)["version"], 2)
            self.assertEqual(executor.submit(ml.predict, "m", self.comment).result(timeout=2)["version"], 2)
        self.assertEqual(loaded.call_count, 2)

    def test_asgi_forty_busy_predictions_do_not_starve_metadata_threadpool(self):
        held, release, expired = threading.Event(), threading.Event(), threading.Event()
        self.model["status"] = "training"
        self.state["jobs"]["j"]["status"] = "running"

        def hold_admission():
            with self.admission:
                held.set()
                # A broken blocking implementation must fail, not hang the suite.
                if not release.wait(5):
                    expired.set()

        holder = threading.Thread(target=hold_admission, daemon=True)
        holder.start()
        self.assertTrue(held.wait(2))
        self.admission.attempts.get(timeout=2)

        def wait_for_predict_admissions():
            return [self.admission.attempts.get(timeout=2)[1] for _ in range(40)]

        async def exercise():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=ml.app), base_url="http://testserver",
            ) as client:
                predictions = [asyncio.create_task(client.post(
                    "/models/m/predict", json=self.comment.model_dump(mode="json"),
                )) for _ in range(40)]
                blocking = await asyncio.wait_for(asyncio.to_thread(wait_for_predict_admissions), timeout=2)
                probes = [
                    client.get("/health"), client.get("/models/m/summary"), client.get("/jobs/j"),
                    client.get("/models"), client.post("/models/m/validate", json={"version": 1}),
                ]
                heavy = [
                    client.post("/models/m/predict/stories", json=self.story.model_dump(mode="json")),
                    client.post("/models/m/validate", json=self.validation.model_dump(mode="json")),
                ]
                responses = await asyncio.wait_for(asyncio.gather(*predictions, *heavy, *probes), timeout=2)
                for response in responses[:42]:
                    self.assertEqual(response.status_code, 503, response.text)
                    self.assertEqual(response.headers["Retry-After"], "1")
                for response in responses[42:]:
                    self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(responses[43].json()["status"], "training")
                self.assertEqual(responses[44].json()["status"], "running")
                self.assertEqual(responses[-1].json()["metrics"], {"items": 3})
                self.assertEqual(blocking, [False] * 40)
                self.assertFalse(expired.is_set())

        try:
            with patch.object(ml, "load_artifact", side_effect=AssertionError("Busy HTTP must not load")) as load:
                asyncio.run(exercise())
                load.assert_not_called()
        finally:
            release.set()
            holder.join(timeout=2)
        self.assertFalse(holder.is_alive())

    def test_background_training_waits_for_admission_without_invalidating_queued_job(self):
        job = {"model_id": "m", "teacher": "dataset", "mode": "incremental",
               "limit": 4, "status": "queued"}
        self.state["jobs"]["j"] = job
        prior = {"training_history": {}, "story_training": {"source_sha256": "same"}}
        with patch.object(ml.REGISTRY, "load", return_value=prior) as load, patch.object(
            ml, "persist",
        ), patch.object(ml, "teacher_snapshot", return_value={}), patch.object(
            ml, "story_snapshot", return_value={"sha256": "same"},
        ), patch.object(ml, "eligible_comments", return_value=[]), patch.object(
            ml.selection, "incremental", return_value={"train": [], "counts": {}},
        ), ThreadPoolExecutor(max_workers=1) as executor:
            with self.admission:
                self.admission.attempts.get(timeout=2)
                future = executor.submit(ml.train_job, "j")
                self.assertTrue(self.admission.attempts.get(timeout=2)[1])
                self.assertEqual(job["status"], "queued")
                load.assert_not_called()
                self.assertEqual(ml.job_status("j")["status"], "queued")
            future.result(timeout=2)
        self.assertEqual(job["status"], "skipped")
        load.assert_called_once_with("m", 2)

    def test_incremental_prior_is_loaded_only_after_training_admission(self):
        self.model.update(status="training")
        job = {"model_id": "m", "teacher": "dataset", "mode": "incremental", "limit": 4}
        self.state["jobs"]["j"] = job

        def prior(*args):
            self.assert_admitted()
            return {"training_history": {}, "story_training": {"source_sha256": "old"}}

        with patch.object(ml.REGISTRY, "load", side_effect=prior), patch.object(
            ml, "persist",
        ), patch.object(ml, "teacher_snapshot", return_value={}), patch.object(
            ml, "story_snapshot", return_value={"sha256": "new"},
        ), patch.object(ml.LOGGER, "exception"):
            ml.train_job("j")
        self.assertEqual(job["status"], "failed")
        self.assertIn("Story dataset changed", job["error"])
        self.assertIsNone(self.admission.owner)

    def test_stored_holdout_validates_model_and_version_without_artifacts_or_admission(self):
        with patch.object(ml.REGISTRY, "load", side_effect=AssertionError("Stored validation is lightweight")):
            self.assertEqual(ml.validate("m")["metrics"], {"items": 4})
            self.assertEqual(ml.validate("m", ml.Validation(version=1))["metrics"], {"items": 3})
            for model_id, payload, status in (
                ("missing", None, 404), ("m", ml.Validation(version=99), 404),
            ):
                with self.assertRaises(ml.HTTPException) as caught:
                    ml.validate(model_id, payload)
                self.assertEqual(caught.exception.status_code, status)
            self.model["version"] = None
            with self.assertRaises(ml.HTTPException) as caught:
                ml.validate("m")
            self.assertEqual(caught.exception.status_code, 409)
        self.assertTrue(self.admission.attempts.empty())

    def test_prediction_exception_releases_admission_for_another_thread(self):
        with patch.object(ml, "load_artifact", side_effect=ml.HTTPException(503, "Unavailable")):
            with self.assertRaises(ml.HTTPException):
                ml.predict("m", self.comment)
        with patch.object(ml, "load_artifact", return_value=({}, 2)), patch.object(
            ml.student, "predictions", return_value=[],
        ), ThreadPoolExecutor(max_workers=1) as executor:
            self.assertEqual(executor.submit(ml.predict, "m", self.comment).result(timeout=2)["version"], 2)


class MlCiConfigTests(unittest.TestCase):
    def test_exact_ci_script_caps_joint_and_both_cascade_roles_without_changing_sources(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        step = next(step for step in workflow["jobs"]["demo"]["steps"]
                    if "model_config = temporary" in step.get("run", ""))
        script = step["run"].split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        settings = {
            "model_weights": {"path": "/nonexistent/model.safetensors", "is_local": True},
            "device": "mps", "dtype": "bfloat16", "threads": 16, "batch_size": 64,
            "max_length": 512, "epochs": 20, "incremental_epochs": 5,
            "gradient_accumulation": 8, "max_steps": None, "amp_dtype": "bfloat16",
        }
        cases = (
            {"architecture": "cascade", "student_relevance": {**settings, "training_mode": "lora"},
             "student_sentiment": {**settings, "training_mode": "full"}},
            {"architecture": "cascade", "student_encoder": dict(settings),
             "student_relevance": dict(settings), "student_sentiment": dict(settings)},
        )
        for config in cases:
            with self.subTest(keys=list(config)), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "runtime/ml").mkdir(parents=True)
                (root / "demo").mkdir()
                source = root / "runtime/ml/cascade.yaml"
                original = yaml.safe_dump(config)
                source.write_text(original, encoding="utf-8")
                legacy = root / "runtime/ml/config.yaml"
                legacy_config = "student_encoder:\n  device: auto\n  epochs: 6\n"
                legacy.write_text(legacy_config, encoding="utf-8")
                project = root / "config.yaml"
                project_config = "snapshot_path: demo/data/kubernetes.json\npipeline:\n  training_limit: 1200\n"
                project.write_text(project_config, encoding="utf-8")
                demo = root / "demo/cascade.yaml"
                demo_config = "with_teacher: false\nnative:\n  base_port: 8200\ncheck:\n  timeout: 30\n"
                demo.write_text(demo_config, encoding="utf-8")
                environment = {**os.environ, "RUNNER_TEMP": temporary, "GITHUB_ENV": str(root / "env")}
                subprocess.run([sys.executable, "-c", script], cwd=root, env=environment,
                               check=True, capture_output=True, text=True)
                limited = yaml.safe_load((root / "ml-ci.yaml").read_text(encoding="utf-8"))
                self.assertEqual(source.read_text(encoding="utf-8"), original)
                self.assertEqual(legacy.read_text(encoding="utf-8"), legacy_config)
                self.assertEqual(project.read_text(encoding="utf-8"), project_config)
                self.assertEqual(demo.read_text(encoding="utf-8"), demo_config)
                self.assertEqual(limited["architecture"], "cascade")
                for key in ("student_encoder", "student_relevance", "student_sentiment"):
                    if key not in config:
                        self.assertNotIn(key, limited)
                        continue
                    for name, value in {
                        "device": "cpu", "dtype": "float32", "threads": 2, "batch_size": 8,
                        "max_length": 32, "epochs": 1, "incremental_epochs": 1,
                        "gradient_accumulation": 1, "max_steps": 2, "amp_dtype": None,
                    }.items():
                        self.assertEqual(limited[key][name], value, (key, name))
                    self.assertEqual(limited[key]["model_weights"], config[key]["model_weights"])
                    self.assertEqual(limited[key].get("training_mode"), config[key].get("training_mode"))
                override = yaml.safe_load((root / "compose-ci.yaml").read_text(encoding="utf-8"))
                self.assertEqual(override["services"]["ml"]["environment"]["ML_CONFIG"],
                                 "/app/runtime/ml/ci-config.yaml")
                self.assertEqual(
                    (root / "env").read_text(encoding="utf-8"),
                    f"COMPOSE_FILE=docker-compose.yml:docker-compose.cascade.yml:{root / 'compose-ci.yaml'}\n",
                )
                limited_demo = yaml.safe_load((root / "demo-ci.yaml").read_text(encoding="utf-8"))
                self.assertFalse(limited_demo["with_teacher"])
                self.assertEqual(limited_demo["native"]["base_port"], 8200)
                self.assertEqual(limited_demo["check"]["timeout"], 4800)
                for target, promoted in (
                    (project, "snapshot_path: demo/data/kubernetes-v2.json\npipeline:\n  training_limit: 1803\n"),
                    (legacy, "architecture: cascade\nstudent_encoder: {}\n"),
                    (legacy, "student_relevance: {}\nstudent_sentiment: {}\n"),
                ):
                    before = target.read_text(encoding="utf-8")
                    target.write_text(promoted, encoding="utf-8")
                    rejected = subprocess.run([sys.executable, "-c", script], cwd=root, env=environment,
                                              capture_output=True, text=True)
                    self.assertNotEqual(rejected.returncode, 0, "CI accepted promoted experimental defaults")
                    self.assertIn("AssertionError", rejected.stderr)
                    self.assertEqual(target.read_text(encoding="utf-8"), promoted)
                    target.write_text(before, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
