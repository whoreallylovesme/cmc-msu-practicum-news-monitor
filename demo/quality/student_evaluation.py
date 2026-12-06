"""Оценить сохранённую версию ученика без обучения и передачи gold в модель."""

import copy
from functools import partial
from importlib import metadata
from pathlib import Path
import sqlite3
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime" / "ml"))

from evaluation import evaluate_datasets
from lib.io.hashing import file_sha256
from lib.io.paths import resolve_path
from registry import Registry
import student


local_path = partial(resolve_path, base=ROOT)


def load_student(config):
    settings = config["student"]
    source = local_path(settings["registry_path"])
    assert source.is_file(), f"Нет готового registry {source}; сначала обучите модель через ML API"
    registry = Registry(source)
    models = registry.state()["models"]
    model_id = settings.get("model_id")
    if model_id is None:
        entity = settings.get("entity", "ChatGPT")
        candidates = [model for model in models.values() if model.get("version")
                      and model.get("entity", "").casefold() == entity.casefold()]
        assert candidates, f"Нет обученной модели для {entity}"

        def trained_at(model):
            return next((row["trained_at"] for row in model["versions"] if row["version"] == model["version"]), "")

        model_id = max(candidates, key=lambda model: (trained_at(model), model["id"]))["id"]
    model = models[model_id]
    assert model.get("version"), "Выбранная модель ещё не обучена"
    version = settings.get("version")
    version = model["version"] if version is None else version
    assert type(version) is int and version > 0
    artifact = copy.deepcopy(registry.load(model_id, version))
    with sqlite3.connect(source) as connection:
        checksum = connection.execute("SELECT sha256 FROM model_artifacts WHERE model_id=? AND version=?",
                                      (model_id, version)).fetchone()[0]
    runtime = artifact.get("encoder")
    if not isinstance(runtime, dict):
        runtime = artifact
    device = settings.get("device")
    if device is not None:
        assert device in {"auto", "cpu", "mps", "cuda"}
        runtime["device"] = device
    if settings.get("cache_dir"):
        runtime["cache_dir"] = str(local_path(settings["cache_dir"]))
    source_names = [
        "runtime/ml/student.py", "runtime/ml/neural.py", "lib/ml/supervision.py",
        "lib/ml/assets.py", "lib/ml/inference.py", "lib/ml/sentiment.py",
        "demo/quality/student_evaluation.py", "demo/quality/evaluation.py", "demo/quality/metrics.py",
    ]
    if runtime is artifact:
        source_names.extend((
            "runtime/ml/backends/causal_lm_ensemble.py", "lib/api/teacher.py",
            "lib/io/hashing.py", "lib/io/prompts.py",
            "runtime/prompts/evidence_system.txt", "runtime/prompts/label_only_system.txt",
        ))
    protocol = {
        "kind": "trained-student", "model_id": model_id, "version": version,
        "artifact_sha256": checksum, "entity": artifact["entity"],
        "input_format": artifact.get("input_format"), "decision_rule": artifact.get("decision_rule"),
        "score_statistic": artifact["score_statistic"], "device": runtime.get("device", "auto"),
        "source_sha256": {name: file_sha256(ROOT / name) for name in source_names},
        "libraries": {name: metadata.version(name) for name in ("torch", "transformers", "peft")},
    }

    def predict(entity, item, aliases=()):
        # Benchmark annotations remain outside this allowlisted input projection.
        projected = {name: item.get(name) for name in ("id", "story_id", "text", "story_title", "parent_text", "parent_id")}
        projected["entity"] = entity
        return student.predict(artifact, [projected])[0]

    return protocol, predict


def evaluate_student(config, directory, output):
    protocol, predict = load_student(config)
    return evaluate_datasets(
        config, directory, output, revision="student-" + protocol["artifact_sha256"],
        protocol=protocol, predict=predict,
        initialization_note="Only uncached callbacks; the first fresh callback includes lazy model construction and loading. This is not an isolated backbone benchmark.",
        result_metadata={"model_id": protocol["model_id"], "version": protocol["version"]},
    )
