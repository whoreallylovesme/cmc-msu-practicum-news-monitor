"""Подготовка независимых данных и оценка учителя; все параметры в YAML."""

import logging
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import sys
import threading


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data import prepare
from evaluation import evaluate_datasets
from lib.cli.helpers import configure_logging, load_cli_config, write_json
from lib.io.paths import resolve_path


LOGGER = logging.getLogger(__name__)
DATASETS = {"newsmtsc_rw", "newsmtsc_mt", "weather_sentiment", "airline_sentiment", "weather_adaptation"}
local_path = partial(resolve_path, base=ROOT)


@contextmanager
def teacher(config):
    sys.path.insert(0, str(ROOT / "runtime/teacher"))
    from model import TeacherRuntime, load_settings
    from lib.api.teacher import TeacherComment

    settings = load_settings(local_path(config["teacher_config"]))
    runtime = None
    initialization = threading.Lock()

    def predict(entity, item, aliases=()):
        nonlocal runtime
        if runtime is None:
            with initialization:
                if runtime is None:
                    runtime = TeacherRuntime(settings)
        return runtime.distribution(entity, aliases, TeacherComment(**item))

    try:
        yield settings, predict
    finally:
        if runtime is not None:
            runtime.close()


def evaluation_settings(config):
    selected, split = config["datasets"], config.get("split", "dev")
    assert isinstance(selected, list) and selected and set(selected) <= DATASETS
    assert len(selected) == len(set(selected)), "Не повторяйте один dataset в списке"
    assert split in {"dev", "test"}, "Для независимой оценки используйте dev или test"
    mark_target = config.get("mark_target", True)
    assert type(mark_target) is bool
    return selected, split, mark_target


def evaluate(config, directory, output):
    evaluation_settings(config)
    with teacher(config) as (settings, predict):
        results = evaluate_datasets(
            config, directory, output, revision=settings["revision"], protocol=settings["protocol"],
            predict=predict,
            initialization_note="Only uncached callbacks; the first fresh callback includes lazy teacher initialization and model loading. This is not an isolated backbone benchmark.",
        )
    for result in results:
        LOGGER.info("%s/%s: polarity F1=%s; relevance F1=%s; результат %s",
                    result["dataset"], result["split"], result["metrics"]["polarity_macro_f1"],
                    result["metrics"]["relevance_positive_f1"], result["result"])
    return results


def main():
    configure_logging()
    _, config = load_cli_config(Path(__file__).with_name("config.yaml"))
    operation = config.get("operation", "prepare")
    assert operation in {"prepare", "evaluate_teacher", "evaluate_student", "label_demo"}, "operation: prepare, evaluate_teacher, evaluate_student или label_demo"
    directory = local_path(config["data_dir"])
    if operation == "prepare":
        selector = local_path(config.get("weather_benchmark", "demo/data/weather_benchmark.yaml")) if "weather_adaptation" in config.get("datasets", []) else None
        manifest = prepare(directory, weather_benchmark=selector)
        write_json({"manifest": str(directory / "manifest.json"), "datasets": [row["name"] for row in manifest["datasets"]]})
    elif operation == "evaluate_teacher":
        write_json({"results": evaluate(config, directory, local_path(config["output_dir"]))})
    elif operation == "evaluate_student":
        from student_evaluation import evaluate_student
        evaluation_settings(config)
        write_json({"results": evaluate_student(config, directory, local_path(config["output_dir"]))})
    else:
        from label_demo import label_snapshot
        with teacher(config) as (settings, predict):
            write_json(label_snapshot(config, settings, predict, local_path(config["output_dir"])))


if __name__ == "__main__":
    main()
