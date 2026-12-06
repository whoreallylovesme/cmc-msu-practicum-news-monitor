"""Shared per-dataset evaluation flow for teacher and student models."""

from data import read_split
from metrics import label_with, save_result


def evaluate_datasets(config, directory, output, *, revision, protocol, predict,
                      initialization_note, result_metadata=None):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset in config["datasets"]:
        rows = read_split(directory, dataset, config.get("split", "dev"))
        predictions = label_with(
            predict, rows, output / "predictions.sqlite3", revision,
            mark_target=config.get("mark_target", True), protocol=protocol,
        )
        path = output / f"{dataset}_{rows[0]['split']}_{revision}_{predictions[0]['protocol_sha256'][:12]}.json"
        report = save_result(
            path, rows, predictions, int(config.get("bootstrap_samples", 1000)),
            protocol=protocol, initialization_note=initialization_note,
        )
        results.append({
            "dataset": dataset, "split": rows[0]["split"], "result": str(path),
            **(result_metadata or {}), "metrics": report["metrics"],
        })
    return results
