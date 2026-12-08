"""Published reference completeness and unchanged holdout identity; no model inference."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
from student import split_threads


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [row for story in read(path) for row in story["comments"]]


class ReferenceSnapshotTests(unittest.TestCase):
    def test_complete_new_reference_is_frozen_in_the_opt_in_experiment(self):
        config = yaml.safe_load((ROOT / "config-cascade.yaml").read_text())
        self.assertEqual(config["snapshot_path"], "demo/data/kubernetes-v2.json")
        path = ROOT / config["snapshot_path"]
        metadata = read(ROOT / "demo/data/kubernetes-v2.metadata.json")
        freeze = read(ROOT / "docs/benchmarks/student-selection-freeze.json")
        self.assertTrue(metadata["reference_complete"])
        self.assertTrue(metadata["story_reference_unchanged"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), metadata["sha256"])
        self.assertEqual(metadata["teacher_revision"], freeze["teacher_revision"])
        self.assertEqual(freeze["status"], "frozen")
        self.assertTrue(freeze["final_reference_labels_not_constructed_at_freeze"])
        current = rows(path)
        self.assertEqual(len(current), metadata["comment_count"])
        self.assertGreaterEqual(config["pipeline"]["training_limit"], len(current))
        self.assertEqual({row["label_source"] for row in current}, {metadata["teacher_revision"]})
        story = ROOT / config["story_snapshot_path"]
        self.assertEqual(hashlib.sha256(story.read_bytes()).hexdigest(), metadata["original_story_sha256"])

    def test_experimental_encoder_config_keeps_exact_frozen_bytes(self):
        config = ROOT / "runtime/ml/cascade.yaml"
        self.assertEqual(hashlib.sha256(config.read_bytes()).hexdigest(),
                         "9ff35d56ab98c92472feb29263e75525ec370d9b7caa8a5dc280f3c880fd216d")
        settings = yaml.safe_load(config.read_text())
        self.assertEqual(settings["architecture"], "cascade")
        self.assertIn("student_relevance", settings)
        self.assertIn("student_sentiment", settings)

    def test_original_data_and_both_comment_holdout_identities_are_preserved(self):
        original = ROOT / "demo/data/kubernetes.json"
        metadata = read(ROOT / "demo/data/kubernetes-v2.metadata.json")
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), metadata["original_comment_sha256"])
        self.assertEqual(metadata["original_comment_count"], 1200)
        self.assertEqual(len(rows(original)), 1200)

        def splits(source):
            source = rows(source)
            a, b = split_threads(source, .2)
            train = [source[index] for index in a]
            fit, dev = split_threads(train, .2)
            return ({train[index]["id"] for index in fit}, {train[index]["id"] for index in dev},
                    {source[index]["id"] for index in b})

        old_fit, old_dev, old_final = splits(original)
        new_fit, new_dev, new_final = splits(ROOT / "demo/data/kubernetes-v2.json")
        self.assertEqual(new_dev, old_dev)
        self.assertEqual(new_final, old_final)
        self.assertTrue(old_fit <= new_fit)
        self.assertEqual(len(new_fit - old_fit), metadata["extra_fit_only_count"])


class CascadeProfileTests(unittest.TestCase):
    def test_compose_override_selects_cascade_for_only_the_existing_five_services(self):
        base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
        override = yaml.safe_load((ROOT / "docker-compose.cascade.yml").read_text())
        services = {"collector", "storage", "ml", "web_master", "visualization"}
        self.assertEqual(set(override), {"services"})
        self.assertEqual(set(override["services"]), services)
        self.assertEqual({name for name, value in base["services"].items() if not value.get("profiles")}, services)
        self.assertEqual(base["services"]["teacher"]["profiles"], ["training"])
        for name in services:
            change = override["services"][name]
            self.assertEqual(set(change), {"volumes"})
            # Compose merges service volumes by target, replacing the default bind
            # instead of appending a second mount at /app/config.yaml.
            mounts = {volume.split(":")[1]: volume for volume in base["services"][name].get("volumes", [])}
            mounts.update({volume.split(":")[1]: volume for volume in change["volumes"]})
            self.assertEqual(mounts["/app/config.yaml"], "./config-cascade.yaml:/app/config.yaml:ro")
            for volume in base["services"][name].get("volumes", []):
                target = volume.split(":")[1]
                if target not in {"/app/config.yaml", "/app/runtime/ml/config.yaml"}:
                    self.assertEqual(mounts[target], volume)
            if name == "ml":
                self.assertEqual(mounts["/app/runtime/ml/config.yaml"],
                                 "./runtime/ml/cascade.yaml:/app/runtime/ml/config.yaml:ro")
        for name in ("collector", "ml", "web_master"):
            self.assertIn("./config.yaml:/app/config.yaml:ro", base["services"][name]["volumes"])
        self.assertIn("./runtime/ml/config.yaml:/app/runtime/ml/config.yaml:ro", base["services"]["ml"]["volumes"])

    def test_demo_profile_is_isolated_natively_without_enabling_teacher(self):
        config = yaml.safe_load((ROOT / "demo/cascade.yaml").read_text())
        self.assertFalse(config["with_teacher"])
        self.assertEqual(config["native"]["base_port"], 8200)
        self.assertEqual(config["native"]["data_dir"], ".local-data/demo-cascade")
        self.assertEqual(config["ports"], {"api": 8081, "ui": 8080, "teacher": 8082})
        self.assertEqual(config["check"]["url"], "http://127.0.0.1:8081")
        self.assertEqual(config["check"]["ui_url"], "http://127.0.0.1:8080")

    def test_ci_explicitly_selects_experimental_compose_and_host_reference(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        environment = workflow["jobs"]["demo"]["env"]
        self.assertEqual(environment["COMPOSE_FILE"], "docker-compose.yml:docker-compose.cascade.yml")
        self.assertEqual(environment["COMPOSE_PROJECT_NAME"], "hn-ci-cascade")
        self.assertEqual(environment["MONITORING_CONFIG"], "${{ github.workspace }}/config-cascade.yaml")
        commands = "\n".join(step.get("run", "") for step in workflow["jobs"]["demo"]["steps"])
        for source in (
            "config-cascade.yaml", "docker-compose.yml", "docker-compose.cascade.yml",
            "demo/cascade.yaml", ".github", "docs",
        ):
            self.assertIn(f'docker cp {source} "$container:/app/{source}"', commands)
        # The immutable role config and all snapshots are already part of the ML image.
        dockerfile = (ROOT / "runtime/ml/Dockerfile").read_text()
        self.assertIn("COPY runtime/ml ./runtime/ml", dockerfile)
        self.assertIn("COPY demo/data ./demo/data", dockerfile)
        self.assertNotIn("MONITOR_TEST_DEFAULT_", commands)


if __name__ == "__main__":
    unittest.main()
