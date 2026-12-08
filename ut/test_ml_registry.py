"""Tiny local checkpoints exercise bounded registry memory and cold-miss concurrency."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from queue import Queue
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import weakref


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
import registry


class Checkpoint(dict):
    """Weak-referenceable test artifact."""


class ObservedLock:
    def __init__(self):
        self.lock = threading.Lock()
        self.attempts = Queue()

    def __enter__(self):
        self.attempts.put(threading.get_ident())
        self.lock.acquire()
        return self

    def __exit__(self, *args):
        self.lock.release()


class RegistryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "registry.sqlite3"
        self.registry = registry.Registry(self.path)
        self.state = {"models": {}, "jobs": {}}
        for version in (1, 2, 3):
            payload, checksum = registry.serialize(Checkpoint(version=version, values=[1, 2, 3]))
            self.registry.save(self.state, ("m", version, checksum, payload))

    def test_one_entry_cache_reuses_identity_and_reloads_evicted_versions(self):
        with patch.object(registry.joblib, "load", wraps=registry.joblib.load) as load:
            first = self.registry.load("m", 1)
            self.assertIs(self.registry.load("m", 1), first)
            second = self.registry.load("m", 2)
            self.assertIs(self.registry.load("m", 2), second)
            reloaded = self.registry.load("m", 1)
        self.assertEqual(reloaded, first)
        self.assertIsNot(reloaded, first)
        self.assertEqual(load.call_count, 3)

    def test_evicted_reference_is_released_before_next_deserialization(self):
        artifact = self.registry.load("m", 1)
        previous = weakref.ref(artifact)
        del artifact
        original_load = registry.joblib.load

        def checked_load(*args, **kwargs):
            self.assertIsNone(previous(), "The old cached checkpoint survived into the next load")
            return original_load(*args, **kwargs)

        with patch.object(registry.joblib, "load", side_effect=checked_load):
            self.assertEqual(self.registry.load("m", 2)["version"], 2)

    def test_failed_miss_evicts_old_value_and_does_not_cache_failure(self):
        artifact = self.registry.load("m", 1)
        previous = weakref.ref(artifact)
        del artifact
        with self.assertRaisesRegex(ValueError, "not found"):
            self.registry.load("m", 99)
        self.assertIsNone(previous())
        self.assertEqual(self.registry.load("m", 1)["version"], 1)

    def test_same_cold_miss_is_single_flight_for_all_waiters(self):
        gate, entered = threading.Event(), threading.Event()
        admission = ObservedLock()
        original_load = registry.joblib.load

        def blocked_load(*args, **kwargs):
            entered.set()
            self.assertTrue(gate.wait(5), "Test did not release deserialization")
            return original_load(*args, **kwargs)

        with patch.object(self.registry, "_load_lock", admission), patch.object(
            registry.joblib, "load", side_effect=blocked_load,
        ) as load, ThreadPoolExecutor(max_workers=6) as executor:
            try:
                futures = [executor.submit(self.registry.load, "m", 1) for _ in range(6)]
                self.assertTrue(entered.wait(2))
                for _ in futures:
                    admission.attempts.get(timeout=2)
                self.assertEqual(load.call_count, 1)
            finally:
                gate.set()
            artifacts = [future.result(timeout=2) for future in futures]
        self.assertEqual(load.call_count, 1)
        self.assertTrue(all(artifact is artifacts[0] for artifact in artifacts))

    def test_different_cold_keys_never_deserialize_concurrently(self):
        gate, entered = threading.Event(), threading.Event()
        admission = ObservedLock()
        original_load = registry.joblib.load
        active, peak = 0, 0
        counter_lock = threading.Lock()

        def blocked_load(*args, **kwargs):
            nonlocal active, peak
            with counter_lock:
                active += 1
                peak = max(active, peak)
            try:
                entered.set()
                self.assertTrue(gate.wait(5), "Test did not release deserialization")
                return original_load(*args, **kwargs)
            finally:
                with counter_lock:
                    active -= 1

        with patch.object(self.registry, "_load_lock", admission), patch.object(
            registry.joblib, "load", side_effect=blocked_load,
        ) as load, ThreadPoolExecutor(max_workers=3) as executor:
            try:
                futures = [executor.submit(self.registry.load, "m", version) for version in (1, 2, 3)]
                self.assertTrue(entered.wait(2))
                for _ in futures:
                    admission.attempts.get(timeout=2)
                self.assertEqual(load.call_count, 1)
            finally:
                gate.set()
            self.assertEqual([future.result(timeout=2)["version"] for future in futures], [1, 2, 3])
        self.assertEqual(load.call_count, 3)
        self.assertEqual(peak, 1)

    def test_cache_belongs_to_each_registry_instance(self):
        other = registry.Registry(self.path)
        first = self.registry.load("m", 1)
        second = other.load("m", 1)
        self.assertIsNot(first, second)
        self.registry.load("m", 2)
        self.assertIs(other.load("m", 1), second)

    def test_checksum_failure_is_rejected_before_deserialization(self):
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE model_artifacts SET sha256 = ? WHERE version = 1", ("0" * 64,))
        with patch.object(registry.joblib, "load", side_effect=AssertionError("Corrupt payload must not load")):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                self.registry.load("m", 1)
        self.assertEqual(self.registry.load("m", 2)["version"], 2)

    def test_serialized_payload_budget_is_below_sqlite_limit_and_checked_on_save(self):
        self.assertLess(registry.MAX_ARTIFACT_BYTES, 1_000_000_000)
        artifact = {"value": "tiny"}
        payload, checksum = registry.serialize(artifact)
        replacement = {"models": {"new": {}}, "jobs": {}}
        with patch.object(registry, "MAX_ARTIFACT_BYTES", len(payload) - 1):
            with self.assertRaisesRegex(ValueError, "SQLite BLOB budget"):
                registry.serialize(artifact)
            with self.assertRaisesRegex(ValueError, "SQLite BLOB budget"):
                self.registry.save(replacement, ("new", 1, checksum, payload))
        self.assertEqual(self.registry.state(), self.state)
        with self.assertRaisesRegex(ValueError, "not found"):
            self.registry.load("new", 1)
        with patch.object(registry, "MAX_ARTIFACT_BYTES", len(payload)):
            self.assertEqual(registry.serialize(artifact), (payload, hashlib.sha256(payload).hexdigest()))
            self.registry.save(replacement, ("new", 1, checksum, payload))
        self.assertEqual(self.registry.load("new", 1), artifact)
        self.assertEqual(self.registry.state(), replacement)


if __name__ == "__main__":
    unittest.main()
