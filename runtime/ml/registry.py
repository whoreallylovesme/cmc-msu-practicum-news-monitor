"""Persist model revisions and their serialized artifacts in one SQLite transaction."""

import hashlib
import io
import json
import sqlite3
import threading
from contextlib import closing

import joblib


MAX_ARTIFACT_BYTES = 950_000_000  # Headroom below SQLite's usual 1GB row/BLOB limit.


class Registry:
    def __init__(self, path):
        self.path = path
        self._load_lock = threading.Lock()
        self._cached_key = None
        self._cached_artifact = None
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS service_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_artifacts (
                    model_id TEXT NOT NULL,
                    version INTEGER NOT NULL CHECK (version > 0),
                    sha256 TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    PRIMARY KEY (model_id, version)
                );
            """)

    def state(self):
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute("SELECT payload FROM service_state WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else {"models": {}, "jobs": {}}

    def save(self, state, revision=None):
        if revision is not None and len(revision[3]) > MAX_ARTIFACT_BYTES:
            raise ValueError("Serialized model artifact exceeds the safe SQLite BLOB budget")
        with closing(sqlite3.connect(self.path)) as connection, connection:
            if revision is not None:
                connection.execute(
                    "INSERT INTO model_artifacts VALUES (?, ?, ?, ?)",
                    revision,
                )
            connection.execute(
                """INSERT INTO service_state VALUES (1, ?)
                   ON CONFLICT (id) DO UPDATE SET payload = excluded.payload""",
                (json.dumps(state, ensure_ascii=False, allow_nan=False),),
            )

    def load(self, model_id, version):
        """Single-flight deserialization, with at most one cached artifact per registry."""
        with self._load_lock:
            key = (model_id, version)
            if key == self._cached_key:
                return self._cached_artifact
            # Drop our old reference before allocating the next checkpoint. Callers
            # may still own it; service admission bounds those longer-lived uses.
            self._cached_key = None
            self._cached_artifact = None
            with closing(sqlite3.connect(self.path)) as connection:
                row = connection.execute(
                    "SELECT payload, sha256 FROM model_artifacts WHERE model_id = ? AND version = ?",
                    (model_id, version),
                ).fetchone()
            if row is None:
                raise ValueError("Model artifact not found")
            payload, checksum = row
            if hashlib.sha256(payload).hexdigest() != checksum:
                raise ValueError("Model artifact checksum mismatch")
            artifact = joblib.load(io.BytesIO(payload))
            self._cached_artifact = artifact
            self._cached_key = key
            return artifact


def serialize(artifact):
    with io.BytesIO() as buffer:
        joblib.dump(artifact, buffer, compress=3)
        if buffer.tell() > MAX_ARTIFACT_BYTES:
            raise ValueError("Serialized model artifact exceeds the safe SQLite BLOB budget")
        payload = buffer.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()
