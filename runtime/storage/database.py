import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SQL_DIR = Path(__file__).with_name("sql")


def load_sql(filename: str) -> str:
    return (SQL_DIR / filename).read_text(encoding="utf-8")


SCHEMA = load_sql("schema.sql")
LEGACY_SCORE_MIGRATION = load_sql("legacy_score_migration.sql")
UPSERT_COMMENT = load_sql("upsert_comment.sql")
UPSERT_PREDICTION = load_sql("upsert_prediction.sql")
UPSERT_LABEL = load_sql("upsert_label.sql")
SELECT_COMMENT_CONTENT_HASH = load_sql("select_comment_content_hash.sql")
HEALTH_CHECK = load_sql("health.sql")
COUNT_COMMENTS = load_sql("count_comments.sql")
LIST_COMMENTS = load_sql("list_comments.sql")
GET_COMMENT = load_sql("get_comment.sql")
DELETE_COMMENT = load_sql("delete_comment.sql")
COUNT_PREDICTIONS = load_sql("count_predictions.sql")
LIST_PREDICTIONS = load_sql("list_predictions.sql")
ANALYTICS = load_sql("analytics.sql")
COUNT_LABELS = load_sql("count_labels.sql")
LIST_LABELS = load_sql("list_labels.sql")


class Database:
    def __init__(self, path: Path, timeout: float) -> None:
        self.path = path
        self.timeout = timeout

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                # Version 0 stored scores on the legacy 0–5 scale.
                connection.execute(LEGACY_SCORE_MIGRATION)
                connection.execute("PRAGMA user_version = 1")
            connection.commit()

    @contextmanager
    def connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            if write:
                connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
