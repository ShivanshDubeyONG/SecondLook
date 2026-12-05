"""DuckDB evaluation ledger for pilot runs (``DECISIONS.md`` D32).

Separate from :mod:`secondlook.storage`, whose schema is unchanged. One row per
evaluated pilot record holds the canonical evaluation JSON (authoritative) plus
flattened query columns that are re-checked against that JSON on every read.
A row is written once: saving an identical record again is a no-op, and a
different record for the same run and ordinal is an error. Each save is one
transaction, so a crash never leaves a half-written row.

The ledger holds dataset text (questions are not stored, but primary answers
and question IDs are) and must live in a git-ignored location.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import duckdb

from secondlook.evaluation import (
    FEATURE_FIELDS,
    TIMING_FIELDS,
    EvaluationError,
    EvaluationRecord,
    canonical_json,
)

__all__ = ["EVALUATION_STORAGE_SCHEMA_VERSION", "EvaluationStore", "SessionRecord"]

EVALUATION_STORAGE_SCHEMA_VERSION: Final = 1
_CONNECTION_CONFIG: Final = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
}
_FEATURE_TYPES: Final = {
    "mean_nll": "DOUBLE",
    "logprob_p10": "DOUBLE",
    "mean_token_entropy": "DOUBLE",
    "answer_token_count": "INTEGER",
    "minimum_selected_probability_diagnostic": "DOUBLE",
    "primary_is_truncated": "BOOLEAN",
    "sample_semantic_entropy": "DOUBLE",
    "dominant_cluster_share": "DOUBLE",
    "cluster_count": "INTEGER",
    "truncated_sample_count": "INTEGER",
    "primary_matches_largest_cluster": "BOOLEAN",
    **dict.fromkeys(TIMING_FIELDS, "DOUBLE"),
}
_RECORD_COLUMNS: Final = (
    "evaluation_run_id",
    "ordinal",
    "question_id",
    "analysis_id",
    "analysis_status",
    "correctness_label",
    "failed_stage",
    "failure_reason_code",
    *FEATURE_FIELDS,
    *TIMING_FIELDS,
    "record_json",
    "created_at",
)
_SCHEMA: Final = [
    "CREATE TABLE evaluation_metadata (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    "CREATE TABLE evaluation_runs ("
    " evaluation_run_id VARCHAR PRIMARY KEY,"
    " run_config_json VARCHAR NOT NULL,"
    " record_count INTEGER NOT NULL,"
    " created_at TIMESTAMP NOT NULL)",
    "CREATE TABLE evaluation_records ("
    " evaluation_run_id VARCHAR NOT NULL,"
    " ordinal INTEGER NOT NULL,"
    " question_id VARCHAR NOT NULL,"
    " analysis_id VARCHAR NOT NULL,"
    " analysis_status VARCHAR NOT NULL CHECK (analysis_status IN ('complete', 'cant_tell')),"
    " correctness_label VARCHAR CHECK (correctness_label IN ('correct', 'incorrect')),"
    " failed_stage VARCHAR,"
    " failure_reason_code VARCHAR,"
    + "".join(f" {name} {kind}," for name, kind in _FEATURE_TYPES.items())
    + " record_json VARCHAR NOT NULL,"
    " created_at TIMESTAMP NOT NULL,"
    " PRIMARY KEY (evaluation_run_id, ordinal),"
    " UNIQUE (evaluation_run_id, question_id),"
    " CHECK ((analysis_status = 'complete') = (correctness_label IS NOT NULL)))",
    "CREATE TABLE run_sessions ("
    " evaluation_run_id VARCHAR NOT NULL,"
    " session_index INTEGER NOT NULL,"
    " started_at TIMESTAMP NOT NULL,"
    " ended_at TIMESTAMP,"
    " exit_status VARCHAR,"
    " records_evaluated INTEGER,"
    " analyses_run INTEGER,"
    " analyses_reused INTEGER,"
    " wall_seconds DOUBLE,"
    " model_load_seconds DOUBLE,"
    " peak_rss_bytes BIGINT,"
    " peak_vram_allocated_bytes BIGINT,"
    " peak_vram_reserved_bytes BIGINT,"
    " min_available_ram_bytes BIGINT,"
    " hf_cache_digest_before VARCHAR,"
    " hf_cache_digest_after VARCHAR,"
    " PRIMARY KEY (evaluation_run_id, session_index))",
]
_SQL_INSERT_RECORD: Final = (
    f"INSERT INTO evaluation_records ({', '.join(_RECORD_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _RECORD_COLUMNS)})"
)
_SQL_GET_RECORD: Final = (
    f"SELECT {', '.join(_RECORD_COLUMNS)} FROM evaluation_records "
    "WHERE evaluation_run_id = ? AND ordinal = ?"
)
_SQL_RECORDS: Final = (
    f"SELECT {', '.join(_RECORD_COLUMNS)} FROM evaluation_records "
    "WHERE evaluation_run_id = ? ORDER BY ordinal"
)
_SESSION_COLUMNS: Final = (
    "evaluation_run_id",
    "session_index",
    "started_at",
    "ended_at",
    "exit_status",
    "records_evaluated",
    "analyses_run",
    "analyses_reused",
    "wall_seconds",
    "model_load_seconds",
    "peak_rss_bytes",
    "peak_vram_allocated_bytes",
    "peak_vram_reserved_bytes",
    "min_available_ram_bytes",
    "hf_cache_digest_before",
    "hf_cache_digest_after",
)


class SessionRecord(dict[str, Any]):
    """One runner session's runtime and resource row, as a plain mapping."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _naive_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise EvaluationError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).replace(tzinfo=None)


class EvaluationStore:
    """A DuckDB evaluation ledger. Use :meth:`open`; close it when done."""

    def __init__(
        self, connection: duckdb.DuckDBPyConnection, clock: Callable[[], datetime]
    ) -> None:
        self._connection: duckdb.DuckDBPyConnection | None = connection
        self._clock = clock

    @classmethod
    def open(
        cls, path: Path, *, read_only: bool = False, clock: Callable[[], datetime] = _utc_now
    ) -> EvaluationStore:
        if read_only and not path.is_file():
            raise EvaluationError("a read-only ledger needs an existing database file")
        if not path.parent.is_dir():
            raise EvaluationError("the ledger directory does not exist")
        try:
            connection = duckdb.connect(
                str(path), read_only=read_only, config=dict(_CONNECTION_CONFIG)
            )
        except duckdb.Error as error:
            raise EvaluationError(f"could not open the ledger: {type(error).__name__}") from error
        store = cls(connection, clock)
        try:
            store._initialize(read_only)
        except BaseException:
            store.close()
            raise
        return store

    def _db(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise EvaluationError("the ledger is closed")
        return self._connection

    def _initialize(self, read_only: bool) -> None:
        db = self._db()
        tables = {row[0] for row in db.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        expected = {"evaluation_metadata", "evaluation_runs", "evaluation_records", "run_sessions"}
        if not tables:
            if read_only:
                raise EvaluationError("the ledger is not initialized")
            db.execute("BEGIN TRANSACTION")
            try:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute(
                    "INSERT INTO evaluation_metadata "
                    "VALUES ('evaluation_storage_schema_version', ?)",
                    [str(EVALUATION_STORAGE_SCHEMA_VERSION)],
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            return
        if tables != expected:
            raise EvaluationError("the database is not a SecondLook evaluation ledger")
        version = db.execute(
            "SELECT value FROM evaluation_metadata WHERE key = 'evaluation_storage_schema_version'"
        ).fetchone()
        if version is None or version[0] != str(EVALUATION_STORAGE_SCHEMA_VERSION):
            raise EvaluationError("unsupported evaluation ledger schema version")

    @property
    def closed(self) -> bool:
        return self._connection is None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> EvaluationStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _transaction(self, work: Callable[[duckdb.DuckDBPyConnection], Any]) -> Any:
        db = self._db()
        db.execute("BEGIN TRANSACTION")
        try:
            value = work(db)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        return value

    # --- runs ---------------------------------------------------------------------------

    def ensure_run(self, run_id: str, run_config: dict[str, Any], record_count: int) -> None:
        """Register a run, or confirm an existing one has the identical configuration."""
        config_json = canonical_json(run_config)

        def work(db: duckdb.DuckDBPyConnection) -> None:
            row = db.execute(
                "SELECT run_config_json, record_count FROM evaluation_runs "
                "WHERE evaluation_run_id = ?",
                [run_id],
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO evaluation_runs VALUES (?, ?, ?, ?)",
                    [run_id, config_json, record_count, _naive_utc(self._clock())],
                )
            elif row[0] != config_json or row[1] != record_count:
                raise EvaluationError(
                    "an evaluation run with this ID has a different configuration"
                )

        self._transaction(work)

    def run_config(self, run_id: str) -> dict[str, Any] | None:
        row = (
            self._db()
            .execute(
                "SELECT run_config_json FROM evaluation_runs WHERE evaluation_run_id = ?", [run_id]
            )
            .fetchone()
        )
        if row is None:
            return None
        value: dict[str, Any] = json.loads(row[0])
        return value

    def run_ids(self) -> list[str]:
        rows = (
            self._db()
            .execute("SELECT evaluation_run_id FROM evaluation_runs ORDER BY evaluation_run_id")
            .fetchall()
        )
        return [str(r[0]) for r in rows]

    # --- records ------------------------------------------------------------------------

    @staticmethod
    def _row_values(record: EvaluationRecord, created_at: datetime) -> list[Any]:
        features = record.feature_map
        return [
            record.evaluation_run_id,
            record.ordinal,
            record.question_id,
            record.analysis_id,
            record.analysis_status,
            record.correctness_label,
            record.failed_stage,
            record.failure_reason_code,
            *(features[name] for name in (*FEATURE_FIELDS, *TIMING_FIELDS)),
            canonical_json(record.to_dict()),
            created_at,
        ]

    @classmethod
    def _record_from_row(cls, row: Sequence[Any]) -> EvaluationRecord:
        values = dict(zip(_RECORD_COLUMNS, row, strict=True))
        record = EvaluationRecord.from_dict(json.loads(values["record_json"]))
        if canonical_json(record.to_dict()) != values["record_json"]:
            raise EvaluationError("stored evaluation JSON is not canonical")
        expected = cls._row_values(record, values["created_at"])
        for name, stored, derived in zip(_RECORD_COLUMNS, row, expected, strict=True):
            if stored != derived and not (
                isinstance(stored, float) and isinstance(derived, float) and stored == derived
            ):
                raise EvaluationError(f"stored column {name} disagrees with the stored record")
        return record

    def get_record(self, run_id: str, ordinal: int) -> EvaluationRecord | None:
        row = self._db().execute(_SQL_GET_RECORD, [run_id, ordinal]).fetchone()
        return None if row is None else self._record_from_row(row)

    def save_record(self, record: EvaluationRecord) -> None:
        """Insert once; an identical repeat is a no-op, a different one is an error."""

        def work(db: duckdb.DuckDBPyConnection) -> None:
            if (
                db.execute(
                    "SELECT 1 FROM evaluation_runs WHERE evaluation_run_id = ?",
                    [record.evaluation_run_id],
                ).fetchone()
                is None
            ):
                raise EvaluationError("the evaluation run is not registered")
            row = db.execute(_SQL_GET_RECORD, [record.evaluation_run_id, record.ordinal]).fetchone()
            if row is not None:
                if self._record_from_row(row) != record:
                    raise EvaluationError("a different evaluation is stored for this ordinal")
                return
            db.execute(_SQL_INSERT_RECORD, self._row_values(record, _naive_utc(self._clock())))
            stored = db.execute(
                _SQL_GET_RECORD, [record.evaluation_run_id, record.ordinal]
            ).fetchone()
            if stored is None or self._record_from_row(stored) != record:
                raise EvaluationError("evaluation record did not read back identically")

        try:
            self._transaction(work)
        except duckdb.ConstraintException as error:
            raise EvaluationError("evaluation record violates a ledger constraint") from error

    def records(self, run_id: str) -> list[EvaluationRecord]:
        rows = self._db().execute(_SQL_RECORDS, [run_id]).fetchall()
        return [self._record_from_row(row) for row in rows]

    def count(self, run_id: str) -> int:
        row = (
            self._db()
            .execute(
                "SELECT count(*) FROM evaluation_records WHERE evaluation_run_id = ?", [run_id]
            )
            .fetchone()
        )
        return int(row[0]) if row else 0

    # --- sessions -----------------------------------------------------------------------

    def start_session(self, run_id: str) -> int:
        def work(db: duckdb.DuckDBPyConnection) -> int:
            row = db.execute(
                "SELECT coalesce(max(session_index), -1) + 1 FROM run_sessions "
                "WHERE evaluation_run_id = ?",
                [run_id],
            ).fetchone()
            index = int(row[0]) if row else 0
            db.execute(
                "INSERT INTO run_sessions (evaluation_run_id, session_index, started_at) "
                "VALUES (?, ?, ?)",
                [run_id, index, _naive_utc(self._clock())],
            )
            return index

        index: int = self._transaction(work)
        return index

    def end_session(self, run_id: str, index: int, values: dict[str, Any]) -> None:
        allowed = set(_SESSION_COLUMNS) - {
            "evaluation_run_id",
            "session_index",
            "started_at",
            "ended_at",
        }
        if set(values) - allowed:
            raise EvaluationError(f"unknown session fields {sorted(set(values) - allowed)}")
        names = sorted(values)
        assignments = ", ".join(f"{name} = ?" for name in ["ended_at", *names])
        sql = (
            f"UPDATE run_sessions SET {assignments} "
            "WHERE evaluation_run_id = ? AND session_index = ?"
        )
        params = [_naive_utc(self._clock()), *(values[n] for n in names), run_id, index]
        self._transaction(lambda db: db.execute(sql, params))

    def sessions(self, run_id: str) -> list[SessionRecord]:
        rows = (
            self._db()
            .execute(
                f"SELECT {', '.join(_SESSION_COLUMNS)} FROM run_sessions "
                "WHERE evaluation_run_id = ? ORDER BY session_index",
                [run_id],
            )
            .fetchall()
        )
        return [SessionRecord(zip(_SESSION_COLUMNS, row, strict=True)) for row in rows]
