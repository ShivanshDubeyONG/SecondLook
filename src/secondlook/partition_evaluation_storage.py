"""DuckDB ledger for tri-state partition evaluations (``docs/DECISIONS.md`` D37).

A new schema, separate from the pilot ledger (:mod:`secondlook.evaluation_storage`) and
the analysis store, both unchanged. One row per evaluated partition record holds the
canonical evaluation JSON (authoritative) plus flattened query columns that are
re-checked against it on every read. A row is written once: an identical repeat is a
no-op and a different record for the same run and ordinal is an error (never
``INSERT OR REPLACE``). Each write is one transaction. All SQL is static and
parameterized.

Rows hold question IDs, primary answers and alias evidence, so the file must live in a
git-ignored location.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import duckdb

from secondlook.partition_evaluation import (
    FIELDS,
    PartitionEvaluation,
    PartitionEvaluationError,
    canonical_json,
)

__all__ = ["PARTITION_EVALUATION_STORAGE_SCHEMA_VERSION", "PartitionEvaluationStore"]

PARTITION_EVALUATION_STORAGE_SCHEMA_VERSION: Final = "partition_evaluation_storage_v1"
_CONNECTION_CONFIG: Final = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
}
_FIELD_TYPES: Final = {
    "mean_nll": "DOUBLE",
    "logprob_p10": "DOUBLE",
    "negative_logprob_p10": "DOUBLE",
    "mean_token_entropy": "DOUBLE",
    "answer_token_count": "INTEGER",
    "minimum_selected_probability_diagnostic": "DOUBLE",
    "max_vocab_tail_probability_mass": "DOUBLE",
    "sample_semantic_entropy": "DOUBLE",
    "dominant_cluster_share": "DOUBLE",
    "semantic_disagreement": "DOUBLE",
    "cluster_count": "INTEGER",
    "primary_relationship": "VARCHAR",
    "primary_equivalent_sample_count": "INTEGER",
    "primary_matches_largest_cluster": "BOOLEAN",
    "primary_is_truncated": "BOOLEAN",
    "truncated_sample_count": "INTEGER",
    "primary_generation_seconds": "DOUBLE",
    "sampling_seconds": "DOUBLE",
    "nli_seconds": "DOUBLE",
    "clustering_seconds": "DOUBLE",
    "total_seconds": "DOUBLE",
}
assert tuple(_FIELD_TYPES) == FIELDS

_TABLES: Final = frozenset(
    {
        "partition_eval_metadata",
        "partition_eval_runs",
        "partition_eval_records",
        "partition_eval_sessions",
    }
)
_RECORD_COLUMNS: Final = (
    "evaluation_run_id",
    "partition",
    "ordinal",
    "question_id",
    "analysis_id",
    "analysis_status",
    "failed_stage",
    "failure_reason_code",
    "correctness_policy_version",
    "correctness_label",
    "binary_target",
    "ambiguity_reason",
    "assessment_json",
    *FIELDS,
    "record_json",
    "created_at",
)
_SCHEMA: Final = (
    "CREATE TABLE partition_eval_metadata (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    "CREATE TABLE partition_eval_runs ("
    " evaluation_run_id VARCHAR PRIMARY KEY,"
    " run_config_json VARCHAR NOT NULL,"
    " expected_count INTEGER NOT NULL CHECK (expected_count > 0),"
    " created_at TIMESTAMP NOT NULL,"
    " completed_at TIMESTAMP)",
    "CREATE TABLE partition_eval_records ("
    " evaluation_run_id VARCHAR NOT NULL,"
    " partition VARCHAR NOT NULL,"
    " ordinal INTEGER NOT NULL CHECK (ordinal >= 0),"
    " question_id VARCHAR NOT NULL,"
    " analysis_id VARCHAR NOT NULL,"
    " analysis_status VARCHAR NOT NULL CHECK (analysis_status IN ('complete', 'cant_tell')),"
    " failed_stage VARCHAR,"
    " failure_reason_code VARCHAR,"
    " correctness_policy_version VARCHAR NOT NULL,"
    " correctness_label VARCHAR"
    " CHECK (correctness_label IN ('correct', 'incorrect', 'ambiguous')),"
    " binary_target INTEGER CHECK (binary_target IN (0, 1)),"
    " ambiguity_reason VARCHAR,"
    " assessment_json VARCHAR,"
    + "".join(f" {name} {kind}," for name, kind in _FIELD_TYPES.items())
    + " record_json VARCHAR NOT NULL,"
    " created_at TIMESTAMP NOT NULL,"
    " PRIMARY KEY (evaluation_run_id, ordinal),"
    " UNIQUE (evaluation_run_id, question_id),"
    " UNIQUE (evaluation_run_id, analysis_id),"
    " CHECK ((analysis_status = 'complete') = (correctness_label IS NOT NULL)),"
    " CHECK ((analysis_status = 'complete') = (assessment_json IS NOT NULL)),"
    " CHECK ((binary_target IS NOT NULL) ="
    " (correctness_label IS NOT NULL AND correctness_label <> 'ambiguous')),"
    " CHECK (binary_target IS NULL OR (binary_target = 1) = (correctness_label = 'incorrect')),"
    " CHECK ((ambiguity_reason IS NOT NULL) = coalesce(correctness_label = 'ambiguous', false)))",
    "CREATE TABLE partition_eval_sessions ("
    " evaluation_run_id VARCHAR NOT NULL,"
    " session_index INTEGER NOT NULL,"
    " started_at TIMESTAMP NOT NULL,"
    " ended_at TIMESTAMP,"
    " exit_status VARCHAR,"
    " records_evaluated INTEGER,"
    " records_skipped INTEGER,"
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
    " network_attempts INTEGER,"
    " pilot_prefix_status VARCHAR,"
    " PRIMARY KEY (evaluation_run_id, session_index))",
)
_SQL_TABLES: Final = "SELECT table_name FROM duckdb_tables()"
_SQL_INSERT_METADATA: Final = (
    "INSERT INTO partition_eval_metadata VALUES ('storage_schema_version', ?)"
)
_SQL_SCHEMA_VERSION: Final = (
    "SELECT value FROM partition_eval_metadata WHERE key = 'storage_schema_version'"
)
_SQL_GET_RUN: Final = (
    "SELECT run_config_json, expected_count, completed_at FROM partition_eval_runs "
    "WHERE evaluation_run_id = ?"
)
_SQL_INSERT_RUN: Final = (
    "INSERT INTO partition_eval_runs (evaluation_run_id, run_config_json, expected_count,"
    " created_at) VALUES (?, ?, ?, ?)"
)
_SQL_RUN_IDS: Final = "SELECT evaluation_run_id FROM partition_eval_runs ORDER BY evaluation_run_id"
_SQL_COMPLETE_RUN: Final = (
    "UPDATE partition_eval_runs SET completed_at = ? "
    "WHERE evaluation_run_id = ? AND completed_at IS NULL"
)
_SQL_INSERT_RECORD: Final = (
    f"INSERT INTO partition_eval_records ({', '.join(_RECORD_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _RECORD_COLUMNS)})"
)
_SQL_GET_RECORD: Final = (
    f"SELECT {', '.join(_RECORD_COLUMNS)} FROM partition_eval_records "
    "WHERE evaluation_run_id = ? AND ordinal = ?"
)
_SQL_RECORDS: Final = (
    f"SELECT {', '.join(_RECORD_COLUMNS)} FROM partition_eval_records "
    "WHERE evaluation_run_id = ? ORDER BY ordinal"
)
_SQL_COUNT: Final = "SELECT count(*) FROM partition_eval_records WHERE evaluation_run_id = ?"
_SQL_ORDINAL_RANGE: Final = (
    "SELECT count(*), min(ordinal), max(ordinal), count(DISTINCT ordinal) "
    "FROM partition_eval_records WHERE evaluation_run_id = ?"
)
_SESSION_COLUMNS: Final = (
    "evaluation_run_id",
    "session_index",
    "started_at",
    "ended_at",
    "exit_status",
    "records_evaluated",
    "records_skipped",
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
    "network_attempts",
    "pilot_prefix_status",
)
SESSION_VALUE_FIELDS: Final = _SESSION_COLUMNS[4:]
_SQL_NEXT_SESSION: Final = (
    "SELECT coalesce(max(session_index), -1) + 1 FROM partition_eval_sessions "
    "WHERE evaluation_run_id = ?"
)
_SQL_START_SESSION: Final = (
    "INSERT INTO partition_eval_sessions (evaluation_run_id, session_index, started_at) "
    "VALUES (?, ?, ?)"
)
_SQL_END_SESSION: Final = (
    "UPDATE partition_eval_sessions SET ended_at = ?, "
    + ", ".join(f"{name} = ?" for name in SESSION_VALUE_FIELDS)
    + " WHERE evaluation_run_id = ? AND session_index = ? AND ended_at IS NULL"
)
_SQL_SESSIONS: Final = (
    f"SELECT {', '.join(_SESSION_COLUMNS)} FROM partition_eval_sessions "
    "WHERE evaluation_run_id = ? ORDER BY session_index"
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _naive_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise PartitionEvaluationError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).replace(tzinfo=None)


def _same(a: Any, b: Any) -> bool:
    """Type-strict equality, so True never equals 1."""
    return type(a) is type(b) and a == b


class PartitionEvaluationStore:
    """A DuckDB tri-state evaluation ledger. Use :meth:`open`; close it when done."""

    def __init__(
        self, connection: duckdb.DuckDBPyConnection, clock: Callable[[], datetime]
    ) -> None:
        self._connection: duckdb.DuckDBPyConnection | None = connection
        self._clock = clock

    @classmethod
    def open(
        cls, path: Path, *, read_only: bool = False, clock: Callable[[], datetime] = _utc_now
    ) -> PartitionEvaluationStore:
        if read_only and not path.is_file():
            raise PartitionEvaluationError("a read-only ledger needs an existing database file")
        if not path.parent.is_dir():
            raise PartitionEvaluationError("the ledger directory does not exist")
        try:
            connection = duckdb.connect(
                str(path), read_only=read_only, config=dict(_CONNECTION_CONFIG)
            )
        except duckdb.Error as error:
            raise PartitionEvaluationError(
                f"could not open the ledger: {type(error).__name__}"
            ) from error
        store = cls(connection, clock)
        try:
            store._initialize(read_only)
        except BaseException:
            store.close()
            raise
        return store

    def _db(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise PartitionEvaluationError("the ledger is closed")
        return self._connection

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

    def _initialize(self, read_only: bool) -> None:
        db = self._db()
        tables = {row[0] for row in db.execute(_SQL_TABLES).fetchall()}
        if not tables:
            if read_only:
                raise PartitionEvaluationError("the ledger is not initialized")

            def create(db: duckdb.DuckDBPyConnection) -> None:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute(_SQL_INSERT_METADATA, [PARTITION_EVALUATION_STORAGE_SCHEMA_VERSION])

            self._transaction(create)
            return
        if tables != _TABLES:
            raise PartitionEvaluationError("the database is not a partition evaluation ledger")
        version = db.execute(_SQL_SCHEMA_VERSION).fetchone()
        if version is None or version[0] != PARTITION_EVALUATION_STORAGE_SCHEMA_VERSION:
            raise PartitionEvaluationError("unsupported partition ledger schema version")

    @property
    def closed(self) -> bool:
        return self._connection is None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> PartitionEvaluationStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # --- runs -------------------------------------------------------------------------------

    def ensure_run(self, run_id: str, run_config: Mapping[str, Any], expected_count: int) -> None:
        """Register a run, or confirm an existing one has the identical configuration."""
        config_json = canonical_json(dict(run_config))

        def work(db: duckdb.DuckDBPyConnection) -> None:
            row = db.execute(_SQL_GET_RUN, [run_id]).fetchone()
            if row is None:
                db.execute(
                    _SQL_INSERT_RUN,
                    [run_id, config_json, expected_count, _naive_utc(self._clock())],
                )
            elif row[0] != config_json or row[1] != expected_count:
                raise PartitionEvaluationError(
                    "an evaluation run with this ID has a different configuration"
                )

        self._transaction(work)

    def run_config(self, run_id: str) -> dict[str, Any] | None:
        row = self._db().execute(_SQL_GET_RUN, [run_id]).fetchone()
        if row is None:
            return None
        value: dict[str, Any] = json.loads(row[0])
        return value

    def run_status(self, run_id: str) -> dict[str, Any] | None:
        row = self._db().execute(_SQL_GET_RUN, [run_id]).fetchone()
        if row is None:
            return None
        return {"expected_count": int(row[1]), "completed": row[2] is not None}

    def run_ids(self) -> list[str]:
        return [str(r[0]) for r in self._db().execute(_SQL_RUN_IDS).fetchall()]

    def mark_complete(self, run_id: str) -> None:
        """Mark the run complete once ordinals 0..expected-1 are all committed."""

        def work(db: duckdb.DuckDBPyConnection) -> None:
            run = db.execute(_SQL_GET_RUN, [run_id]).fetchone()
            if run is None:
                raise PartitionEvaluationError("the evaluation run is not registered")
            if run[2] is not None:
                return
            count, low, high, distinct = db.execute(_SQL_ORDINAL_RANGE, [run_id]).fetchone() or (
                0,
                None,
                None,
                0,
            )
            expected = int(run[1])
            if (count, low, high, distinct) != (expected, 0, expected - 1, expected):
                raise PartitionEvaluationError(
                    f"run has {count} of {expected} records; it cannot be marked complete"
                )
            db.execute(_SQL_COMPLETE_RUN, [_naive_utc(self._clock()), run_id])

        self._transaction(work)

    # --- records ----------------------------------------------------------------------------

    @staticmethod
    def _row_values(record: PartitionEvaluation, created_at: datetime) -> list[Any]:
        values = record.field_map
        return [
            record.evaluation_run_id,
            record.partition,
            record.ordinal,
            record.question_id,
            record.analysis_id,
            record.analysis_status,
            record.failed_stage,
            record.failure_reason_code,
            record.correctness_policy_version,
            record.correctness_label,
            record.binary_target,
            record.ambiguity_reason,
            record.assessment_json,
            *(values[name] for name in FIELDS),
            canonical_json(record.to_dict()),
            created_at,
        ]

    @classmethod
    def _record_from_row(cls, row: Sequence[Any]) -> PartitionEvaluation:
        values = dict(zip(_RECORD_COLUMNS, row, strict=True))
        try:
            record = PartitionEvaluation.from_dict(json.loads(values["record_json"]))
        except (KeyError, TypeError, ValueError) as error:
            raise PartitionEvaluationError("stored evaluation JSON is unreadable") from error
        if canonical_json(record.to_dict()) != values["record_json"]:
            raise PartitionEvaluationError("stored evaluation JSON is not canonical")
        expected = cls._row_values(record, values["created_at"])
        for name, stored, derived in zip(_RECORD_COLUMNS, row, expected, strict=True):
            if not _same(stored, derived):
                raise PartitionEvaluationError(
                    f"stored column {name} disagrees with the stored record"
                )
        return record

    def get_record(self, run_id: str, ordinal: int) -> PartitionEvaluation | None:
        row = self._db().execute(_SQL_GET_RECORD, [run_id, ordinal]).fetchone()
        return None if row is None else self._record_from_row(row)

    def save_record(self, record: PartitionEvaluation) -> None:
        """Insert once; an identical repeat is a no-op, a different one is an error."""

        def work(db: duckdb.DuckDBPyConnection) -> None:
            run = db.execute(_SQL_GET_RUN, [record.evaluation_run_id]).fetchone()
            if run is None:
                raise PartitionEvaluationError("the evaluation run is not registered")
            if run[2] is not None:
                raise PartitionEvaluationError("the evaluation run is already complete")
            if record.ordinal >= int(run[1]):
                raise PartitionEvaluationError("ordinal is beyond the run's expected count")
            row = db.execute(_SQL_GET_RECORD, [record.evaluation_run_id, record.ordinal]).fetchone()
            if row is not None:
                if self._record_from_row(row) != record:
                    raise PartitionEvaluationError(
                        "a different evaluation is stored for this ordinal"
                    )
                return
            db.execute(_SQL_INSERT_RECORD, self._row_values(record, _naive_utc(self._clock())))
            stored = db.execute(
                _SQL_GET_RECORD, [record.evaluation_run_id, record.ordinal]
            ).fetchone()
            if stored is None or self._record_from_row(stored) != record:
                raise PartitionEvaluationError("evaluation record did not read back identically")

        try:
            self._transaction(work)
        except duckdb.ConstraintException as error:
            raise PartitionEvaluationError(
                "evaluation record violates a ledger constraint"
            ) from error

    def records(self, run_id: str) -> list[PartitionEvaluation]:
        rows = self._db().execute(_SQL_RECORDS, [run_id]).fetchall()
        return [self._record_from_row(row) for row in rows]

    def count(self, run_id: str) -> int:
        row = self._db().execute(_SQL_COUNT, [run_id]).fetchone()
        return int(row[0]) if row else 0

    # --- sessions ---------------------------------------------------------------------------

    def start_session(self, run_id: str) -> int:
        def work(db: duckdb.DuckDBPyConnection) -> int:
            row = db.execute(_SQL_NEXT_SESSION, [run_id]).fetchone()
            index = int(row[0]) if row else 0
            db.execute(_SQL_START_SESSION, [run_id, index, _naive_utc(self._clock())])
            return index

        index: int = self._transaction(work)
        return index

    def end_session(self, run_id: str, index: int, values: Mapping[str, Any]) -> None:
        if set(values) != set(SESSION_VALUE_FIELDS):
            raise PartitionEvaluationError("session values must name every session field")
        params = [
            _naive_utc(self._clock()),
            *(values[name] for name in SESSION_VALUE_FIELDS),
            run_id,
            index,
        ]
        self._transaction(lambda db: db.execute(_SQL_END_SESSION, params))

    def sessions(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._db().execute(_SQL_SESSIONS, [run_id]).fetchall()
        return [dict(zip(_SESSION_COLUMNS, row, strict=True)) for row in rows]
