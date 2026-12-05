"""DuckDB persistence of serialized analysis results (``docs/DECISIONS.md`` D28).

Each :class:`~secondlook.analysis.CompleteAnalysis` or
:class:`~secondlook.analysis.CannotAnalyze` is stored as one row keyed by its
``analysis_id``. The canonical JSON of the full result is authoritative; the
other columns are query aids derived from it and checked against it on every
write and read. Nothing is repaired silently.

Saving is idempotent: an existing row whose comparison payload (the result
without timing fields, see :data:`TIMING_FIELDS`) equals the new one is
returned unchanged; a different payload under the same ID is an identity
collision and raises :class:`StorageError`. Rows are never overwritten.

Persistence says nothing about correctness: a stored result is not calibrated,
and agreement between stored samples is not factual correctness. Automatic
reuse of stored results in place of a new analysis is not implemented.

All SQL is constant text with ``?`` parameters; no SQL is built from data.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import duckdb

from secondlook.analysis import (
    AnalysisError,
    AnalysisResult,
    CannotAnalyze,
    CompleteAnalysis,
    compute_analysis_id,
)

__all__ = [
    "DEFAULT_DATABASE_PATH",
    "MAX_LIST_LIMIT",
    "STORAGE_SCHEMA_VERSION",
    "TIMING_FIELDS",
    "AnalysisStore",
    "StorageConfig",
    "StorageError",
    "StoredAnalysis",
    "canonical_json",
    "comparison_payload",
]

STORAGE_SCHEMA_VERSION: Final = 1
DEFAULT_DATABASE_PATH: Final = Path("artifacts") / "secondlook.duckdb"
MAX_LIST_LIMIT: Final = 1000

# Exact JSON paths removed before comparing two results with the same analysis_id.
# These are wall-clock measurements that legitimately differ between identical runs.
TIMING_FIELDS: Final[tuple[tuple[str, ...], ...]] = (
    ("timings",),
    ("primary", "generation_seconds"),
    ("primary", "token_statistics_seconds"),
    ("samples", "generation_seconds"),
    ("nli", "scoring_seconds"),
)

_ANALYSIS_ID = re.compile(r"[0-9a-f]{64}")
_METADATA_TABLE = "secondlook_metadata"
_RESULTS_TABLE = "analysis_results"
_SCHEMA_VERSION_KEY = "storage_schema_version"

# (column name, DuckDB type as reported by duckdb_columns()), in table order.
_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("analysis_id", "VARCHAR"),
    ("result_status", "VARCHAR"),
    ("question", "VARCHAR"),
    ("result_schema_version", "VARCHAR"),
    ("analysis_pipeline_version", "VARCHAR"),
    ("prompt_version", "VARCHAR"),
    ("generation_model_id", "VARCHAR"),
    ("generation_model_revision", "VARCHAR"),
    ("nli_model_id", "VARCHAR"),
    ("nli_model_revision", "VARCHAR"),
    ("sampling_seed", "BIGINT"),
    ("equivalence_rule_version", "VARCHAR"),
    ("clustering_algorithm_version", "VARCHAR"),
    ("sample_semantic_entropy", "DOUBLE"),
    ("dominant_cluster_share", "DOUBLE"),
    ("cluster_count", "INTEGER"),
    ("failed_stage", "VARCHAR"),
    ("failure_reason_code", "VARCHAR"),
    ("created_at", "TIMESTAMP"),
    ("canonical_result_json", "VARCHAR"),
    ("canonical_config_json", "VARCHAR"),
    ("execution_fingerprint_json", "VARCHAR"),
)
_COLUMN_NAMES: Final = tuple(name for name, _ in _COLUMNS)
_INDEX_COLUMNS: Final = tuple(
    name
    for name in _COLUMN_NAMES
    if name
    not in {
        "created_at",
        "canonical_result_json",
        "canonical_config_json",
        "execution_fingerprint_json",
    }
)

# JSON is stored as VARCHAR so the exact canonical text is kept byte for byte.
# created_at is a UTC timestamp without time zone.
_SCHEMA_STATEMENTS: list[str] = [
    """
    CREATE TABLE secondlook_metadata (
        key VARCHAR PRIMARY KEY,
        value VARCHAR NOT NULL
    )
    """,
    """
    CREATE TABLE analysis_results (
        analysis_id VARCHAR PRIMARY KEY CHECK (regexp_full_match(analysis_id, '[0-9a-f]{64}')),
        result_status VARCHAR NOT NULL CHECK (result_status IN ('complete', 'cant_tell')),
        question VARCHAR NOT NULL,
        result_schema_version VARCHAR NOT NULL,
        analysis_pipeline_version VARCHAR NOT NULL,
        prompt_version VARCHAR NOT NULL,
        generation_model_id VARCHAR NOT NULL,
        generation_model_revision VARCHAR NOT NULL,
        nli_model_id VARCHAR NOT NULL,
        nli_model_revision VARCHAR NOT NULL,
        sampling_seed BIGINT NOT NULL,
        equivalence_rule_version VARCHAR NOT NULL,
        clustering_algorithm_version VARCHAR NOT NULL,
        sample_semantic_entropy DOUBLE,
        dominant_cluster_share DOUBLE,
        cluster_count INTEGER,
        failed_stage VARCHAR,
        failure_reason_code VARCHAR,
        created_at TIMESTAMP NOT NULL,
        canonical_result_json VARCHAR NOT NULL,
        canonical_config_json VARCHAR NOT NULL,
        execution_fingerprint_json VARCHAR NOT NULL,
        CHECK (
            (result_status = 'complete'
                AND sample_semantic_entropy IS NOT NULL
                AND dominant_cluster_share IS NOT NULL
                AND cluster_count IS NOT NULL
                AND failed_stage IS NULL
                AND failure_reason_code IS NULL)
            OR (result_status = 'cant_tell'
                AND sample_semantic_entropy IS NULL
                AND dominant_cluster_share IS NULL
                AND cluster_count IS NULL
                AND failed_stage IS NOT NULL
                AND failure_reason_code IS NOT NULL)
        )
    )
    """,
    "CREATE INDEX analysis_results_created_at ON analysis_results (created_at)",
    "INSERT INTO secondlook_metadata (key, value) VALUES ('storage_schema_version', ?)",
]

_SELECT_COLUMNS = ", ".join(_COLUMN_NAMES)
_SQL_INSERT = (
    f"INSERT INTO analysis_results ({_SELECT_COLUMNS}) "
    f"VALUES ({', '.join('?' for _ in _COLUMN_NAMES)})"
)
_SQL_GET = f"SELECT {_SELECT_COLUMNS} FROM analysis_results WHERE analysis_id = ?"
_SQL_EXISTS = "SELECT count(*) FROM analysis_results WHERE analysis_id = ?"
_SQL_RECENT = (
    f"SELECT {_SELECT_COLUMNS} FROM analysis_results "
    "ORDER BY created_at DESC, analysis_id ASC LIMIT ?"
)
_SQL_TABLES = (
    "SELECT table_name FROM duckdb_tables() "
    "WHERE database_name = current_database() AND schema_name = 'main' ORDER BY table_name"
)
_SQL_SCHEMA_VERSION = "SELECT value FROM secondlook_metadata WHERE key = 'storage_schema_version'"
_SQL_RESULT_COLUMNS = (
    "SELECT column_name, data_type FROM duckdb_columns() "
    "WHERE database_name = current_database() AND schema_name = 'main' "
    "AND table_name = 'analysis_results' ORDER BY column_index"
)

# Extensions are never installed or loaded, so opening a store cannot download anything.
_CONNECTION_CONFIG: Final = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
}


class StorageError(Exception):
    """A result could not be stored or read safely; nothing was changed."""


# --- canonical JSON -----------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    """Sorted keys, compact separators, UTF-8 text; NaN, infinity and non-JSON types rejected."""
    _ensure_json_value(value, "value")
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        text.encode("utf-8")
    except (TypeError, ValueError) as exc:  # UnicodeEncodeError is a ValueError
        raise StorageError(f"value is not canonical JSON: {type(exc).__name__}") from exc
    return text


def _ensure_json_value(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise StorageError(f"{path}: non-string key")
            _ensure_json_value(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _ensure_json_value(item, f"{path}[{i}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise StorageError(f"{path}: non-finite number")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise StorageError(f"{path}: {type(value).__name__} is not a JSON value")


def comparison_payload(result_dict: dict[str, Any]) -> dict[str, Any]:
    """The serialized result without the :data:`TIMING_FIELDS`; used for idempotency."""
    payload = copy.deepcopy(result_dict)
    for path in TIMING_FIELDS:
        parent: Any = payload
        for key in path[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    return payload


# --- index columns --------------------------------------------------------------------------


def _get(data: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            raise StorageError(f"serialized result has no {'.'.join(path)}")
        data = data[key]
    return data


def _index_columns(data: dict[str, Any]) -> dict[str, Any]:
    """Query columns derived only from the serialized result."""
    status = _get(data, "status")
    complete = status == "complete"
    if status not in ("complete", "cant_tell"):
        raise StorageError(f"unknown result status {status!r}")
    features = _get(data, "clustering", "features") if complete else None
    columns = {
        "analysis_id": _get(data, "analysis_id"),
        "result_status": status,
        "question": _get(data, "question"),
        "result_schema_version": _get(data, "schema_version"),
        "analysis_pipeline_version": _get(
            data, "execution_fingerprint", "analysis_pipeline_version"
        ),
        "prompt_version": _get(data, "config", "primary", "prompt", "prompt_version"),
        "generation_model_id": _get(data, "config", "primary", "model_name"),
        "generation_model_revision": _get(data, "config", "primary", "revision"),
        "nli_model_id": _get(data, "config", "nli", "model_id"),
        "nli_model_revision": _get(data, "config", "nli", "revision"),
        "sampling_seed": _get(data, "config", "sampling", "seed"),
        "equivalence_rule_version": _get(data, "config", "equivalence_rule_version"),
        "clustering_algorithm_version": _get(data, "config", "clustering_algorithm_version"),
        "sample_semantic_entropy": (
            None if features is None else _get(features, "sample_semantic_entropy")
        ),
        "dominant_cluster_share": (
            None if features is None else _get(features, "dominant_cluster_share")
        ),
        "cluster_count": None if features is None else _get(features, "cluster_count"),
        "failed_stage": None if complete else _get(data, "failed_stage"),
        "failure_reason_code": None if complete else _get(data, "reason_code"),
    }
    if not isinstance(columns["analysis_id"], str) or not _ANALYSIS_ID.fullmatch(
        columns["analysis_id"]
    ):
        raise StorageError("analysis_id must be 64 lowercase hex characters")
    if not isinstance(columns["question"], str):
        raise StorageError("question must be a string")
    if complete and _get(data, "prompt", "prompt_version") != columns["prompt_version"]:
        raise StorageError("prompt version differs between the prompt and the configuration")
    return columns


def _object_columns(result: AnalysisResult) -> dict[str, Any]:
    """The same columns read from the Python result object, to cross-check serialization."""
    config = result.config
    if isinstance(result, CompleteAnalysis):
        features = result.clustering.features
        failed_stage, reason_code = None, None
    else:
        features = None
        failed_stage, reason_code = result.failed_stage, result.reason_code
    return {
        "analysis_id": result.analysis_id,
        "result_status": result.status,
        "question": result.question,
        "result_schema_version": result.schema_version,
        "analysis_pipeline_version": result.fingerprint.analysis_pipeline_version,
        "prompt_version": config.primary.prompt.prompt_version,
        "generation_model_id": config.primary.model_name,
        "generation_model_revision": config.primary.revision,
        "nli_model_id": config.nli.model_id,
        "nli_model_revision": config.nli.revision,
        "sampling_seed": config.sampling.seed,
        "equivalence_rule_version": config.equivalence_rule_version,
        "clustering_algorithm_version": config.clustering_algorithm_version,
        "sample_semantic_entropy": None if features is None else features.sample_semantic_entropy,
        "dominant_cluster_share": None if features is None else features.dominant_cluster_share,
        "cluster_count": None if features is None else features.cluster_count,
        "failed_stage": failed_stage,
        "failure_reason_code": reason_code,
    }


def _same(a: Any, b: Any) -> bool:
    """Equality that also distinguishes bool from int (True == 1 in Python)."""
    return type(a) is type(b) and a == b


# --- records -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Where the database lives and which storage schema this code expects.

    ``database_path`` is used as given; the default is relative to the current
    working directory. Its parent directory must already exist.
    """

    database_path: Path = DEFAULT_DATABASE_PATH
    read_only: bool = False
    schema_version: int = STORAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.database_path, (str, os.PathLike)):
            raise StorageError("database_path must be a path")
        object.__setattr__(self, "database_path", Path(self.database_path))
        if not isinstance(self.read_only, bool):
            raise StorageError("read_only must be a bool")
        if self.schema_version != STORAGE_SCHEMA_VERSION or isinstance(self.schema_version, bool):
            raise StorageError(
                f"this code supports storage schema version {STORAGE_SCHEMA_VERSION} only"
            )


@dataclass(frozen=True, slots=True)
class StoredAnalysis:
    """One stored row. ``canonical_result_json`` is authoritative; the rest are query aids."""

    analysis_id: str
    result_status: str
    question: str
    result_schema_version: str
    analysis_pipeline_version: str
    prompt_version: str
    generation_model_id: str
    generation_model_revision: str
    nli_model_id: str
    nli_model_revision: str
    sampling_seed: int
    equivalence_rule_version: str
    clustering_algorithm_version: str
    sample_semantic_entropy: float | None
    dominant_cluster_share: float | None
    cluster_count: int | None
    failed_stage: str | None
    failure_reason_code: str | None
    created_at: datetime = field(compare=True)
    canonical_result_json: str = field(repr=False)
    canonical_config_json: str = field(repr=False)
    execution_fingerprint_json: str = field(repr=False)

    @property
    def is_complete(self) -> bool:
        return self.result_status == "complete"

    @property
    def result(self) -> dict[str, Any]:
        """A fresh JSON-safe copy of the complete serialized result."""
        value: dict[str, Any] = json.loads(self.canonical_result_json)
        return value

    @property
    def config(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.canonical_config_json)
        return value

    @property
    def execution_fingerprint(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.execution_fingerprint_json)
        return value


def _stored_from_row(row: Sequence[Any]) -> StoredAnalysis:
    """Build a record from a database row, re-checking every column against the JSON."""
    values = dict(zip(_COLUMN_NAMES, row, strict=True))
    try:
        data = json.loads(values["canonical_result_json"])
    except (TypeError, ValueError) as exc:
        raise StorageError("stored result JSON is unreadable") from exc
    if not isinstance(data, dict) or canonical_json(data) != values["canonical_result_json"]:
        raise StorageError("stored result JSON is not canonical")
    expected = _index_columns(data)
    for name in _INDEX_COLUMNS:
        if not _same(values[name], expected[name]):
            raise StorageError(f"stored column {name} disagrees with the stored result")
    if values["canonical_config_json"] != canonical_json(data["config"]):
        raise StorageError("stored config JSON disagrees with the stored result")
    if values["execution_fingerprint_json"] != canonical_json(data["execution_fingerprint"]):
        raise StorageError("stored fingerprint JSON disagrees with the stored result")
    created = values["created_at"]
    if not isinstance(created, datetime) or created.tzinfo is not None:
        raise StorageError("stored created_at is not a UTC timestamp")
    values["created_at"] = created.replace(tzinfo=UTC)
    return StoredAnalysis(**values)


def _utc_now() -> datetime:
    return datetime.now(UTC)


# --- store ----------------------------------------------------------------------------------------


class AnalysisStore:
    """A DuckDB file holding analysis results. Use :meth:`open`; close it when done."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        config: StorageConfig,
        clock: Callable[[], datetime],
    ) -> None:
        self._connection: duckdb.DuckDBPyConnection | None = connection
        self._config = config
        self._clock = clock

    @classmethod
    def open(
        cls, config: StorageConfig, *, clock: Callable[[], datetime] = _utc_now
    ) -> AnalysisStore:
        """Open (and, unless read-only, initialize) the database at ``config.database_path``."""
        if not isinstance(config, StorageConfig):
            raise StorageError("config must be a StorageConfig")
        path = config.database_path
        if config.read_only and not path.is_file():
            raise StorageError("a read-only store needs an existing database file")
        if not path.parent.is_dir():
            raise StorageError("the database directory does not exist")
        try:
            connection = duckdb.connect(
                str(path), read_only=config.read_only, config=dict(_CONNECTION_CONFIG)
            )
        except duckdb.Error as exc:
            raise StorageError(f"could not open the database: {type(exc).__name__}") from exc
        store = cls(connection, config, clock)
        try:
            store._initialize()
        except BaseException:
            store.close()
            raise
        return store

    @property
    def config(self) -> StorageConfig:
        return self._config

    @property
    def closed(self) -> bool:
        return self._connection is None

    def close(self) -> None:
        if self._connection is not None:
            connection, self._connection = self._connection, None
            connection.close()

    def __enter__(self) -> AnalysisStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _db(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise StorageError("the store is closed")
        return self._connection

    def _transaction(self, work: Callable[[duckdb.DuckDBPyConnection], Any]) -> Any:
        """Run ``work`` in one transaction; roll back on any failure."""
        db = self._db()
        try:
            db.begin()
        except duckdb.Error as exc:
            raise StorageError(f"could not start a transaction: {type(exc).__name__}") from exc
        try:
            value = work(db)
            db.commit()
        except BaseException as exc:
            with contextlib.suppress(duckdb.Error):
                db.rollback()
            if isinstance(exc, duckdb.Error):
                raise StorageError(f"database error: {type(exc).__name__}: {exc}") from exc
            raise
        return value

    # --- schema ---

    def _initialize(self) -> None:
        def work(db: duckdb.DuckDBPyConnection) -> None:
            tables = [row[0] for row in db.execute(_SQL_TABLES).fetchall()]
            if not tables:
                if self._config.read_only:
                    raise StorageError("the database has not been initialized")
                for statement in _SCHEMA_STATEMENTS:
                    if "?" in statement:
                        db.execute(statement, [str(STORAGE_SCHEMA_VERSION)])
                    else:
                        db.execute(statement)
                tables = [row[0] for row in db.execute(_SQL_TABLES).fetchall()]
            if _METADATA_TABLE not in tables:
                raise StorageError("the database is not a SecondLook analysis store")
            rows = db.execute(_SQL_SCHEMA_VERSION).fetchall()
            if len(rows) != 1 or not str(rows[0][0]).isdigit():
                raise StorageError("the storage schema version is missing or malformed")
            version = int(rows[0][0])
            if version > STORAGE_SCHEMA_VERSION:
                raise StorageError(
                    f"storage schema version {version} is newer than the supported "
                    f"{STORAGE_SCHEMA_VERSION}; upgrade the code"
                )
            if version < STORAGE_SCHEMA_VERSION:
                raise StorageError(
                    f"storage schema version {version} needs a migration, and none exists"
                )
            columns = tuple(
                (str(name), str(kind)) for name, kind in db.execute(_SQL_RESULT_COLUMNS).fetchall()
            )
            if _RESULTS_TABLE not in tables or columns != _COLUMNS:
                raise StorageError("the analysis_results table does not match the schema")

        self._transaction(work)

    # --- writes ---

    def save(self, result: AnalysisResult) -> StoredAnalysis:
        """Insert ``result``, or return the identical stored record; never overwrite."""
        if self._config.read_only:
            raise StorageError("the store is read-only")
        if not isinstance(result, (CompleteAnalysis, CannotAnalyze)):
            raise StorageError("only CompleteAnalysis or CannotAnalyze results can be stored")
        if result.analysis_id is None or result.question is None:
            raise StorageError(
                "a result without an analysis_id (an invalid question) cannot be stored"
            )
        try:
            recomputed = compute_analysis_id(result.config, result.question, result.fingerprint)
            data = result.to_dict()
        except (AnalysisError, ValueError, TypeError) as exc:
            raise StorageError(f"the result cannot be serialized: {type(exc).__name__}") from exc
        canonical = canonical_json(data)
        data = json.loads(canonical)
        columns = _index_columns(data)
        if columns["analysis_id"] != recomputed:
            raise StorageError("analysis_id does not match the result's question and configuration")
        object_columns = _object_columns(result)
        for name in _INDEX_COLUMNS:
            if not _same(columns[name], object_columns[name]):
                raise StorageError(f"serialized {name} disagrees with the result object")
        row = {
            **columns,
            "created_at": self._created_at(),
            "canonical_result_json": canonical,
            "canonical_config_json": canonical_json(data["config"]),
            "execution_fingerprint_json": canonical_json(data["execution_fingerprint"]),
        }
        new_comparison = canonical_json(comparison_payload(data))

        def work(db: duckdb.DuckDBPyConnection) -> StoredAnalysis:
            existing = db.execute(_SQL_GET, [row["analysis_id"]]).fetchall()
            if existing:
                stored = _stored_from_row(existing[0])
                if canonical_json(comparison_payload(stored.result)) != new_comparison:
                    raise StorageError(
                        f"identity collision: analysis {row['analysis_id']} is already stored "
                        "with different content; the stored row was not changed"
                    )
                return stored
            db.execute(_SQL_INSERT, [row[name] for name in _COLUMN_NAMES])
            inserted = db.execute(_SQL_GET, [row["analysis_id"]]).fetchall()
            if len(inserted) != 1:
                raise StorageError("the inserted row could not be read back")
            stored = _stored_from_row(inserted[0])
            if stored.canonical_result_json != canonical:
                raise StorageError("the stored result differs from the saved result")
            return stored

        saved: StoredAnalysis = self._transaction(work)
        return saved

    def _created_at(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise StorageError("the clock must return a timezone-aware datetime")
        return value.astimezone(UTC).replace(tzinfo=None)

    # --- reads ---

    def get(self, analysis_id: str) -> StoredAnalysis | None:
        _check_id(analysis_id)

        def work(db: duckdb.DuckDBPyConnection) -> StoredAnalysis | None:
            rows = db.execute(_SQL_GET, [analysis_id]).fetchall()
            return _stored_from_row(rows[0]) if rows else None

        found: StoredAnalysis | None = self._transaction(work)
        return found

    def exists(self, analysis_id: str) -> bool:
        _check_id(analysis_id)

        def work(db: duckdb.DuckDBPyConnection) -> bool:
            row = db.execute(_SQL_EXISTS, [analysis_id]).fetchone()
            return row is not None and int(row[0]) == 1

        found: bool = self._transaction(work)
        return found

    def list_recent(self, limit: int = 20) -> list[StoredAnalysis]:
        """Newest first by ``created_at``; ties ordered by ``analysis_id`` ascending."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise StorageError("limit must be an integer")
        if not 1 <= limit <= MAX_LIST_LIMIT:
            raise StorageError(f"limit must be between 1 and {MAX_LIST_LIMIT}")

        def work(db: duckdb.DuckDBPyConnection) -> list[StoredAnalysis]:
            return [_stored_from_row(row) for row in db.execute(_SQL_RECENT, [limit]).fetchall()]

        recent: list[StoredAnalysis] = self._transaction(work)
        return recent

    def count(self) -> int:
        def work(db: duckdb.DuckDBPyConnection) -> int:
            row = db.execute("SELECT count(*) FROM analysis_results").fetchone()
            return 0 if row is None else int(row[0])

        total: int = self._transaction(work)
        return total


def _check_id(analysis_id: object) -> None:
    if not isinstance(analysis_id, str) or not _ANALYSIS_ID.fullmatch(analysis_id):
        raise StorageError("analysis_id must be 64 lowercase hex characters")
