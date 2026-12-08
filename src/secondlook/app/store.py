"""Local history of saved application results (``docs/API_CONTRACT.md`` section 8).

A DuckDB file of its own, never an experiment store. It holds only curated application results
(``secondlook.app_result.v1``) as canonical JSON with their SHA-256, one row per saved analysis.

- An existing file is first inspected read-only and refused unless it holds exactly this
  store's tables at this schema version, so an experiment, training, calibration or final-test
  database is never written. Paths inside experiment output directories are refused outright.
- Every statement is constant SQL with parameters. Rows are never replaced: each save inserts a
  new random record ID. Saving and pruning to the newest ``retention_limit`` rows happen in one
  transaction.
- Every row read back is re-hashed and passed to ``validate`` (the API schema) before use.
- One connection, used under one lock that is independent of the GPU-analysis lock.
- ``delete_all`` deletes every row and checkpoints the file. That is not secure erasure.

Questions are stored as plain text without encryption.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Final

import duckdb

STORE_SCHEMA_VERSION: Final = "secondlook.app_store.v1"
DEFAULT_RETENTION_LIMIT: Final = 200
MAX_RETENTION_LIMIT: Final = 10_000
EXPERIMENT_OUTPUT_DIRS: Final = (
    PurePosixPath("artifacts/evaluation"),
    PurePosixPath("artifacts/calibration"),
    PurePosixPath("artifacts/combiner"),
    PurePosixPath("artifacts/final_test"),
    PurePosixPath("artifacts/feasibility"),
    PurePosixPath("artifacts/dataset_inspection"),
    PurePosixPath("data"),
)

_TABLES: Final = ("app_history", "app_store_metadata")
_CONNECTION_CONFIG: Final = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "enable_external_access": False,
}
_SQL_TABLES: Final = (
    "SELECT table_name FROM duckdb_tables() "
    "WHERE database_name = current_database() ORDER BY table_name"
)
_SQL_CREATE: Final = (
    "CREATE TABLE app_store_metadata (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)",
    "CREATE TABLE app_history ("
    " record_id VARCHAR PRIMARY KEY,"
    " seq BIGINT NOT NULL UNIQUE,"
    " created_at VARCHAR NOT NULL,"
    " schema_version VARCHAR NOT NULL,"
    " result_sha256 VARCHAR NOT NULL,"
    " result_json VARCHAR NOT NULL)",
)
_SQL_SET_VERSION: Final = (
    "INSERT INTO app_store_metadata (key, value) VALUES ('store_schema_version', ?)"
)
_SQL_GET_VERSION: Final = "SELECT value FROM app_store_metadata WHERE key = 'store_schema_version'"
_SQL_NEXT_SEQ: Final = "SELECT COALESCE(MAX(seq), 0) + 1 FROM app_history"
_SQL_INSERT: Final = (
    "INSERT INTO app_history"
    " (record_id, seq, created_at, schema_version, result_sha256, result_json)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)
_SQL_PRUNE: Final = (
    "DELETE FROM app_history WHERE seq NOT IN"
    " (SELECT seq FROM app_history ORDER BY seq DESC LIMIT ?)"
)
_SQL_GET: Final = "SELECT result_sha256, result_json FROM app_history WHERE record_id = ?"
_SQL_LIST: Final = "SELECT result_sha256, result_json FROM app_history ORDER BY seq DESC LIMIT ?"
_SQL_DELETE: Final = "DELETE FROM app_history WHERE record_id = ? RETURNING record_id"
_SQL_DELETE_ALL: Final = "DELETE FROM app_history RETURNING record_id"
_SQL_COUNT: Final = "SELECT COUNT(*) FROM app_history"


class AppStoreError(Exception):
    """The history database is unsuitable, closed or holds a row that fails its checks."""


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise AppStoreError("the result is not canonical JSON") from exc


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def check_location(path: Path, project_root: Path) -> Path:
    """The resolved database path, refused inside an experiment output directory."""
    resolved = path.resolve()
    root = project_root.resolve()
    for directory in EXPERIMENT_OUTPUT_DIRS:
        if _inside(resolved, root / directory):
            raise AppStoreError("the history database may not be inside experiment outputs")
    if resolved.suffix != ".duckdb":
        raise AppStoreError("the history database must be a .duckdb file")
    return resolved


class AppHistoryStore:
    """Saved application results. Use :meth:`open`; call :meth:`close` when done."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        *,
        retention_limit: int,
        validate: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    ) -> None:
        self._connection: duckdb.DuckDBPyConnection | None = connection
        self._retention_limit = retention_limit
        self._validate = validate
        self._lock = threading.Lock()

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        project_root: Path,
        validate: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        retention_limit: int = DEFAULT_RETENTION_LIMIT,
    ) -> AppHistoryStore:
        if type(retention_limit) is not int or not 1 <= retention_limit <= MAX_RETENTION_LIMIT:
            raise AppStoreError(f"retention_limit must be between 1 and {MAX_RETENTION_LIMIT}")
        resolved = check_location(path, project_root)
        if resolved.exists():
            cls._inspect_existing(resolved)
        else:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        try:
            connection = duckdb.connect(str(resolved), config=dict(_CONNECTION_CONFIG))
        except duckdb.Error as exc:
            name = type(exc).__name__
            raise AppStoreError(f"could not open the history database: {name}") from exc
        store = cls(connection, retention_limit=retention_limit, validate=validate)
        try:
            store._initialize()
        except BaseException:
            store.close()
            raise
        return store

    @staticmethod
    def _inspect_existing(path: Path) -> None:
        """Refuse, without writing, any existing file that is not this store."""
        if not path.is_file():
            raise AppStoreError("the history database path is not a file")
        try:
            connection = duckdb.connect(str(path), read_only=True, config=dict(_CONNECTION_CONFIG))
        except duckdb.Error as exc:
            raise AppStoreError("the existing file is not a readable DuckDB database") from exc
        try:
            tables = tuple(row[0] for row in connection.execute(_SQL_TABLES).fetchall())
            if tables == ():
                return
            if tables != _TABLES:
                raise AppStoreError("the existing database is not a SecondLook history store")
            version = connection.execute(_SQL_GET_VERSION).fetchone()
            if version is None or version[0] != STORE_SCHEMA_VERSION:
                raise AppStoreError("the history store has an unsupported schema version")
        finally:
            connection.close()

    def _db(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise AppStoreError("the history store is closed")
        return self._connection

    def _transaction(self, work: Callable[[duckdb.DuckDBPyConnection], Any]) -> Any:
        with self._lock:
            db = self._db()
            db.execute("BEGIN TRANSACTION")
            try:
                value = work(db)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            return value

    def _initialize(self) -> None:
        def work(db: duckdb.DuckDBPyConnection) -> None:
            tables = tuple(row[0] for row in db.execute(_SQL_TABLES).fetchall())
            if tables == ():
                for statement in _SQL_CREATE:
                    db.execute(statement)
                db.execute(_SQL_SET_VERSION, [STORE_SCHEMA_VERSION])
                return
            version = db.execute(_SQL_GET_VERSION).fetchone()
            if tables != _TABLES or version is None or version[0] != STORE_SCHEMA_VERSION:
                raise AppStoreError("the database is not a SecondLook history store")

        self._transaction(work)

    @property
    def retention_limit(self) -> int:
        return self._retention_limit

    @property
    def closed(self) -> bool:
        return self._connection is None

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> AppHistoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _checked(self, digest: str, text: str) -> dict[str, Any]:
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
            raise AppStoreError("a stored result does not match its hash")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AppStoreError("a stored result is not JSON") from exc
        if not isinstance(data, dict) or canonical_json(data) != text:
            raise AppStoreError("a stored result is not canonical")
        try:
            validated = dict(self._validate(data))
        except ValueError as exc:
            raise AppStoreError("a stored result fails the application schema") from exc
        if canonical_json(validated) != text:
            raise AppStoreError("a stored result changed under validation")
        return validated

    def save(self, result: Mapping[str, Any]) -> None:
        """Insert one validated result that carries its own ``record_id``; prune the oldest."""
        data = dict(self._validate(result))
        record_id = data.get("record_id")
        if not isinstance(record_id, str) or data.get("saved") is not True:
            raise AppStoreError("only a result marked as saved, with a record ID, can be stored")
        text = canonical_json(data)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

        def work(db: duckdb.DuckDBPyConnection) -> None:
            row = db.execute(_SQL_NEXT_SEQ).fetchone()
            seq = int(row[0]) if row is not None else 1
            db.execute(
                _SQL_INSERT,
                [record_id, seq, data["created_at"], data["schema_version"], digest, text],
            )
            db.execute(_SQL_PRUNE, [self._retention_limit])

        try:
            self._transaction(work)
        except duckdb.Error as exc:
            raise AppStoreError(f"the result could not be saved: {type(exc).__name__}") from exc

    def get(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db().execute(_SQL_GET, [record_id]).fetchone()
        return None if row is None else self._checked(row[0], row[1])

    def recent(self, limit: int) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= self._retention_limit:
            raise AppStoreError("limit is outside the retention limit")
        with self._lock:
            rows = self._db().execute(_SQL_LIST, [limit]).fetchall()
        return [self._checked(digest, text) for digest, text in rows]

    def delete(self, record_id: str) -> bool:
        def work(db: duckdb.DuckDBPyConnection) -> bool:
            return bool(db.execute(_SQL_DELETE, [record_id]).fetchall())

        deleted: bool = self._transaction(work)
        return deleted

    def delete_all(self) -> int:
        """Delete every row, then checkpoint. Deleted text may remain in free disk blocks."""

        def work(db: duckdb.DuckDBPyConnection) -> int:
            return len(db.execute(_SQL_DELETE_ALL).fetchall())

        count: int = self._transaction(work)
        with self._lock:
            self._db().execute("CHECKPOINT")
        return count

    def count(self) -> int:
        with self._lock:
            row = self._db().execute(_SQL_COUNT).fetchone()
        return 0 if row is None else int(row[0])
