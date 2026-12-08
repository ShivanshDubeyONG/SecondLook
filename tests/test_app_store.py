"""Tests for secondlook.app.store with SYNTHETIC application results in temporary files."""

from __future__ import annotations

import hashlib
import inspect
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import duckdb
import pytest

import app_fixtures as af
from secondlook import live_risk as lr
from secondlook.app import store as store_module
from secondlook.app.result import build_app_result, utc_timestamp
from secondlook.app.server import _validate_stored
from secondlook.app.store import AppHistoryStore, AppStoreError, canonical_json


@pytest.fixture(scope="module")
def base_result() -> dict[str, Any]:
    analysis = af.analyzer().analyze("Which planet is closest to the Sun?").to_dict()
    artifacts = af.real_artifacts()
    risk = lr.score_analysis(artifacts, analysis)
    result = build_app_result(
        analysis,
        risk,
        risk_failed=False,
        artifacts=artifacts,
        record_id="0" * 32,
        created_at=utc_timestamp(),
    )
    data: dict[str, Any] = result.model_dump(mode="json")
    return data


def saved(base: dict[str, Any], record_id: str | None = None) -> dict[str, Any]:
    return {**base, "record_id": record_id or uuid.uuid4().hex, "saved": True}


def open_store(path: Path, limit: int = 200) -> AppHistoryStore:
    return AppHistoryStore.open(
        path, project_root=af.ROOT, validate=_validate_stored, retention_limit=limit
    )


def test_save_get_and_newest_first(tmp_path: Path, base_result: dict[str, Any]) -> None:
    first, second = saved(base_result), saved(base_result)
    with open_store(tmp_path / "h.duckdb") as store:
        store.save(first)
        store.save(second)
        assert store.get(first["record_id"]) == first
        assert [r["record_id"] for r in store.recent(10)] == [
            second["record_id"],
            first["record_id"],
        ]
        assert store.get("f" * 32) is None
        assert store.count() == 2


def test_reopening_keeps_records(tmp_path: Path, base_result: dict[str, Any]) -> None:
    record = saved(base_result)
    with open_store(tmp_path / "h.duckdb") as store:
        store.save(record)
    with open_store(tmp_path / "h.duckdb") as store:
        assert store.get(record["record_id"]) == record


def test_retention_keeps_the_newest(tmp_path: Path, base_result: dict[str, Any]) -> None:
    records = [saved(base_result) for _ in range(5)]
    with open_store(tmp_path / "h.duckdb", limit=3) as store:
        for record in records:
            store.save(record)
        assert store.count() == 3
        assert [r["record_id"] for r in store.recent(3)] == [
            r["record_id"] for r in reversed(records[2:])
        ]
        assert store.get(records[0]["record_id"]) is None
        with pytest.raises(AppStoreError):
            store.recent(4)


def test_rows_are_never_replaced(tmp_path: Path, base_result: dict[str, Any]) -> None:
    record = saved(base_result)
    with open_store(tmp_path / "h.duckdb") as store:
        store.save(record)
        with pytest.raises(AppStoreError):
            store.save({**record, "created_at": "2000-01-01T00:00:00.000Z"})
        assert store.get(record["record_id"]) == record
        assert store.count() == 1


def test_only_saved_valid_results_are_stored(tmp_path: Path, base_result: dict[str, Any]) -> None:
    with open_store(tmp_path / "h.duckdb") as store:
        with pytest.raises(AppStoreError):
            store.save({**base_result, "record_id": None, "saved": False})
        with pytest.raises(ValueError):
            store.save({**saved(base_result), "state": {"risk_state": "safe", "ui_label": "x"}})
        assert store.count() == 0


def test_delete_and_delete_all(tmp_path: Path, base_result: dict[str, Any]) -> None:
    records = [saved(base_result) for _ in range(3)]
    with open_store(tmp_path / "h.duckdb") as store:
        for record in records:
            store.save(record)
        assert store.delete(records[0]["record_id"]) is True
        assert store.delete(records[0]["record_id"]) is False
        assert store.delete_all() == 2
        assert store.count() == 0
        assert store.delete_all() == 0
        store.save(saved(base_result))
        assert store.count() == 1


@pytest.mark.parametrize("corruption", ["text", "schema"])
def test_rows_are_rehashed_and_revalidated_on_read(
    tmp_path: Path, base_result: dict[str, Any], corruption: str
) -> None:
    path = tmp_path / "h.duckdb"
    record = saved(base_result)
    with open_store(path) as store:
        store.save(record)
    changed = {**record, "question": "edited outside the application"}
    if corruption == "schema":
        changed["state"] = {"risk_state": "verified", "ui_label": "Verified"}
    text = canonical_json(changed)
    digest = hashlib.sha256(text.encode()).hexdigest() if corruption == "schema" else "0" * 64
    connection = duckdb.connect(str(path))
    connection.execute("UPDATE app_history SET result_json = ?, result_sha256 = ?", [text, digest])
    connection.close()
    with open_store(path) as store:
        with pytest.raises(AppStoreError):
            store.get(record["record_id"])
        with pytest.raises(AppStoreError):
            store.recent(1)


def test_an_existing_foreign_database_is_refused_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "experiment.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE analyses (analysis_id VARCHAR, result VARCHAR)")
    connection.execute("INSERT INTO analyses VALUES ('a', 'b')")
    connection.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AppStoreError, match="not a SecondLook history store"):
        open_store(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_a_store_with_another_schema_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "h.duckdb"
    open_store(path).close()
    connection = duckdb.connect(str(path))
    connection.execute("UPDATE app_store_metadata SET value = 'secondlook.app_store.v0'")
    connection.close()
    with pytest.raises(AppStoreError, match="schema version"):
        open_store(path)


@pytest.mark.parametrize(
    "relative",
    [
        "artifacts/evaluation/app.duckdb",
        "artifacts/final_test/app.duckdb",
        "artifacts/calibration/x/app.duckdb",
        "data/app.duckdb",
    ],
)
def test_experiment_output_directories_are_refused(tmp_path: Path, relative: str) -> None:
    with pytest.raises(AppStoreError, match="experiment outputs"):
        AppHistoryStore.open(tmp_path / relative, project_root=tmp_path, validate=_validate_stored)
    assert not (tmp_path / relative).exists()


def test_only_duckdb_files_and_bounded_retention(tmp_path: Path) -> None:
    with pytest.raises(AppStoreError):
        open_store(tmp_path / "history.json")
    for limit in (0, 10_001):
        with pytest.raises(AppStoreError):
            open_store(tmp_path / "h.duckdb", limit=limit)


def test_concurrent_saves_are_serialized(tmp_path: Path, base_result: dict[str, Any]) -> None:
    errors: list[BaseException] = []
    with open_store(tmp_path / "h.duckdb", limit=1000) as store:

        def worker() -> None:
            try:
                for _ in range(15):
                    store.save(saved(base_result))
                    store.recent(5)
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert store.count() == 90
        assert len({r["record_id"] for r in store.recent(90)}) == 90


def test_closed_store_refuses_use(tmp_path: Path) -> None:
    store = open_store(tmp_path / "h.duckdb")
    store.close()
    assert store.closed
    with pytest.raises(AppStoreError):
        store.count()


def test_sql_is_constant_and_never_replaces() -> None:
    source = inspect.getsource(store_module)
    statements = [
        value
        for name, value in vars(store_module).items()
        if name.startswith("_SQL") and isinstance(value, str)
    ]
    assert statements
    assert not any(re.search(r"OR\s+REPLACE|ON\s+CONFLICT", s, re.I) for s in statements)
    assert not re.search(r"execute\(\s*f[\"']", source)
    assert "INSERT OR REPLACE" not in source.upper()
