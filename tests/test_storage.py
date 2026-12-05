"""Tests for secondlook.storage using temporary DuckDB files and SYNTHETIC results.

Results come from the injected fakes in ``test_analysis``; no model is loaded,
transformers is not imported and the production database is never opened.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pytest

import secondlook.storage as storage_module
from secondlook.analysis import AnalysisResult, CompleteAnalysis, ReasonCode
from secondlook.clustering import SemanticClusteringError
from secondlook.nli import NLIError
from secondlook.sampling import SamplingConfig
from secondlook.storage import (
    DEFAULT_DATABASE_PATH,
    MAX_LIST_LIMIT,
    STORAGE_SCHEMA_VERSION,
    TIMING_FIELDS,
    AnalysisStore,
    StorageConfig,
    StorageError,
    StoredAnalysis,
    canonical_json,
    comparison_payload,
)
from test_analysis import (
    CONFIG,
    QUESTION,
    RecordingScorer,
    build,
    cant_tell,
    complete,
    make_primary,
    make_samples,
)

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_DB = ROOT / DEFAULT_DATABASE_PATH
T0 = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)


def _snapshot(path: Path) -> tuple[bool, float | None]:
    return (path.exists(), path.stat().st_mtime if path.exists() else None)


@pytest.fixture(autouse=True)
def production_database_untouched() -> Iterator[None]:
    before = _snapshot(PRODUCTION_DB), _snapshot(PRODUCTION_DB.with_suffix(".duckdb.wal"))
    yield
    after = _snapshot(PRODUCTION_DB), _snapshot(PRODUCTION_DB.with_suffix(".duckdb.wal"))
    assert before == after, "a test touched the production database"


class Clock:
    """Deterministic UTC clock: each call advances one second unless pinned."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        value = self.now
        self.now += timedelta(seconds=1)
        return value


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "analysis.duckdb"


@pytest.fixture
def store(db_path: Path) -> Iterator[AnalysisStore]:
    with AnalysisStore.open(StorageConfig(db_path), clock=Clock()) as opened:
        yield opened


def analyze(question: str = QUESTION, **kwargs: Any) -> AnalysisResult:
    return build(**kwargs)[0].analyze(question)


def raw(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path))


# --- results with every cant_tell stage/reason that has an analysis_id -------------------------

FOUR_SAMPLES = make_samples(
    ("A",) * 4, sampling=dataclasses.replace(CONFIG.sampling, num_samples=4)
)


def _bad_clusters(nli: Any) -> Any:
    raise SemanticClusteringError("bad")


CANT_TELL_CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("primary_generation", "primary_generation_failed", {"primary": RuntimeError("x")}),
    ("primary_generation", "empty_primary_answer", {"primary": make_primary(text=" ")}),
    ("sampling", "sampling_failed", {"samples": RuntimeError("x")}),
    ("sampling", "wrong_sample_count", {"samples": FOUR_SAMPLES}),
    ("sampling", "empty_sample", {"samples": make_samples(["A", "B", "", "D", "E"])}),
    (
        "sampling",
        "incompatible_component_output",
        {"samples": make_samples(sampling=SamplingConfig(seed=9))},
    ),
    ("nli", "nli_scoring_failed", {"scorer": RecordingScorer([], fail=NLIError("x"))}),
    ("clustering", "clustering_failed", {"clusterer": _bad_clusters}),
]


# --- schema initialization -----------------------------------------------------------------------


def test_initialize_new_database(db_path: Path) -> None:
    assert not db_path.exists()
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        assert store.count() == 0
        assert store.list_recent(5) == []
    con = raw(db_path)
    try:
        tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        version = con.execute("SELECT value FROM secondlook_metadata").fetchall()
    finally:
        con.close()
    assert tables == {"analysis_results", "secondlook_metadata"}
    assert version == [(str(STORAGE_SCHEMA_VERSION),)]


def test_reopen_existing_database_keeps_rows(db_path: Path) -> None:
    result = analyze()
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        saved = store.save(result)
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        assert store.count() == 1
        assert store.get(saved.analysis_id) == saved


def test_schema_creation_rolls_back(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    statements = [*storage_module._SCHEMA_STATEMENTS, "CREATE TABLE broken ("]
    monkeypatch.setattr(storage_module, "_SCHEMA_STATEMENTS", statements)
    with pytest.raises(StorageError, match="database error"):
        AnalysisStore.open(StorageConfig(db_path))
    con = raw(db_path)
    try:
        assert con.execute("SELECT count(*) FROM duckdb_tables()").fetchone() == (0,)
    finally:
        con.close()


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("UPDATE secondlook_metadata SET value = '2'", "newer than the supported"),
        ("UPDATE secondlook_metadata SET value = '0'", "needs a migration"),
        ("UPDATE secondlook_metadata SET value = 'one'", "malformed"),
        ("DELETE FROM secondlook_metadata", "missing or malformed"),
        ("ALTER TABLE analysis_results ADD COLUMN extra INTEGER", "does not match the schema"),
        ("DROP TABLE analysis_results", "does not match the schema"),
    ],
)
def test_unsupported_or_altered_schema_is_rejected(
    db_path: Path, statement: str, message: str
) -> None:
    AnalysisStore.open(StorageConfig(db_path)).close()
    con = raw(db_path)
    con.execute(statement)
    con.close()
    with pytest.raises(StorageError, match=message):
        AnalysisStore.open(StorageConfig(db_path))
    with pytest.raises(StorageError, match=message):
        AnalysisStore.open(StorageConfig(db_path, read_only=True))


def test_foreign_database_is_not_modified(db_path: Path) -> None:
    con = raw(db_path)
    con.execute("CREATE TABLE other (x INTEGER)")
    con.close()
    with pytest.raises(StorageError, match="not a SecondLook"):
        AnalysisStore.open(StorageConfig(db_path))
    con = raw(db_path)
    try:
        tables = [r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()]
    finally:
        con.close()
    assert tables == ["other"]


# --- complete results ----------------------------------------------------------------------------


def test_save_and_get_complete(store: AnalysisStore) -> None:
    result = complete(analyze())
    saved = store.save(result)
    got = store.get(result.analysis_id)
    assert got == saved
    assert isinstance(got, StoredAnalysis) and got.is_complete
    assert got.result == json.loads(json.dumps(result.to_dict()))
    assert got.canonical_result_json == canonical_json(result.to_dict())
    assert got.config == CONFIG.to_dict()
    assert got.execution_fingerprint == result.fingerprint.to_dict()
    assert got.created_at == T0 and got.created_at.tzinfo is UTC


def test_indexed_columns_match_serialized_content(store: AnalysisStore) -> None:
    texts = ["Shakespeare", "Shakespeare", "Marlowe", "Shakespeare", "Bacon"]
    result = complete(analyze(samples=make_samples(texts)))
    got = store.save(result)
    data = got.result
    features = data["clustering"]["features"]
    assert (got.analysis_id, got.result_status, got.question) == (
        data["analysis_id"],
        "complete",
        QUESTION,
    )
    assert got.result_schema_version == data["schema_version"] == "secondlook.analysis.v2"
    assert got.analysis_pipeline_version == "analysis_pipeline_v1"
    assert got.prompt_version == data["prompt"]["prompt_version"] == "concise_short_answer_v1"
    assert (got.generation_model_id, got.generation_model_revision) == (
        CONFIG.primary.model_name,
        CONFIG.primary.revision,
    )
    assert (got.nli_model_id, got.nli_model_revision) == (CONFIG.nli.model_id, CONFIG.nli.revision)
    assert got.sampling_seed == 0
    assert got.equivalence_rule_version == "bidirectional_argmax_entailment_v1"
    assert got.clustering_algorithm_version == "ordered_complete_link_first_fit_v1"
    assert got.sample_semantic_entropy == features["sample_semantic_entropy"] > 0
    assert got.dominant_cluster_share == features["dominant_cluster_share"] == 0.6
    assert got.cluster_count == features["cluster_count"] == 3
    assert got.failed_stage is None and got.failure_reason_code is None


# --- cant_tell results ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stage", "reason", "kwargs"), CANT_TELL_CASES, ids=[c[1] for c in CANT_TELL_CASES]
)
def test_save_and_get_cant_tell(
    store: AnalysisStore, stage: str, reason: str, kwargs: dict[str, Any]
) -> None:
    result = cant_tell(analyze(**kwargs), reason)
    assert result.failed_stage == stage
    saved = store.save(result)
    got = store.get(saved.analysis_id)
    assert got == saved and got is not None and not got.is_complete
    assert (got.result_status, got.failed_stage, got.failure_reason_code) == (
        "cant_tell",
        stage,
        reason,
    )
    assert got.sample_semantic_entropy is None
    assert got.dominant_cluster_share is None
    assert got.cluster_count is None
    assert got.result == json.loads(json.dumps(result.to_dict()))
    assert got.sampling_seed == 0 and got.prompt_version == "concise_short_answer_v1"


def test_invalid_question_result_cannot_be_stored(store: AnalysisStore) -> None:
    result = cant_tell(analyze("   "), "invalid_question")
    with pytest.raises(StorageError, match="without an analysis_id"):
        store.save(result)
    assert store.count() == 0


# --- text safety ---------------------------------------------------------------------------------


def test_unicode_quotes_and_sql_like_text(store: AnalysisStore) -> None:
    question = 'Qui a écrit « Hamlet » ? 🎭 \'); DROP TABLE analysis_results; -- "x"'
    answers = ["Шекспир", 'O\'Brien "Bobby"', "威廉·莎士比亚", "'; DELETE FROM x; --", "é́"]
    result = complete(
        analyze(
            question,
            primary=lambda q: make_primary(q, text="威廉 '莎士比亚'"),
            samples=lambda q: make_samples(answers, question=q),
        )
    )
    saved = store.save(result)
    got = store.get(saved.analysis_id)
    assert got is not None and got.question == question
    assert [s["text"] for s in got.result["samples"]["samples"]] == answers
    assert got.result["primary"]["answer_text"] == "威廉 '莎士比亚'"
    assert "Шекспир" in got.canonical_result_json  # stored as UTF-8, not \\u escapes
    assert store.count() == 1


# --- idempotency and collisions ------------------------------------------------------------------


def test_duplicate_save_is_idempotent(db_path: Path) -> None:
    clock = Clock()
    with AnalysisStore.open(StorageConfig(db_path), clock=clock) as store:
        result = analyze()
        first = store.save(result)
        second = store.save(result)
        assert second == first and second.created_at == T0
        assert store.count() == 1


def test_duplicate_with_different_timings_is_idempotent(store: AnalysisStore) -> None:
    a = complete(analyze())
    ticks = iter(x * 0.37 for x in range(10_000))
    primary = dataclasses.replace(make_primary(), generation_seconds=9.0)
    b = complete(analyze(timer=lambda: next(ticks), primary=primary))
    assert a.timings != b.timings and a.primary != b.primary
    assert a.analysis_id == b.analysis_id
    first = store.save(a)
    again = store.save(b)
    assert again == first
    assert again.result["timings"] == a.timings.to_dict()  # existing row is kept
    assert store.count() == 1


def test_scientifically_different_content_is_a_collision(store: AnalysisStore) -> None:
    first = store.save(analyze())
    different = complete(analyze(samples=make_samples(["A", "B", "C", "D", "E"])))
    failed = cant_tell(analyze(samples=RuntimeError("x")), "sampling_failed")
    for result in (different, failed):
        assert result.analysis_id == first.analysis_id
        with pytest.raises(StorageError, match="identity collision"):
            store.save(result)
    assert store.count() == 1
    assert store.get(first.analysis_id) == first


def test_comparison_payload_removes_exactly_the_timing_fields() -> None:
    data = complete(analyze()).to_dict()
    payload = comparison_payload(data)
    assert "timings" not in payload
    assert not any(k.endswith("_seconds") for k in json.dumps(payload).split('"'))
    for path in TIMING_FIELDS:
        parent = data
        for key in path[:-1]:
            parent = parent[key]
        assert path[-1] in parent
    assert "timings" in data  # input is not modified
    partial = cant_tell(analyze(samples=RuntimeError("x")), "sampling_failed").to_dict()
    assert comparison_payload(partial)["samples"] is None


# --- malformed results and rollback --------------------------------------------------------------


def _tamper(obj: Any, **fields: Any) -> Any:
    for name, value in fields.items():
        object.__setattr__(obj, name, value)
    return obj


def test_non_finite_values_are_rejected(store: AnalysisStore) -> None:
    result = complete(analyze())
    _tamper(result.primary, generation_seconds=math.nan)
    with pytest.raises(StorageError, match="non-finite"):
        store.save(result)
    result2 = complete(analyze())
    _tamper(result2.clustering.features, dominant_cluster_share=math.inf)
    with pytest.raises(StorageError, match="non-finite"):
        store.save(result2)
    assert store.count() == 0


def test_mismatched_analysis_id_is_rejected(store: AnalysisStore) -> None:
    result = _tamper(complete(analyze()), analysis_id="a" * 64)
    with pytest.raises(StorageError, match="analysis_id does not match"):
        store.save(result)
    assert store.count() == 0


def test_serialization_disagreeing_with_object_is_rejected(
    store: AnalysisStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = CompleteAnalysis.to_dict

    def wrong_question(self: CompleteAnalysis) -> dict[str, Any]:
        return {**original(self), "question": "Something else?"}

    monkeypatch.setattr(CompleteAnalysis, "to_dict", wrong_question)
    with pytest.raises(StorageError, match="question disagrees"):
        store.save(analyze())
    assert store.count() == 0


@pytest.mark.parametrize("value", [None, {"status": "complete"}, "result"])
def test_non_results_are_rejected(store: AnalysisStore, value: Any) -> None:
    with pytest.raises(StorageError, match="only CompleteAnalysis"):
        store.save(value)


def test_failed_write_rolls_back(store: AnalysisStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(row: Any) -> StoredAnalysis:
        raise StorageError("read-back failed")

    monkeypatch.setattr(storage_module, "_stored_from_row", fail)
    with pytest.raises(StorageError, match="read-back failed"):
        store.save(analyze())
    monkeypatch.undo()
    assert store.count() == 0
    assert store.save(analyze()).result_status == "complete"  # store still usable


def test_inconsistent_stored_row_is_reported_not_repaired(db_path: Path) -> None:
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        saved = store.save(analyze())
    con = raw(db_path)
    con.execute(
        "UPDATE analysis_results SET question = ? WHERE analysis_id = ?",
        ["Tampered?", saved.analysis_id],
    )
    con.close()
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        with pytest.raises(StorageError, match="question disagrees"):
            store.get(saved.analysis_id)
        with pytest.raises(StorageError, match="question disagrees"):
            store.save(analyze())
        assert store.exists(saved.analysis_id)


def test_clock_must_be_timezone_aware(db_path: Path) -> None:
    with AnalysisStore.open(StorageConfig(db_path), clock=lambda: datetime(2026, 1, 1)) as store:
        with pytest.raises(StorageError, match="timezone-aware"):
            store.save(analyze())
        assert store.count() == 0


def test_non_utc_clock_is_stored_as_utc(db_path: Path) -> None:
    local = datetime(2026, 12, 5, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    with AnalysisStore.open(StorageConfig(db_path), clock=lambda: local) as store:
        assert store.save(analyze()).created_at == T0


# --- reads ---------------------------------------------------------------------------------------


def test_exists_and_get_missing(store: AnalysisStore) -> None:
    saved = store.save(analyze())
    assert store.exists(saved.analysis_id)
    assert not store.exists("0" * 64)
    assert store.get("0" * 64) is None


@pytest.mark.parametrize("bad", ["", "A" * 64, "0" * 63, "x' OR '1'='1", None, 7])
def test_malformed_ids_are_rejected(store: AnalysisStore, bad: Any) -> None:
    with pytest.raises(StorageError, match="64 lowercase hex"):
        store.get(bad)
    with pytest.raises(StorageError, match="64 lowercase hex"):
        store.exists(bad)


def test_list_recent_is_deterministic(db_path: Path) -> None:
    times = iter([T0, T0 + timedelta(seconds=5), T0 + timedelta(seconds=5), T0])
    with AnalysisStore.open(StorageConfig(db_path), clock=lambda: next(times)) as store:
        questions = ["Q one?", "Q two?", "Q three?", "Q four?"]
        saved = [store.save(analyze(q)) for q in questions]
        newest = sorted(saved[1:3], key=lambda s: s.analysis_id)
        oldest = sorted([saved[0], saved[3]], key=lambda s: s.analysis_id)
        expected = [s.analysis_id for s in newest + oldest]
        assert [s.analysis_id for s in store.list_recent(10)] == expected
        assert [s.analysis_id for s in store.list_recent(3)] == expected[:3]
        assert store.list_recent(10) == store.list_recent(10)


@pytest.mark.parametrize("limit", [0, -1, MAX_LIST_LIMIT + 1, True, 1.5, "3", None])
def test_invalid_list_limits(store: AnalysisStore, limit: Any) -> None:
    with pytest.raises(StorageError, match="limit"):
        store.list_recent(limit)


# --- read-only, closing and configuration --------------------------------------------------------


def test_read_only_store(db_path: Path) -> None:
    with pytest.raises(StorageError, match="existing database file"):
        AnalysisStore.open(StorageConfig(db_path, read_only=True))
    assert not db_path.exists()
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        saved = store.save(analyze())
    with AnalysisStore.open(StorageConfig(db_path, read_only=True)) as store:
        assert store.get(saved.analysis_id) == saved
        assert store.list_recent(1) == [saved]
        with pytest.raises(StorageError, match="read-only"):
            store.save(analyze("Another question?"))
        assert store.count() == 1


def test_read_only_uninitialized_database(db_path: Path) -> None:
    raw(db_path).close()
    with pytest.raises(StorageError, match="not been initialized"):
        AnalysisStore.open(StorageConfig(db_path, read_only=True))


def test_context_manager_closes(db_path: Path) -> None:
    with AnalysisStore.open(StorageConfig(db_path)) as store:
        assert not store.closed
    assert store.closed
    for call in (lambda: store.count(), lambda: store.save(analyze()), lambda: store.get("0" * 64)):
        with pytest.raises(StorageError, match="closed"):
            call()
    store.close()  # idempotent
    con = duckdb.connect(str(db_path), read_only=True)  # file lock was released
    con.close()


def test_storage_config_validation(tmp_path: Path) -> None:
    assert StorageConfig().database_path == Path("artifacts") / "secondlook.duckdb"
    with pytest.raises(StorageError, match="schema version"):
        StorageConfig(tmp_path / "x.duckdb", schema_version=2)
    with pytest.raises(StorageError, match="read_only"):
        StorageConfig(tmp_path / "x.duckdb", read_only="yes")  # type: ignore[arg-type]
    with pytest.raises(StorageError, match="directory does not exist"):
        AnalysisStore.open(StorageConfig(tmp_path / "missing" / "x.duckdb"))


def test_canonical_json_rules() -> None:
    assert canonical_json({"b": 1, "a": [1.5, "é"]}) == '{"a":[1.5,"é"],"b":1}'
    for bad in ({"x": math.nan}, {"x": -math.inf}, {"x": (1, 2)}, {1: "x"}, {"x": "\ud800"}):
        with pytest.raises(StorageError):
            canonical_json(bad)


def test_production_database_path_is_git_ignored() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    done = subprocess.run(
        ["git", "check-ignore", "-q", str(DEFAULT_DATABASE_PATH)], cwd=ROOT, check=False
    )
    assert done.returncode == 0


def test_importing_storage_does_not_import_transformers() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import secondlook.storage;"
        "assert 'transformers' not in sys.modules, 'transformers was imported'"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_cant_tell_case_list_covers_every_storable_reason() -> None:
    reasons = {v for k, v in vars(ReasonCode).items() if k.isupper()}
    assert {c[1] for c in CANT_TELL_CASES} == reasons - {"invalid_question"}
