"""Tests for secondlook.partition_evaluation and its DuckDB ledger.

Every question, alias, answer and partition here is SYNTHETIC. Analyses come from the fake
components in ``test_analysis`` (CPU, no model, no hf_cache); partitions are built from the
synthetic Parquet fixtures of ``test_partitions``; databases are temporary. Nothing here
feeds reported results.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pytest

from secondlook import partition_evaluation as pe
from secondlook.analysis import AnalysisConfig, compute_analysis_id
from secondlook.correctness import assess_answer_correctness
from secondlook.datasets import partitions as pt
from secondlook.generation import EmptyAnswerError
from secondlook.partition_evaluation_storage import PartitionEvaluationStore
from secondlook.sampling import SamplingConfig
from secondlook.storage import AnalysisStore, StorageConfig
from test_analysis import CONFIG, FINGERPRINT, build, make_primary, make_samples
from test_partitions import config as partition_config
from test_partitions import project

RUN_ID = "synthetic-run"


# --- synthetic project and analyzer -----------------------------------------------------------


def synthetic_answer(question: str) -> str:
    """SYNTHETIC: i % 4 -> exact, forward-contained, wrong, empty (cant_tell)."""
    i = int(question.rsplit(" ", 1)[1].rstrip("?"))
    return [f"Answer {i}", f"Answer {i} indeed", "Wrong guess", ""][i % 4]


def fake_analyzer(answer: Callable[[str], str] = synthetic_answer) -> tuple[Any, dict[str, Any]]:
    def primary(question: str) -> Any:
        text = answer(question)
        if not text:
            raise EmptyAnswerError("synthetic empty answer")
        return make_primary(question, text)

    def samples(question: str) -> Any:
        text = answer(question) or "x"
        i = int(question.rsplit(" ", 1)[1].rstrip("?"))
        texts = (text,) * 5 if i % 2 == 0 else (text, "Kilo", "Lima", "Mike", "Nova")
        return make_samples(texts, question)

    built, _, spies = build(primary=primary, samples=samples)
    return built, spies


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    return root


def loaded(root: Path, limit: int | None = None) -> pe.LoadedPartition:
    return pe.load_partition_input(root, pt.TRAINING, limit=limit)


def open_stores(tmp: Path) -> tuple[AnalysisStore, PartitionEvaluationStore]:
    return (
        AnalysisStore.open(StorageConfig(tmp / "analyses.duckdb")),
        PartitionEvaluationStore.open(tmp / "evaluations.duckdb"),
    )


def run(
    records: Any,
    stores: tuple[AnalysisStore, PartitionEvaluationStore],
    analyzer: Any = None,
    **kwargs: Any,
) -> tuple[pe.PartitionRunStats, list[str]]:
    analysis, ledger = stores
    ledger.ensure_run(RUN_ID, {"synthetic": True}, len(records))
    lines: list[str] = []
    stats = pe.run_partition(
        records,
        analyzer if analyzer is not None else fake_analyzer()[0],
        analysis,
        ledger,
        RUN_ID,
        progress=lines.append,
        every=3,
        **kwargs,
    )
    return stats, lines


# --- inputs -----------------------------------------------------------------------------------


def test_training_input_is_verified_and_pilot_first(root: Path) -> None:
    opened: list[str] = []
    data = pe.load_partition_input(root, pt.TRAINING, opened=opened)
    assert len(data.records) == 8 and data.pilot_prefix_count == 3
    assert [r.ordinal for r in data.records] == list(range(8))
    assert [r.origin for r in data.records[:3]] == ["pilot"] * 3
    assert data.identity["expected_count"] == 8
    assert not any("calibration" in p or "final_test" in p for p in opened)
    assert len(loaded(root, limit=2).records) == 2
    with pytest.raises(pe.PartitionEvaluationError, match="limit"):
        loaded(root, limit=9)


@pytest.mark.parametrize("name", [pt.CALIBRATION, pt.FINAL_TEST, pt.RESERVE, "source_test"])
def test_forbidden_partitions_are_refused_before_any_file_is_opened(
    tmp_path: Path, name: str
) -> None:
    opened: list[str] = []
    with pytest.raises(pe.PartitionEvaluationError, match="may not be evaluated"):
        pe.load_partition_input(tmp_path / "does-not-exist", name, opened=opened)
    assert opened == []


def test_tampered_order_digest_or_pilot_is_rejected(root: Path) -> None:
    manifest_path = root / pt.DEFAULT_PARTITION_MANIFEST
    entry = json.loads(manifest_path.read_text("utf-8"))["partitions"]["training"]
    jsonl = root / entry["local_output"]["relative_path"]
    original = jsonl.read_bytes()
    lines = original.splitlines(keepends=True)
    jsonl.write_bytes(b"".join([lines[1], lines[0], *lines[2:]]))
    with pytest.raises(pe.PartitionEvaluationError, match="JSONL check failed"):
        loaded(root)
    jsonl.write_bytes(original)
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["partitions"]["training"]["ordered_question_ids_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(pe.PartitionEvaluationError):
        loaded(root)
    manifest["partitions"]["training"] = entry
    manifest["experiment_config"]["sampling"]["seed"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(pe.PartitionEvaluationError, match="frozen"):
        loaded(root)


# --- frozen configuration ---------------------------------------------------------------------


def test_frozen_configuration_matches_live_defaults() -> None:
    frozen = pt.frozen_experiment_config()
    assert pe.frozen_config_mismatches(frozen, pe.live_experiment_values(AnalysisConfig())) == []
    assert pe.frozen_config_mismatches(frozen, pe.live_experiment_values(CONFIG)) == []


def test_frozen_configuration_mismatch_is_reported() -> None:
    frozen = pt.frozen_experiment_config()
    changed = dataclasses.replace(CONFIG, sampling=SamplingConfig(temperature=0.5))
    assert pe.frozen_config_mismatches(frozen, pe.live_experiment_values(changed)) == [
        "sampling.temperature"
    ]
    frozen["nli"]["revision"] = "0" * 40
    frozen["analysis_pipeline_version"] = "analysis_pipeline_v2"
    assert set(pe.frozen_config_mismatches(frozen, pe.live_experiment_values(CONFIG))) == {
        "nli.revision",
        "analysis_pipeline_version",
    }
    frozen = pt.frozen_experiment_config()
    frozen["sampling"]["top_k"] = 20.0  # type-strict: float is not the frozen int
    assert pe.frozen_config_mismatches(frozen, pe.live_experiment_values(CONFIG)) == [
        "sampling.top_k"
    ]


# --- run identity -----------------------------------------------------------------------------


def run_config(**changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "partition_identity": {"partition": "training", "ordered_question_ids_sha256": "a"},
        "analysis_config": CONFIG.to_dict(),
        "execution_fingerprint": FINGERPRINT.to_dict(),
        "experiment_config": pt.frozen_experiment_config(),
        "record_limit": None,
    }
    return pe.run_config(**(values | changes))


def test_run_id_is_deterministic_and_covers_every_input() -> None:
    base = pe.run_id_for(run_config())
    assert base == pe.run_id_for(run_config()) and len(base) == 64
    changed = [
        run_config(
            partition_identity={"partition": "training", "ordered_question_ids_sha256": "b"}
        ),
        run_config(analysis_config={**CONFIG.to_dict(), "expected_sample_count": 4}),
        run_config(execution_fingerprint={**FINGERPRINT.to_dict(), "os_release": "2"}),
        run_config(record_limit=5),
        run_config(experiment_config={**pt.frozen_experiment_config(), "x": 1}),
    ]
    assert len({base, *(pe.run_id_for(c) for c in changed)}) == len(changed) + 1
    text = json.dumps(run_config())
    for excluded in ("seconds", "created_at", "path", "progress"):
        assert excluded not in text


# --- evaluation records -----------------------------------------------------------------------


def evaluate_all(root: Path) -> list[pe.PartitionEvaluation]:
    analyzer, _ = fake_analyzer()
    return [
        pe.build_partition_evaluation(RUN_ID, r, analyzer.analyze(r.question).to_dict())
        for r in loaded(root).records
    ]


def test_tri_state_records_and_targets(root: Path) -> None:
    evaluations = evaluate_all(root)
    by_label = {e.correctness_label or e.analysis_status: e for e in evaluations}
    assert set(by_label) == {"correct", "ambiguous", "incorrect", "cant_tell"}
    assert by_label["correct"].binary_target == 0
    assert by_label["incorrect"].binary_target == 1
    ambiguous = by_label["ambiguous"]
    assert ambiguous.binary_target is None
    assert ambiguous.ambiguity_reason == "forward_containment_without_exact_match"
    cant_tell = by_label["cant_tell"]
    assert cant_tell.correctness_label is None and cant_tell.binary_target is None
    assert cant_tell.assessment is None and cant_tell.failure_reason_code is not None
    for e in evaluations:
        assert pe.PartitionEvaluation.from_dict(json.loads(pe.canonical_json(e.to_dict()))) == e
        assert [n for n, _ in e.fields] == list(pe.FIELDS)
    correct = by_label["correct"]
    assert correct.assessment is not None and correct.assessment["label"] == "correct"
    assert correct.field_map["negative_logprob_p10"] == -correct.field_map["logprob_p10"]


@pytest.mark.parametrize(
    "change",
    [
        {"binary_target": 1},
        {"binary_target": None},
        {"correctness_label": None},
        {"ambiguity_reason": "forward_containment_without_exact_match"},
        {"correctness_policy_version": "other"},
        {"partition": "calibration"},
        {"analysis_status": "cant_tell"},
    ],
)
def test_inconsistent_records_are_rejected(root: Path, change: dict[str, Any]) -> None:
    correct = next(e for e in evaluate_all(root) if e.correctness_label == "correct")
    with pytest.raises(pe.PartitionEvaluationError):
        dataclasses.replace(correct, **change)


def test_bool_target_is_not_an_int(root: Path) -> None:
    incorrect = next(e for e in evaluate_all(root) if e.correctness_label == "incorrect")
    with pytest.raises(pe.PartitionEvaluationError):
        dataclasses.replace(incorrect, binary_target=True)


# --- storage ----------------------------------------------------------------------------------


def test_ledger_initialize_reopen_and_collisions(root: Path, tmp_path: Path) -> None:
    evaluations = evaluate_all(root)
    path = tmp_path / "ledger.duckdb"
    with PartitionEvaluationStore.open(path) as ledger:
        ledger.ensure_run(RUN_ID, {"a": 1}, len(evaluations))
        with pytest.raises(pe.PartitionEvaluationError, match="different configuration"):
            ledger.ensure_run(RUN_ID, {"a": 2}, len(evaluations))
        for e in evaluations:
            ledger.save_record(e)
        ledger.save_record(evaluations[0])  # identical repeat: no-op
        other = dataclasses.replace(evaluations[0], question_id="different")
        with pytest.raises(pe.PartitionEvaluationError, match="different evaluation"):
            ledger.save_record(other)
        moved = dataclasses.replace(evaluations[1], ordinal=0)
        with pytest.raises(pe.PartitionEvaluationError):
            ledger.save_record(moved)
    with PartitionEvaluationStore.open(path, read_only=True) as ledger:
        assert ledger.records(RUN_ID) == evaluations
        assert ledger.run_status(RUN_ID) == {"expected_count": 8, "completed": False}


def test_ledger_rejects_unregistered_runs_and_constraint_violations(
    root: Path, tmp_path: Path
) -> None:
    evaluations = evaluate_all(root)
    with PartitionEvaluationStore.open(tmp_path / "ledger.duckdb") as ledger:
        with pytest.raises(pe.PartitionEvaluationError, match="not registered"):
            ledger.save_record(evaluations[0])
        ledger.ensure_run(RUN_ID, {}, 2)
        with pytest.raises(pe.PartitionEvaluationError, match="beyond"):
            ledger.save_record(evaluations[2])
        ledger.save_record(evaluations[0])
        duplicate_question = dataclasses.replace(
            evaluations[1], question_id=evaluations[0].question_id
        )
        with pytest.raises(pe.PartitionEvaluationError, match="constraint"):
            ledger.save_record(duplicate_question)
        assert ledger.count(RUN_ID) == 1  # the failed transaction rolled back


def test_ledger_cross_checks_columns_against_json(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "ledger.duckdb"
    evaluations = evaluate_all(root)
    with PartitionEvaluationStore.open(path) as ledger:
        ledger.ensure_run(RUN_ID, {}, len(evaluations))
        ledger.save_record(next(e for e in evaluations if e.analysis_status == "complete"))
    connection = duckdb.connect(str(path))
    connection.execute("UPDATE partition_eval_records SET mean_nll = mean_nll + 1")
    connection.close()
    with (
        PartitionEvaluationStore.open(path, read_only=True) as ledger,
        pytest.raises(pe.PartitionEvaluationError, match="mean_nll"),
    ):
        ledger.records(RUN_ID)


def test_mark_complete_requires_every_ordinal(root: Path, tmp_path: Path) -> None:
    evaluations = evaluate_all(root)
    with PartitionEvaluationStore.open(tmp_path / "ledger.duckdb") as ledger:
        ledger.ensure_run(RUN_ID, {}, len(evaluations))
        for e in evaluations[:-1]:
            ledger.save_record(e)
        with pytest.raises(pe.PartitionEvaluationError, match="cannot be marked complete"):
            ledger.mark_complete(RUN_ID)
        ledger.save_record(evaluations[-1])
        ledger.mark_complete(RUN_ID)
        assert ledger.run_status(RUN_ID) == {"expected_count": 8, "completed": True}
        with pytest.raises(pe.PartitionEvaluationError, match="already complete"):
            ledger.save_record(dataclasses.replace(evaluations[0], question_id="z"))


def test_schema_mismatch_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE something (x INTEGER)")
    connection.close()
    with pytest.raises(pe.PartitionEvaluationError, match="not a partition evaluation ledger"):
        PartitionEvaluationStore.open(path)


def test_sessions_record_every_field(tmp_path: Path) -> None:
    from secondlook.partition_evaluation_storage import SESSION_VALUE_FIELDS

    with PartitionEvaluationStore.open(tmp_path / "ledger.duckdb") as ledger:
        ledger.ensure_run(RUN_ID, {}, 1)
        index = ledger.start_session(RUN_ID)
        with pytest.raises(pe.PartitionEvaluationError, match="every session field"):
            ledger.end_session(RUN_ID, index, {"exit_status": "x"})
        ledger.end_session(RUN_ID, index, dict.fromkeys(SESSION_VALUE_FIELDS, None))
        assert ledger.sessions(RUN_ID)[0]["ended_at"] is not None


# --- runner -----------------------------------------------------------------------------------


def test_full_run_counts_and_continues_through_cant_tell(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)
    stats, lines = run(records, stores)
    assert (stats.evaluated, stats.analyses_run, stats.skipped) == (8, 8, 0)
    assert stats.cant_tell >= 1 and stats.ambiguous >= 1 and stats.correct >= 1
    assert stats.complete + stats.cant_tell == 8
    assert lines and "remaining=" in lines[-1] and "ambiguous=" in lines[-1]
    analysis, ledger = stores
    assert analysis.count() == 8 and ledger.count(RUN_ID) == 8
    for store in stores:
        store.close()


def test_resume_skips_completed_records_without_rerunning(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)
    run(records, stores)
    analyzer, spies = fake_analyzer()
    stats, _ = run(records, stores, analyzer)
    assert (stats.skipped, stats.evaluated, stats.analyses_run) == (8, 0, 0)
    assert spies["generator"].questions == []
    assert stats.complete + stats.cant_tell == 8
    for store in stores:
        store.close()


def test_interruption_then_exact_resume(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)
    analyzer, _ = fake_analyzer()
    original = analyzer.analyze
    calls = {"n": 0}

    def interrupted(question: str) -> Any:
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return original(question)

    analyzer.analyze = interrupted
    with pytest.raises(KeyboardInterrupt):
        run(records, stores, analyzer)
    assert stores[1].count(RUN_ID) == 3 and stores[0].count() == 3
    stats, _ = run(records, stores)
    assert (stats.skipped, stats.evaluated, stats.analyses_run, stats.analyses_reused) == (
        3,
        5,
        5,
        0,
    )
    for store in stores:
        store.close()


def test_analysis_saved_but_evaluation_missing_reuses_the_analysis(
    root: Path, tmp_path: Path
) -> None:
    records = loaded(root).records
    analysis, ledger = open_stores(tmp_path)
    original = ledger.save_record
    calls = {"n": 0}

    def crash_once(record: pe.PartitionEvaluation) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("synthetic crash after the analysis was saved")
        original(record)

    ledger.save_record = crash_once  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="synthetic crash"):
        run(records, (analysis, ledger))
    assert analysis.count() == 2 and ledger.count(RUN_ID) == 1
    ledger.save_record = original  # type: ignore[method-assign]
    analyzer, spies = fake_analyzer()
    stats, _ = run(records, (analysis, ledger), analyzer)
    assert (stats.skipped, stats.analyses_reused, stats.analyses_run) == (1, 1, 6)
    assert records[1].question not in spies["generator"].questions
    analysis.close()
    ledger.close()


def test_mismatched_existing_evaluation_stops(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)
    run(records[:2], stores)
    swapped = (records[1], records[0], *records[2:])
    renumbered = tuple(dataclasses.replace(r, ordinal=i) for i, r in enumerate(swapped))
    with pytest.raises(pe.PartitionEvaluationError, match="does not match the input"):
        pe.run_partition(renumbered, fake_analyzer()[0], *stores, RUN_ID, progress=lambda _: None)
    for store in stores:
        store.close()


def test_check_hook_failure_prevents_the_commit(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)

    def reject(record: pe.PartitionInput, *_: Any) -> None:
        if record.ordinal == 1:
            raise pe.PartitionEvaluationError("synthetic mismatch")

    with pytest.raises(pe.PartitionEvaluationError, match="synthetic mismatch"):
        run(records, stores, check_record=reject)
    assert stores[1].count(RUN_ID) == 1 and stores[0].count() == 2
    for store in stores:
        store.close()


def test_before_record_gate_runs_only_for_pending_records(root: Path, tmp_path: Path) -> None:
    records = loaded(root).records
    stores = open_stores(tmp_path)
    seen: list[int] = []
    stores[1].ensure_run(RUN_ID, {"synthetic": True}, 8)
    pe.run_partition(records[:3], fake_analyzer()[0], *stores, RUN_ID, progress=lambda _: None)
    pe.run_partition(
        records,
        fake_analyzer()[0],
        *stores,
        RUN_ID,
        progress=lambda _: None,
        before_record=lambda r: seen.append(r.ordinal),
    )
    assert seen == [3, 4, 5, 6, 7]
    for store in stores:
        store.close()


# --- pilot prefix -----------------------------------------------------------------------------


def test_pilot_comparison_ignores_timings_and_finds_differences(root: Path) -> None:
    record = next(r for r in loaded(root).records if synthetic_answer(r.question).startswith("A"))
    old = fake_analyzer()[0].analyze(record.question).to_dict()
    new = fake_analyzer()[0].analyze(record.question).to_dict()
    new["timings"]["total_seconds"] += 5.0  # timings are not scientific content
    new["primary"]["generation_seconds"] += 1.0
    new["nli"]["scoring_seconds"] += 1.0
    evaluation = pe.build_partition_evaluation(RUN_ID, record, new)
    policy = {
        "question_id": record.question_id,
        "policy_label": evaluation.correctness_label,
        "binary_target": evaluation.binary_target,
        "assessment": assess_answer_correctness(
            new["primary"]["answer_text"], list(record.usable_aliases)
        ).to_dict(),
    }
    assert pe.compare_pilot_record(new, old, evaluation, policy) == []
    changed = json.loads(json.dumps(new))
    changed["primary"]["tokens"][0]["statistic"]["token_id"] = 999
    problems = pe.compare_pilot_record(changed, old, evaluation, policy)
    assert problems == ["analysis.primary.tokens[0].statistic.token_id"]
    changed = json.loads(json.dumps(new))
    changed["nli"]["pairs"] = []
    assert pe.compare_pilot_record(changed, old, evaluation, policy)[0].startswith("analysis.nli")
    assert pe.compare_pilot_record(new, None, evaluation, policy) == [
        "pilot analysis with the expected analysis_id is missing"
    ]
    assert pe.compare_pilot_record(new, old, evaluation, policy | {"policy_label": "x"}) == [
        "policy.policy_label"
    ]
    assert pe.compare_pilot_record(new, old, evaluation, None) == [
        "policy artifact record is missing"
    ]


def test_first_difference_reports_paths_not_values() -> None:
    assert pe.first_difference({"a": [1, 2]}, {"a": [1, 3]}) == "a[1]"
    assert pe.first_difference({"a": 1}, {"a": True}) == "a"
    assert pe.first_difference({"a": 1}, {"b": 1}) == "a"
    assert pe.first_difference([1], [1, 2]) == "[len]"
    assert pe.first_difference({"x": {"y": "secret"}}, {"x": {"y": "other"}}) == "x.y"


# --- summary and audit ------------------------------------------------------------------------


def test_summary_excludes_ambiguous_and_cant_tell_from_auroc(root: Path) -> None:
    evaluations = evaluate_all(root)
    records = loaded(root).records
    summary = pe.summarize_partition(evaluations, {r.question_id: r.answer_type for r in records})
    counts = summary["counts"]
    assert counts["records"] == 8
    assert counts["determinate"] == counts["correct"] + counts["incorrect"]
    assert counts["complete"] == counts["determinate"] + counts["ambiguous"]
    row = summary["single_feature_auroc_determinate"]["mean_nll"]
    assert (row["n_correct"], row["n_incorrect"]) == (counts["correct"], counts["incorrect"])
    assert row["n_excluded_ambiguous"] == counts["ambiguous"]
    assert row["n_excluded_cant_tell"] == counts["cant_tell"]
    assert summary["determinate_exact_accuracy"] == counts["correct"] / counts["determinate"]
    assert set(summary["feature_summaries"]["mean_nll"]) == {
        "all_determinate",
        "correct",
        "incorrect",
        "ambiguous",
    }
    text = json.dumps(summary)
    for r in records:
        assert r.question_id not in text and r.question not in text
    assert "Answer " not in text and "Wrong guess" not in text
    assert summary == pe.summarize_partition(
        list(reversed(evaluations)), {r.question_id: r.answer_type for r in records}
    )


def test_audit_queue_is_deterministic_and_bounded(root: Path) -> None:
    evaluations = evaluate_all(root)
    inputs = {r.question_id: r for r in loaded(root).records}
    queue = pe.audit_queue(evaluations, inputs, RUN_ID, per_stratum=1)
    assert queue == pe.audit_queue(list(reversed(evaluations)), inputs, RUN_ID, per_stratum=1)
    counts = pe.audit_counts(queue)["by_stratum"]
    assert all(v <= 1 for v in counts.values())
    assert {"ambiguous", "cant_tell"} <= set(counts)
    assert queue != pe.audit_queue(evaluations, inputs, "other-run", per_stratum=1) or len(
        queue
    ) == len({e["ordinal"] for e in queue})


# --- lock -------------------------------------------------------------------------------------


def test_lock_acquire_release_and_concurrent_rejection(tmp_path: Path) -> None:
    path = tmp_path / "runner.lock"
    with pe.RunLock(path) as lock:
        lock.acquire({"command": "run"})
        content = json.loads(path.read_text("utf-8"))
        assert content["pid"] == os.getpid() and content["command"] == "run"
        with pytest.raises(pe.PartitionEvaluationError, match="live process"):
            pe.RunLock(path).acquire({})
    assert not path.exists()


def test_stale_lock_is_refused_unless_cleared_and_never_signalled(tmp_path: Path) -> None:
    import platform

    path = tmp_path / "runner.lock"
    path.write_text(json.dumps({"pid": 999_999_999, "host": platform.node()}), encoding="utf-8")
    checked: list[int] = []

    def dead(pid: int) -> bool:
        checked.append(pid)
        return False

    with pytest.raises(pe.PartitionEvaluationError, match="stale lock"):
        pe.RunLock(path, pid_alive=dead).acquire({})
    assert path.exists()
    lock = pe.RunLock(path, pid_alive=dead)
    lock.acquire({}, clear_stale=True)
    assert json.loads(path.read_text("utf-8"))["pid"] == os.getpid()
    lock.release()
    assert checked == [999_999_999, 999_999_999]
    path.write_text(json.dumps({"pid": 999_999_999, "host": "elsewhere"}), encoding="utf-8")
    with pytest.raises(pe.PartitionEvaluationError, match="another host"):
        pe.RunLock(path, pid_alive=dead).acquire({}, clear_stale=True)


def test_analysis_id_drives_resume(root: Path) -> None:
    analyzer, _ = fake_analyzer()
    record = loaded(root).records[0]
    expected = compute_analysis_id(analyzer.config, record.question, analyzer.fingerprint)
    assert analyzer.analyze(record.question).analysis_id == expected
