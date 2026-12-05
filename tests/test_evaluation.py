"""Tests for secondlook.evaluation and secondlook.evaluation_storage.

Every question, alias and answer here is SYNTHETIC. Analyses come from the fake
components in ``test_analysis`` (CPU, no model, no hf_cache); databases are temporary.
Nothing here feeds reported results.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from secondlook.analysis import compute_analysis_id
from secondlook.evaluation import (
    AUROC_FEATURES,
    EvaluationError,
    EvaluationRecord,
    PilotRecord,
    RunStats,
    audit_counts,
    audit_queue,
    build_evaluation_record,
    evaluation_run_id,
    flatten_analysis,
    load_pilot_records,
    run_records,
    summarize,
    tie_aware_auroc,
)
from secondlook.evaluation_storage import EvaluationStore
from secondlook.generation import EmptyAnswerError
from secondlook.storage import AnalysisStore, StorageConfig
from test_analysis import CONFIG, FINGERPRINT, build, make_primary, make_samples

RUN_ID = "synthetic-run"

# SYNTHETIC pilot: question -> (aliases, primary answer, sample texts or None)
SYNTHETIC: list[tuple[str, tuple[str, ...], str, tuple[str, ...] | None]] = [
    ("Synthetic question zero?", ("Alpha Answer", "Alpha"), "alpha answer", None),
    ("Synthetic question one?", ("Bravo",), "Charlie", None),
    ("Synthetic question two?", ("Delta",), "", None),
    ("Synthetic question three?", ("Echo",), "Echo", ("Echo", "Echo", "Fox", "Golf", "Hotel")),
    ("Synthetic question four?", ("India",), "Juliet", ("Juliet",) * 5),
]


def pilot(n: int = len(SYNTHETIC)) -> tuple[PilotRecord, ...]:
    return tuple(
        PilotRecord(i, f"synthetic-qid-{i}", q, aliases, "train")
        for i, (q, aliases, _, _) in enumerate(SYNTHETIC[:n])
    )


def analyzer() -> tuple[Any, dict[str, Any]]:
    answers = {q: a for q, _, a, _ in SYNTHETIC}
    sample_texts = {q: s for q, _, _, s in SYNTHETIC}

    def primary(question: str) -> Any:
        if not answers[question]:
            raise EmptyAnswerError("synthetic empty answer")
        return make_primary(question, answers[question])

    def samples(question: str) -> Any:
        texts = sample_texts[question] or (answers[question],) * 5
        return make_samples(texts, question)

    built, _, spies = build(primary=primary, samples=samples)
    return built, spies


@pytest.fixture
def stores(tmp_path: Path) -> Any:
    analysis = AnalysisStore.open(StorageConfig(tmp_path / "analyses.duckdb"))
    ledger = EvaluationStore.open(tmp_path / "evaluations.duckdb")
    ledger.ensure_run(RUN_ID, {"synthetic": True}, len(SYNTHETIC))
    yield analysis, ledger
    analysis.close()
    ledger.close()


def run_all(
    stores: Any, records: Sequence[PilotRecord] | None = None, **kwargs: Any
) -> tuple[RunStats, dict[str, Any], list[str]]:
    analysis, ledger = stores
    built, spies = analyzer()
    lines: list[str] = []
    stats = run_records(
        records if records is not None else pilot(),
        built,
        analysis,
        ledger,
        RUN_ID,
        progress=lines.append,
        every=2,
        **kwargs,
    )
    return stats, spies, lines


# --- labelling --------------------------------------------------------------------------------


def test_run_labels_complete_and_leaves_cant_tell_unlabelled(stores: Any) -> None:
    stats, _, lines = run_all(stores)
    records = stores[1].records(RUN_ID)
    assert [r.ordinal for r in records] == [0, 1, 2, 3, 4]
    labels = [(r.analysis_status, r.correctness_label) for r in records]
    assert labels == [
        ("complete", "correct"),
        ("complete", "incorrect"),
        ("cant_tell", None),
        ("complete", "correct"),
        ("complete", "incorrect"),
    ]
    assert records[0].matched_alias_index == 0
    assert records[2].failure_reason_code == "empty_primary_answer"
    assert records[2].failed_stage == "primary_generation"
    assert records[2].matched_alias_index is None
    assert (stats.analyses_run, stats.correct, stats.incorrect, stats.cant_tell) == (5, 2, 2, 1)
    assert [line.split("]")[0] for line in lines] == ["[2/5", "[4/5", "[5/5"]


def test_only_primary_answer_is_matched() -> None:
    record = pilot()[3]
    built, _ = analyzer()
    data = built.analyze(record.question).to_dict()
    data["samples"]["samples"][2]["text"] = "Echo"
    label = build_evaluation_record(RUN_ID, record, data)
    data["primary"]["answer_text"] = "Fox"
    changed = build_evaluation_record(RUN_ID, record, data)
    assert (label.correctness_label, changed.correctness_label) == ("correct", "incorrect")


def test_label_rejects_analysis_for_another_question() -> None:
    built, _ = analyzer()
    data = built.analyze(pilot()[0].question).to_dict()
    with pytest.raises(EvaluationError, match="different question"):
        build_evaluation_record(RUN_ID, pilot()[1], data)


def test_flatten_features() -> None:
    built, _ = analyzer()
    flat = flatten_analysis(built.analyze(pilot()[3].question).to_dict())
    assert flat["cluster_count"] == 4
    assert flat["dominant_cluster_share"] == pytest.approx(0.4)
    assert flat["primary_matches_largest_cluster"] is True
    assert flat["truncated_sample_count"] == 0
    assert flat["primary_is_truncated"] is False
    cant = flatten_analysis(built.analyze(pilot()[2].question).to_dict())
    assert cant["mean_nll"] is None and cant["cluster_count"] is None
    assert cant["primary_generation_seconds"] is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"correctness_label": None},
        {"failure_reason_code": "x"},
        {"matched_alias_index": None},
    ],
)
def test_record_invariants(changes: dict[str, Any]) -> None:
    built, _ = analyzer()
    good = build_evaluation_record(RUN_ID, pilot()[0], built.analyze(pilot()[0].question).to_dict())
    with pytest.raises(EvaluationError):
        EvaluationRecord.from_dict({**good.to_dict(), **changes})


# --- resume -----------------------------------------------------------------------------------


def test_resume_skips_finished_records_after_reopen(tmp_path: Path) -> None:
    paths = (tmp_path / "a.duckdb", tmp_path / "e.duckdb")

    def session(records: Sequence[PilotRecord]) -> tuple[RunStats, dict[str, Any]]:
        with (
            AnalysisStore.open(StorageConfig(paths[0])) as analysis,
            EvaluationStore.open(paths[1]) as ledger,
        ):
            ledger.ensure_run(RUN_ID, {"synthetic": True}, len(SYNTHETIC))
            built, spies = analyzer()
            stats = run_records(records, built, analysis, ledger, RUN_ID, progress=lambda _: None)
            return stats, spies

    first, _ = session(pilot()[:3])
    second, spies = session(pilot())
    assert (first.analyses_run, second.already_evaluated, second.analyses_run) == (3, 3, 2)
    assert spies["generator"].questions == [pilot()[3].question, pilot()[4].question]
    third, spies = session(pilot())
    assert (third.already_evaluated, third.evaluated, spies["generator"].questions) == (5, 0, [])
    with EvaluationStore.open(paths[1], read_only=True) as ledger:
        assert ledger.count(RUN_ID) == 5


def test_saved_analysis_is_reused_when_ledger_save_failed(stores: Any) -> None:
    analysis = stores[0]
    ledger: EvaluationStore = stores[1]

    class FailingLedger:
        def get_record(self, run_id: str, ordinal: int) -> EvaluationRecord | None:
            return ledger.get_record(run_id, ordinal)

        def save_record(self, record: EvaluationRecord) -> None:
            raise OSError("synthetic ledger failure")

    built, spies = analyzer()
    with pytest.raises(OSError):
        run_records(pilot()[:1], built, analysis, FailingLedger(), RUN_ID, progress=print)
    assert len(spies["generator"].questions) == 1
    assert ledger.count(RUN_ID) == 0
    stats, spies, _ = run_all(stores, pilot()[:1])
    assert (stats.analyses_run, stats.analyses_reused) == (0, 1)
    assert spies["generator"].questions == []
    assert ledger.count(RUN_ID) == 1


def test_ledger_ordinal_for_other_question_is_rejected(stores: Any) -> None:
    run_all(stores, pilot()[:1])
    moved = (PilotRecord(0, "synthetic-other", "Synthetic question one?", ("Bravo",), "train"),)
    with pytest.raises(EvaluationError, match="different question"):
        run_all(stores, moved)


def test_partial_stats_are_kept_when_interrupted(stores: Any) -> None:
    stats = RunStats()

    def interrupt() -> None:
        if stats.evaluated == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_all(stores, stats=stats, after_record=interrupt)
    assert stats.evaluated == 2
    assert stores[1].count(RUN_ID) == 2


# --- ledger -----------------------------------------------------------------------------------


def test_ledger_idempotent_and_conflicts(stores: Any) -> None:
    run_all(stores, pilot()[:1])
    ledger = stores[1]
    record = ledger.get_record(RUN_ID, 0)
    assert record is not None
    ledger.save_record(record)
    altered = EvaluationRecord.from_dict({**record.to_dict(), "usable_alias_count": 9})
    with pytest.raises(EvaluationError, match="different evaluation"):
        ledger.save_record(altered)
    other = EvaluationRecord.from_dict({**record.to_dict(), "evaluation_run_id": "unregistered"})
    with pytest.raises(EvaluationError, match="not registered"):
        ledger.save_record(other)
    duplicate_qid = EvaluationRecord.from_dict({**record.to_dict(), "ordinal": 1})
    with pytest.raises(EvaluationError):
        ledger.save_record(duplicate_qid)
    assert ledger.count(RUN_ID) == 1


def test_ensure_run_rejects_different_config(stores: Any) -> None:
    ledger = stores[1]
    ledger.ensure_run(RUN_ID, {"synthetic": True}, len(SYNTHETIC))
    with pytest.raises(EvaluationError):
        ledger.ensure_run(RUN_ID, {"synthetic": False}, len(SYNTHETIC))


def test_sessions_record_progress(stores: Any) -> None:
    ledger = stores[1]
    index = ledger.start_session(RUN_ID)
    assert ledger.start_session(RUN_ID) == index + 1
    ledger.end_session(RUN_ID, index, {"exit_status": "completed", "records_evaluated": 5})
    sessions = ledger.sessions(RUN_ID)
    assert sessions[0]["exit_status"] == "completed"
    assert sessions[0]["records_evaluated"] == 5
    with pytest.raises(EvaluationError):
        ledger.end_session(RUN_ID, index, {"evaluation_run_id": "x"})


def test_read_only_ledger_needs_existing_file(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError):
        EvaluationStore.open(tmp_path / "missing.duckdb", read_only=True)


# --- run identity, pilot loading ----------------------------------------------------------------


def test_run_id_is_deterministic_and_sensitive() -> None:
    args: dict[str, Any] = {
        "pilot_identity": {"ordered": "x"},
        "analysis_config": CONFIG.to_dict(),
        "execution_fingerprint": FINGERPRINT.to_dict(),
        "record_limit": None,
    }
    first = evaluation_run_id(**args)
    assert first == evaluation_run_id(**args)
    assert first != evaluation_run_id(**{**args, "record_limit": 3})
    assert first != evaluation_run_id(**{**args, "pilot_identity": {"ordered": "y"}})


def write_pilot(path: Path, rows: Sequence[tuple[int, str]]) -> None:
    lines = [
        json.dumps(
            {
                "pilot_rank": rank,
                "example": {
                    "question_id": qid,
                    "question": "Synthetic?",
                    "usable_aliases": ["A1"],
                    "source_split": "train",
                },
            }
        )
        for rank, qid in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_pilot_records(tmp_path: Path) -> None:
    path = tmp_path / "pilot.jsonl"
    write_pilot(path, [(0, "q0"), (1, "q1"), (2, "q2")])
    assert [r.question_id for r in load_pilot_records(path)] == ["q0", "q1", "q2"]
    assert len(load_pilot_records(path, limit=2)) == 2
    write_pilot(path, [(0, "q0"), (2, "q1")])
    with pytest.raises(EvaluationError, match="consecutive"):
        load_pilot_records(path)
    write_pilot(path, [(0, "q0"), (1, "q0")])
    with pytest.raises(EvaluationError, match="unique"):
        load_pilot_records(path)


def test_pilot_record_must_be_train() -> None:
    with pytest.raises(EvaluationError, match="train"):
        PilotRecord(0, "q", "Synthetic?", ("A",), "validation")


# --- statistics -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scores", "positives", "expected"),
    [
        ([1, 2, 3, 4], [False, False, True, True], 1.0),
        ([4, 3, 2, 1], [False, False, True, True], 0.0),
        ([1, 1, 1, 1], [False, True, False, True], 0.5),
        ([1, 2, 2, 3], [False, False, True, True], 0.875),
        ([0.1, 0.4, 0.35, 0.8], [False, False, True, True], 0.75),
    ],
)
def test_tie_aware_auroc(scores: list[float], positives: list[bool], expected: float) -> None:
    assert tie_aware_auroc(scores, positives) == pytest.approx(expected)


def test_auroc_undefined_without_both_classes() -> None:
    assert tie_aware_auroc([1, 2], [True, True]) is None
    assert tie_aware_auroc([], []) is None


def test_summary_counts_and_directions(stores: Any) -> None:
    run_all(stores)
    summary = summarize(stores[1].records(RUN_ID))
    assert summary["counts"] == {
        "records": 5,
        "complete": 4,
        "cant_tell": 1,
        "correct": 2,
        "incorrect": 2,
    }
    assert summary["exact_match_accuracy_of_complete"] == pytest.approx(0.5)
    low, high = summary["wilson_95_interval_accuracy"]
    assert low < 0.5 < high
    assert summary["cant_tell_by_reason"] == {"empty_primary_answer": 1}
    aurocs = summary["single_feature_auroc_diagnostics"]
    assert set(aurocs) == set(AUROC_FEATURES)
    assert all(v["n"] == 4 for v in aurocs.values())
    json.dumps(summary, allow_nan=False)


def test_audit_queue_is_deterministic(stores: Any) -> None:
    run_all(stores)
    records = stores[1].records(RUN_ID)
    by_qid = {r.question_id: r for r in pilot()}
    queue = audit_queue(records, by_qid, RUN_ID, random_per_label=1)
    assert queue == audit_queue(list(reversed(records)), by_qid, RUN_ID, random_per_label=1)
    strata = {entry["ordinal"]: entry["strata"] for entry in queue}
    assert strata[2] == ["cant_tell"]
    assert "incorrect_full_agreement" in strata[4]
    assert "correct_low_agreement" in strata[3]
    counts = audit_counts(queue)
    assert counts["entries"] == len(queue)
    assert counts["by_stratum"]["cant_tell"] == 1


def test_analysis_id_matches_runner_expectation() -> None:
    built, _ = analyzer()
    question = pilot()[0].question
    assert built.analyze(question).analysis_id == compute_analysis_id(CONFIG, question, FINGERPRINT)
