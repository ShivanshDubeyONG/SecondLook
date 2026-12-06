"""Tests for secondlook.label_audit.

Every question, alias, answer and ledger record here is SYNTHETIC and invented for the
tests. No database, model or real pilot file is used, and nothing here feeds results.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from secondlook import label_audit as la
from secondlook.evaluation import (
    FEATURE_FIELDS,
    TIMING_FIELDS,
    EvaluationRecord,
    PilotRecord,
)

RUN = "synthetic-audit-run"
ORDERED = "1" * 64
MEMBERSHIP = "2" * 64


def _features(share: float | None, count: int | None) -> tuple[tuple[str, Any], ...]:
    values: dict[str, Any] = {
        "mean_nll": 0.1,
        "logprob_p10": -0.2,
        "mean_token_entropy": 0.3,
        "answer_token_count": 2,
        "minimum_selected_probability_diagnostic": 0.8,
        "primary_is_truncated": False,
        "sample_semantic_entropy": 0.0,
        "dominant_cluster_share": share,
        "cluster_count": count,
        "truncated_sample_count": 0,
        "primary_matches_largest_cluster": True,
        **dict.fromkeys(TIMING_FIELDS, 0.01),
    }
    return tuple((name, values[name]) for name in (*FEATURE_FIELDS, *TIMING_FIELDS))


Population = tuple[list[PilotRecord], list[EvaluationRecord]]


def population(
    *,
    overlap: int = 27,
    overlap_full_agreement: int = 5,
    full: int = 40,
    other: int = 20,
    correct: int = 30,
    cant_tell: int = 2,
    run: str = RUN,
) -> Population:
    """SYNTHETIC pilot and ledger. Answers are built so exact matching would agree."""
    specs: list[tuple[str, tuple[str, ...], str | None, str | None, float | None, int | None]] = []
    for k in range(overlap):
        agreed = k < overlap_full_agreement
        specs.append(
            (f"ov{k}", (f"Kilo Lima{k}",), f"Kilo Lima{k} Junior", INC)
            + ((1.0, 1) if agreed else (0.4, 3))
        )
    for k in range(full):
        specs.append((f"fa{k}", (f"Bravo{k}",), f"Zulu{k}", INC, 1.0, 1))
    for k in range(other):
        specs.append((f"ot{k}", (f"Charlie{k}",), f"Yankee{k}", INC, 0.6, 2))
    for k in range(correct):
        specs.append((f"co{k}", (f"Delta{k}", f"Echo{k}"), f"delta{k}", "correct", 0.8, 2))
    for k in range(cant_tell):
        specs.append((f"ct{k}", (f"Foxtrot{k}",), None, None, None, None))
    pilot, ledger = [], []
    for ordinal, (tag, aliases, answer, label, share, count) in enumerate(specs):
        qid = f"synthetic-{tag}"
        pilot.append(PilotRecord(ordinal, qid, f"Synthetic question {tag}?", aliases, "train"))
        complete = label is not None
        ledger.append(
            EvaluationRecord(
                evaluation_run_id=run,
                ordinal=ordinal,
                question_id=qid,
                analysis_id=f"{ordinal:064x}",
                analysis_status="complete" if complete else "cant_tell",
                failed_stage=None if complete else "sampling",
                failure_reason_code=None if complete else "sampling_failed",
                primary_answer_text=answer,
                correctness_label=label,
                matched_alias_index=0 if label == "correct" else None,
                usable_alias_count=len(aliases),
                features=_features(share, count),
            )
        )
    return pilot, ledger


INC = "incorrect"


def build(
    data: Population | None = None, config: la.AuditSelectionConfig | None = None, run: str = RUN
) -> la.AuditSelection:
    pilot, ledger = data if data is not None else population()
    return la.build_selection(
        config or la.AuditSelectionConfig(),
        evaluation_run_id=run,
        pilot_ordered_question_ids_sha256=ORDERED,
        pilot_membership_sha256=MEMBERSHIP,
        pilot_records=pilot,
        evaluation_records=ledger,
    )


def clock(start: int = 0) -> Callable[[], datetime]:
    state = {"n": start}

    def now() -> datetime:
        state["n"] += 1
        return datetime(2026, 1, 1, tzinfo=UTC).replace(second=state["n"] % 60)

    return now


def save(
    path: Path, selection: la.AuditSelection, judgement: str = "acceptable", **kwargs: Any
) -> list[la.AuditDecision]:
    decisions = la.load_decisions(path, selection)
    decision = la.new_decision(
        selection, decisions, judgement=judgement, clock=clock(len(decisions)), **kwargs
    )
    return la.save_decision(path, selection, decision)


# --- selection --------------------------------------------------------------------------------


def test_selection_is_deterministic() -> None:
    first, second = build(), build()
    assert first.to_jsonl() == second.to_jsonl()
    assert first.audit_selection_id == second.audit_selection_id


def test_requested_counts_and_disjoint_strata() -> None:
    selection = build()
    counts = {c.name: (c.eligible, c.selected, c.shortfall) for c in selection.strata_counts}
    assert counts == {
        la.ALIAS_OVERLAP_INCORRECT: (27, 27, 0),
        la.FULL_AGREEMENT_INCORRECT: (40, 25, 0),
        la.OTHER_INCORRECT: (20, 13, 0),
        la.EXACT_CORRECT: (30, 15, 0),
    }
    assert selection.total == 80
    assert selection.excluded_cant_tell == 2
    by_stratum: dict[str, set[str]] = {}
    for item in selection.items:
        by_stratum.setdefault(item.stratum, set()).add(item.question_id)
    assert sum(len(s) for s in by_stratum.values()) == len(set().union(*by_stratum.values()))
    assert not any(i.question_id.startswith("synthetic-ct") for i in selection.items)


def test_stratum_rules() -> None:
    selection = build()
    tags = {i.question_id: i.stratum for i in selection.items}
    # alias overlap wins over full agreement
    assert all(s == la.ALIAS_OVERLAP_INCORRECT for q, s in tags.items() if "-ov" in q)
    assert all(s == la.FULL_AGREEMENT_INCORRECT for q, s in tags.items() if "-fa" in q)
    assert all(s == la.OTHER_INCORRECT for q, s in tags.items() if "-ot" in q)
    assert all(s == la.EXACT_CORRECT for q, s in tags.items() if "-co" in q)
    assert {i.automatic_label for i in selection.items if i.stratum == la.EXACT_CORRECT} == {
        "correct"
    }


def test_source_row_order_does_not_matter() -> None:
    pilot, ledger = population()
    rng = random.Random(7)
    shuffled_pilot, shuffled_ledger = pilot[:], ledger[:]
    rng.shuffle(shuffled_pilot)
    rng.shuffle(shuffled_ledger)
    assert build((shuffled_pilot, shuffled_ledger)).to_jsonl() == build((pilot, ledger)).to_jsonl()


def test_seed_and_run_change_the_selection() -> None:
    base = build()
    reseeded = build(config=la.AuditSelectionConfig(seed="another-synthetic-seed"))
    other_run = build(population(run="another-run"), run="another-run")
    assert (
        len({base.audit_selection_id, reseeded.audit_selection_id, other_run.audit_selection_id})
        == 3
    )
    full = la.FULL_AGREEMENT_INCORRECT
    members = [{i.question_id for i in s.items if i.stratum == full} for s in (base, reseeded)]
    assert members[0] != members[1]
    assert [i.question_id for i in base.items] != [i.question_id for i in reseeded.items]


def test_review_order_interleaves_strata() -> None:
    strata = [i.stratum for i in build().items]
    first_correct = strata.index(la.EXACT_CORRECT)
    assert first_correct < 40 and strata[-15:] != [la.EXACT_CORRECT] * 15


def test_shortfall_is_reported_not_filled() -> None:
    selection = build(population(full=5))
    counts = {c.name: c for c in selection.strata_counts}
    assert counts[la.FULL_AGREEMENT_INCORRECT].selected == 5
    assert counts[la.FULL_AGREEMENT_INCORRECT].shortfall == 20
    assert counts[la.OTHER_INCORRECT].selected == 13
    assert selection.total == 60
    assert all(
        "-fa" not in i.question_id
        for i in selection.items
        if i.stratum != la.FULL_AGREEMENT_INCORRECT
    )


def test_header_and_identity_contain_no_selected_content() -> None:
    pilot, ledger = population()
    selection = build((pilot, ledger))
    metadata = la.canonical_json([selection.header_dict(), selection.identity_dict()])
    for record in pilot:
        assert record.question_id not in metadata
        assert record.question not in metadata
        assert not any(alias in metadata for alias in record.usable_aliases)
    for entry in ledger:
        if entry.primary_answer_text:
            assert entry.primary_answer_text not in metadata


def test_selection_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    selection = build()
    data = selection.to_jsonl()
    assert la.AuditSelection.from_jsonl(data) == selection
    lines = data.decode().splitlines()
    item = json.loads(lines[1])
    item["primary_answer_text"] = "Tampered synthetic answer"
    edited = "\n".join([lines[0], la.canonical_json(item), *lines[2:]]) + "\n"
    with pytest.raises(la.LabelAuditError, match="content digest"):
        la.AuditSelection.from_jsonl(edited.encode())
    header = json.loads(lines[0])
    header["strata_counts"][0]["eligible"] = 10  # below the 27 selected
    with pytest.raises(la.LabelAuditError):
        la.AuditSelection.from_jsonl(
            ("\n".join([la.canonical_json(header), *lines[1:]]) + "\n").encode()
        )
    with pytest.raises(la.LabelAuditError, match="canonical"):
        la.AuditSelection.from_jsonl(data.replace(b'\n{"', b'\n{ "', 1))
    dropped = "\n".join([lines[0], *lines[2:]]) + "\n"
    with pytest.raises(la.LabelAuditError):
        la.AuditSelection.from_jsonl(dropped.encode())


def test_ledger_must_match_run_and_pilot() -> None:
    pilot, ledger = population()
    with pytest.raises(la.LabelAuditError, match="different evaluation run"):
        build((pilot, ledger), run="wrong-run")
    with pytest.raises(la.LabelAuditError, match="exactly the pilot"):
        build((pilot, ledger[:-1]))


def test_confirm_against_analyses_detects_missing_analysis() -> None:
    pilot, ledger = population(overlap=1, full=0, other=0, correct=0, cant_tell=0)
    with pytest.raises(la.LabelAuditError, match="no stored analysis"):
        la.confirm_against_analyses(RUN, pilot, ledger, lambda _: None)
    with pytest.raises(la.LabelAuditError, match="cannot be relabelled"):
        la.confirm_against_analyses(RUN, pilot, ledger, lambda _: {"question": "x"})


def test_legacy_queue_checks() -> None:
    pilot, ledger = population()
    ranked = la.rank_strata(la.AuditSelectionConfig(), RUN, pilot, ledger)
    overlap = [r.question_id for r in ranked[la.ALIAS_OVERLAP_INCORRECT]]
    queue = [
        {"question_id": q, "strata": ["incorrect_alias_token_overlap"], "correctness_label": INC}
        for q in overlap
    ]
    assert all(la.legacy_queue_checks(ranked, queue).values())
    assert not all(la.legacy_queue_checks(ranked, queue[1:]).values())


# --- blinding and reveal ----------------------------------------------------------------------


FORBIDDEN = (
    "stratum",
    "exact",
    "correct",
    "label",
    "cluster",
    "entropy",
    "sample",
    "nli",
    "agreement",
    "share",
    "confidence",
    "probability",
    *la.STRATA,
    *FEATURE_FIELDS,
)


def test_blinded_view_has_only_blinded_fields() -> None:
    selection = build()
    for item in selection.items:
        view = la.blinded_view(item, selection.total)
        assert tuple(view) == la.BLINDED_FIELDS
        rendered = la.render_blinded(view).lower()
        for word in FORBIDDEN:
            assert word.lower() not in rendered, word
        assert item.question in la.render_blinded(view)
    with pytest.raises(la.LabelAuditError):
        la.render_blinded({**la.blinded_view(selection.items[0], 80), "stratum": "x"})


def test_display_escapes_control_characters() -> None:
    assert la.safe_display("a\x1b[31mb\u202ec") == "a\\u001b[31mb\\u202ec"
    assert la.safe_display("") == "(empty)"


def test_reveal_requires_matching_item(tmp_path: Path) -> None:
    selection = build()
    saved = save(tmp_path / "d.jsonl", selection, "acceptable")
    shown = la.reveal(selection.items[0], saved[0])
    assert shown["automatic_exact_match_label"] == selection.items[0].automatic_label
    assert shown["stratum"] == selection.items[0].stratum
    with pytest.raises(la.LabelAuditError):
        la.reveal(selection.items[1], saved[0])


@pytest.mark.parametrize(
    ("judgement", "label", "expected"),
    [
        ("acceptable", "correct", "agree"),
        ("acceptable", "incorrect", "disagree"),
        ("unacceptable", "incorrect", "agree"),
        ("unacceptable", "correct", "disagree"),
        ("ambiguous", "correct", None),
        ("cannot_determine", "incorrect", None),
    ],
)
def test_binary_agreement(judgement: str, label: str, expected: str | None) -> None:
    assert la.binary_agreement(judgement, label) == expected


# --- judgements, reasons, notes ---------------------------------------------------------------


@pytest.mark.parametrize("judgement", la.JUDGEMENTS)
def test_every_judgement_can_be_saved(tmp_path: Path, judgement: str) -> None:
    selection = build()
    saved = save(tmp_path / "d.jsonl", selection, judgement)
    assert saved[0].judgement == judgement
    assert la.parse_judgement(str(la.JUDGEMENTS.index(judgement) + 1)) == judgement
    assert la.parse_judgement(judgement) == judgement


@pytest.mark.parametrize("text", ["0", "5", "accept", "", "Acceptable", "1;"])
def test_unknown_judgement_is_rejected(text: str) -> None:
    with pytest.raises(la.LabelAuditError):
        la.parse_judgement(text)


def test_reason_codes() -> None:
    assert la.parse_reason_codes("") == ()
    assert la.parse_reason_codes("other, 1  abbreviation") == (
        "exact_surface_match",
        "abbreviation",
        "other",
    )
    assert la.parse_reason_codes("19") == ("other",)
    for bad in ("20", "0", "nonsense", "1,1", "other other", "__import__('os')"):
        with pytest.raises(la.LabelAuditError):
            la.parse_reason_codes(bad)
    with pytest.raises(la.LabelAuditError):
        la.normalize_reason_codes(["containment", "Containment"])


def test_decision_rejects_unordered_reason_codes(tmp_path: Path) -> None:
    selection = build()
    decision = la.new_decision(
        selection, [], judgement="acceptable", reason_codes=["other", "containment"], clock=clock()
    )
    assert decision.reason_codes == ("containment", "other")
    data = {**decision.to_dict(), "reason_codes": ["other", "containment"]}
    with pytest.raises(la.LabelAuditError):
        la.AuditDecision.from_dict(data)


def test_notes() -> None:
    assert la.validate_note(None) is None
    assert la.validate_note("   ") is None
    assert la.validate_note("  short synthetic note ") == "short synthetic note"
    assert la.validate_note("x" * la.NOTE_MAX_CHARS) == "x" * la.NOTE_MAX_CHARS
    for bad in (
        "x" * (la.NOTE_MAX_CHARS + 1),
        "a\nb",
        "a\tb",
        "a\x00b",
        "a\u202eb",
        "a\ud800b",
        "a\u2028b",
    ):
        with pytest.raises(la.LabelAuditError):
            la.validate_note(bad)
    with pytest.raises(la.LabelAuditError):
        la.validate_note(3)  # type: ignore[arg-type]


# --- persistence --------------------------------------------------------------------------------


def test_decisions_persist_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    assert la.load_decisions(path, selection) == []
    save(path, selection, "acceptable", reason_codes=["containment"], note="synthetic")
    save(path, selection, "unacceptable")
    reloaded = la.AuditSelection.from_jsonl(selection.to_jsonl())
    decisions = la.load_decisions(path, reloaded)
    assert [d.audit_ordinal for d in decisions] == [0, 1]
    assert decisions[0].note == "synthetic"
    assert decisions[1].previous_decision_sha256 == decisions[0].decision_sha256
    assert decisions[0].previous_decision_sha256 == selection.audit_selection_id
    assert decisions[0].reviewed_at.endswith("Z")
    stored = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert set(stored) >= {
        "audit_selection_id",
        "audit_ordinal",
        "audit_item_id",
        "question_id",
        "judgement",
        "reason_codes",
        "note",
        "decision_sequence",
        "content_digest",
        "reviewed_at",
        "audit_tool_version",
    }
    assert "stratum" not in stored and "automatic_exact_match_label" not in stored


def test_atomic_write_keeps_old_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    save(path, selection)
    before = path.read_bytes()

    def fail(*_: Any) -> None:
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        save(path, selection)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.jsonl"]


def test_duplicate_and_out_of_order_decisions_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    first = la.new_decision(selection, [], judgement="acceptable", clock=clock())
    la.save_decision(path, selection, first)
    with pytest.raises(la.LabelAuditError, match="not the next"):
        la.save_decision(path, selection, first)
    duplicate = la.decisions_to_bytes([first, first])
    with pytest.raises(la.LabelAuditError):
        la.validate_decision_history(selection, la.parse_decisions(duplicate))
    second = la.new_decision(selection, [first], judgement="ambiguous", clock=clock())
    clone = la.AuditDecision(**{**_fields(second), "audit_ordinal": 0, "decision_sequence": 1})
    with pytest.raises(la.LabelAuditError, match="duplicate"):
        la.validate_decision_history(selection, [first, clone])


def _fields(decision: la.AuditDecision) -> dict[str, Any]:
    return {name: getattr(decision, name) for name in la.AuditDecision.__dataclass_fields__}


def test_undo_last_removes_only_the_latest(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    with pytest.raises(la.LabelAuditError, match="no decision"):
        la.undo_last_decision(path, selection)
    save(path, selection, "acceptable")
    kept = la.load_decisions(path, selection)
    save(path, selection, "unacceptable")
    removed = la.undo_last_decision(path, selection)
    assert removed.judgement == "unacceptable"
    assert la.load_decisions(path, selection) == kept
    la.undo_last_decision(path, selection)
    assert la.load_decisions(path, selection) == []


def test_edited_history_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    for judgement in ("acceptable", "unacceptable", "ambiguous"):
        save(path, selection, judgement)
    original = path.read_bytes()
    lines = original.decode().splitlines()

    def check(text: str, match: str | None = None) -> None:
        path.write_text(text, encoding="utf-8", newline="")
        with pytest.raises(la.LabelAuditError, match=match):
            la.load_decisions(path, selection)

    last = json.loads(lines[-1])
    last["judgement"] = "acceptable"
    check("\n".join([*lines[:-1], la.canonical_json(last)]) + "\n", "own digest")
    middle = json.loads(lines[1])
    middle["judgement"] = "acceptable"
    rest = {k: v for k, v in middle.items() if k != "decision_sha256"}
    middle["decision_sha256"] = la.sha256_text(la.canonical_json(rest))
    check("\n".join([lines[0], la.canonical_json(middle), lines[2]]) + "\n", "chain")
    check("\n".join([lines[0], lines[2]]) + "\n")
    check(original.decode().rstrip("\n"), "LF")
    check(original.decode().replace("\n", "\r\n"), "LF")
    check(original.decode() + "not json\n", "not JSON")
    extra = json.loads(lines[0])
    extra["stratum"] = "x"
    check(la.canonical_json(extra) + "\n", "unexpected")


def test_content_modification_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    save(path, selection)
    decision = la.load_decisions(path, selection)[0]
    changed = la.AuditDecision(**{**_fields(decision), "content_digest": "f" * 64})
    with pytest.raises(la.LabelAuditError, match="content digest"):
        la.validate_decision_history(selection, [changed])


def test_selection_and_run_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    save(path, selection)
    reseeded = build(config=la.AuditSelectionConfig(seed="another-synthetic-seed"))
    with pytest.raises(la.LabelAuditError, match="different audit selection"):
        la.load_decisions(path, reseeded)
    decision = la.load_decisions(path, selection)[0]
    wrong_run = la.AuditDecision(**{**_fields(decision), "evaluation_run_id": "other-run"})
    with pytest.raises(la.LabelAuditError, match="different evaluation run"):
        la.validate_decision_history(selection, [wrong_run])


def test_every_item_decided_then_no_more(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build(population(overlap=1, full=1, other=1, correct=1, cant_tell=0))
    for _ in range(selection.total):
        save(path, selection)
    with pytest.raises(la.LabelAuditError, match="already has a decision"):
        save(path, selection)


# --- summary ------------------------------------------------------------------------------------


def test_summary_counts_false_positives_and_negatives(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    selection = build()
    plan = []
    for item in selection.items[:12]:
        if item.automatic_label == "correct":
            plan.append("unacceptable")
        else:
            plan.append(
                ["acceptable", "ambiguous", "cannot_determine", "unacceptable"][len(plan) % 4]
            )
    for judgement in plan:
        save(path, selection, judgement, reason_codes=["other"])
    decided = selection.items[:12]
    summary = la.summarize_audit(selection, la.load_decisions(path, selection)).to_dict()
    fp = sum(
        1
        for i, j in zip(decided, plan, strict=True)
        if i.automatic_label == "correct" and j == "unacceptable"
    )
    fn = sum(
        1
        for i, j in zip(decided, plan, strict=True)
        if i.automatic_label == INC and j == "acceptable"
    )
    overall = summary["overall_selected_items"]
    assert overall["false_positive_exact_correct_human_unacceptable"] == fp
    assert overall["false_negative_exact_incorrect_human_acceptable"] == fn
    assert overall["not_binary"] == {
        "ambiguous": plan.count("ambiguous"),
        "cannot_determine": plan.count("cannot_determine"),
    }
    binary = overall["binary_agreement"]
    assert binary["compared"] == plan.count("acceptable") + plan.count("unacceptable")
    assert binary["disagree"] == fp + fn
    assert (summary["completed"], summary["remaining"]) == (12, 68)
    assert summary["reason_code_counts"]["other"] == 12
    assert sum(g["completed"] for g in summary["by_stratum"].values()) == 12
    assert summary["weighted_estimate"] is None
    assert summary["eligible_population_by_stratum"][la.FULL_AGREEMENT_INCORRECT] == 40
    text = la.canonical_json(summary)
    assert not any(i.question_id in text or i.question in text for i in selection.items)
    assert "%" not in text


def test_summary_rejects_invalid_history(tmp_path: Path) -> None:
    selection = build()
    other = build(config=la.AuditSelectionConfig(seed="another-synthetic-seed"))
    path = tmp_path / "d.jsonl"
    save(path, other)
    with pytest.raises(la.LabelAuditError):
        la.summarize_audit(selection, la.parse_decisions(path.read_bytes()))


def test_module_imports_no_heavy_libraries() -> None:
    import subprocess

    code = (
        "import sys\n"
        "import secondlook.label_audit\n"
        "for name in ('torch', 'transformers', 'duckdb'):\n"
        "    assert name not in sys.modules, name\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr
