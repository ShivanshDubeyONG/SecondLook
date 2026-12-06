"""Tests for secondlook.matching_sensitivity.

Every question ID, alias, answer, feature value and judgement here is SYNTHETIC and
invented for these tests. Nothing here feeds reported results.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from secondlook import matching_sensitivity as ms
from secondlook.evaluation import FEATURE_FIELDS, TIMING_FIELDS, EvaluationRecord, tie_aware_auroc
from secondlook.matching import MatchingError, match_answer_aliases

REPOSITORY = Path(__file__).resolve().parents[1]
RUN = "synthetic-sensitivity-run"


def r(rule: str, prediction: str, *aliases: str) -> ms.RuleResult:
    return ms.evaluate_rule(rule, prediction, list(aliases))


# --- rule behaviour -----------------------------------------------------------------------------


def test_exact_matches_production_for_every_rule() -> None:
    for rule in ms.RULES:
        result = r(rule, "The Alpha!", "beta", "alpha")
        assert result.matched and result.alias_index == 1
        assert result.direction == ms.EXACT_DIRECTION
        assert result.normalized_prediction == "alpha" and result.normalized_alias == "alpha"
        assert result.contained_span == (0, 1) and result.extra_token_count == 0
    assert r(ms.GUARDED, "alpha", "alpha").guard == ms.GUARD_EXACT
    assert r(ms.FORWARD, "alpha", "alpha").guard == ms.GUARD_NOT_APPLICABLE


def test_exact_rule_never_uses_containment() -> None:
    result = r(ms.EXACT, "alpha bravo", "alpha")
    assert not result.matched and result.label == "incorrect"
    assert result.to_dict()["direction"] is None


def test_forward_containment() -> None:
    result = r(ms.FORWARD, "Captain Alpha Bravo here", "alpha bravo")
    assert result.matched and result.direction == ms.ALIAS_IN_PREDICTION
    assert result.contained_span == (1, 3)
    assert result.contained_token_count == 2 and result.extra_token_count == 2
    assert result.contained_alphanumeric_chars == len("alphabravo")
    assert not r(ms.FORWARD, "alpha", "alpha bravo").matched  # forward only


def test_reverse_containment_only_in_symmetric_rules() -> None:
    for rule in (ms.SYMMETRIC, ms.GUARDED):
        result = r(rule, "Bravo", "Alpha Bravo Charlie")
        assert result.matched and result.direction == ms.PREDICTION_IN_ALIAS
        assert result.contained_span == (1, 2) and result.extra_token_count == 2


def test_non_contiguous_tokens_do_not_match() -> None:
    assert not r(ms.SYMMETRIC, "alpha charlie", "alpha bravo charlie").matched
    assert not r(ms.SYMMETRIC, "alpha bravo charlie", "alpha charlie").matched
    assert ms.find_contiguous(["a", "c"], ["a", "b", "c"]) is None
    assert ms.find_contiguous(["b", "c"], ["a", "b", "c", "b", "c"]) == 1


def test_substring_inside_a_token_does_not_match() -> None:
    assert not r(ms.SYMMETRIC, "alphabet", "alpha").matched
    assert not r(ms.SYMMETRIC, "alpha", "alphabet soup").matched
    assert not r(ms.FORWARD, "Kingston", "king").matched


def test_alias_order_and_first_qualifying_alias() -> None:
    result = r(ms.SYMMETRIC, "alpha bravo", "zulu", "bravo", "alpha")
    assert result.alias_index == 1 and result.normalized_alias == "bravo"
    # an exact alias takes precedence over an earlier containment alias
    result = r(ms.SYMMETRIC, "alpha bravo", "alpha", "Alpha-Bravo")
    assert result.alias_index == 1 and result.direction == ms.EXACT_DIRECTION
    # a guard-rejected alias is skipped and recorded; a later alias can still qualify
    result = r(ms.GUARDED, "ab cd efgh", "ab", "efgh")
    assert result.matched and result.alias_index == 1
    assert [g.alias_index for g in result.guard_rejections] == [0]
    assert result.guard_rejections[0].reason == ms.GUARD_TOO_FEW_ALNUM


def test_guard_alphanumeric_character_count() -> None:
    assert not r(ms.GUARDED, "abc", "abc defg").matched
    rejected = r(ms.GUARDED, "abc", "abc defg")
    assert rejected.guard == ms.GUARD_TOO_FEW_ALNUM
    assert r(ms.GUARDED, "abcd", "abcd efgh").matched  # exactly four
    assert r(ms.GUARDED, "ab 12", "ab 12 efgh").matched  # digits count, across tokens
    assert r(ms.GUARDED, "é+ x", "é+ x more").guard == ms.GUARD_TOO_FEW_ALNUM  # "+" not alnum
    assert r(ms.SYMMETRIC, "abc", "abc defg").matched  # unguarded rule accepts


def test_guard_extra_token_limit() -> None:
    assert r(ms.GUARDED, "alpha", "alpha b c d").matched  # three extra
    result = r(ms.GUARDED, "alpha", "alpha b c d e")  # four extra
    assert not result.matched and result.guard == ms.GUARD_TOO_MANY_EXTRA
    assert r(ms.GUARDED, "x", "x b c d e").guard == ms.GUARD_BOTH
    assert r(ms.GUARDED, "zulu", "alpha").guard == ms.GUARD_NO_CONTAINMENT
    assert r(ms.FORWARD, "alpha b c d e f g", "alpha").matched


def test_empty_prediction_never_matches() -> None:
    for prediction in ("", "   ", "the", "...", "An"):
        for rule in ms.RULES:
            result = r(rule, prediction, "alpha", "the alpha")
            assert not result.matched and result.normalized_prediction == ""


def test_invalid_aliases_are_rejected_like_production() -> None:
    for aliases in (["alpha", "   "], ["the"], ["?!"], []):
        with pytest.raises(MatchingError):
            match_answer_aliases("alpha", aliases)
        for rule in ms.RULES:
            with pytest.raises(MatchingError):
                ms.evaluate_rule(rule, "alpha", aliases)
    with pytest.raises(MatchingError):
        ms.evaluate_rule(ms.SYMMETRIC, "alpha", "alpha")
    with pytest.raises(ms.MatchingSensitivityError):
        ms.evaluate_rule("unknown_rule", "alpha", ["alpha"])


FULLWIDTH_ALPHA = "".join(chr(0xFF21 + ord(c) - ord("A")) for c in "ALPHA")


def test_unicode_normalization_is_inherited_from_d29() -> None:
    # NFKC fullwidth letters, casefolding, punctuation as separators, articles dropped
    result = r(ms.FORWARD, FULLWIDTH_ALPHA + "-Bravo, the CAFÉ!", "Café")
    assert result.matched and result.normalized_prediction == "alpha bravo café"
    assert r(ms.FORWARD, "Straße Nord", "STRASSE").matched  # casefold ß -> ss
    assert r(ms.SYMMETRIC, "C#", "C sharp").direction == ms.PREDICTION_IN_ALIAS  # "#" is P*


def test_production_matcher_output_is_unchanged() -> None:
    before = match_answer_aliases("alpha bravo", ["alpha"]).to_dict()
    ms.evaluate_rules("alpha bravo", ["alpha"])
    assert match_answer_aliases("alpha bravo", ["alpha"]).to_dict() == before
    assert before["label"] == "incorrect"


def test_containment_profile_reports_every_alias() -> None:
    profile = ms.containment_profile("alpha bravo", ["alpha", "alpha bravo charlie", "zulu"])
    assert profile == {ms.ALIAS_IN_PREDICTION: [0], ms.PREDICTION_IN_ALIAS: [1]}


def test_rule_result_consistency_is_checked() -> None:
    with pytest.raises(ms.MatchingSensitivityError):
        ms.RuleResult(ms.EXACT, True, None, None, "a", None, None, None, None, None, "x")


# --- synthetic pilot ----------------------------------------------------------------------------

# SYNTHETIC: (question ID, prediction, aliases, mean_nll, cluster_count, share, judgement)
ROWS: list[tuple[str, str, tuple[str, ...], float, int, float, str]] = [
    ("syn-1", "Alpha", ("Alpha",), 0.1, 1, 1.0, "acceptable"),  # exact
    ("syn-2", "Bravo Charlie Team", ("Bravo Charlie",), 0.9, 1, 1.0, "acceptable"),  # forward
    ("syn-3", "Delta", ("Delta Echo Foxtrot",), 0.3, 2, 0.6, "unacceptable"),  # reverse
    ("syn-4", "Go", ("Go Kart",), 0.4, 3, 0.4, "ambiguous"),  # reverse, few alnum
    ("syn-5", "Zorbex Quandle", ("Vimtrop",), 0.5, 4, 0.4, "unacceptable"),  # none
    ("syn-6", "Kilo", ("Kilo Lima Mike November Oscar",), 0.6, 5, 0.2, "acceptable"),  # 4 extra
]
STRATA = ["exact_correct", "alias_overlap_incorrect", "alias_overlap_incorrect"]
STRATA += ["alias_overlap_incorrect", "other_incorrect", "alias_overlap_incorrect"]


def _record(ordinal: int, row: tuple[str, str, tuple[str, ...], float, int, float, str]) -> Any:
    qid, prediction, aliases, nll, clusters, share, _ = row
    match = match_answer_aliases(prediction, aliases)
    values: dict[str, Any] = dict.fromkeys((*FEATURE_FIELDS, *TIMING_FIELDS), 0.0)
    values |= {
        "mean_nll": nll,
        "logprob_p10": -nll,
        "mean_token_entropy": nll,
        "answer_token_count": 2,
        "minimum_selected_probability_diagnostic": 1 - nll,
        "primary_is_truncated": ordinal == 1,
        "sample_semantic_entropy": nll,
        "dominant_cluster_share": share,
        "cluster_count": clusters,
        "truncated_sample_count": 0,
        "primary_matches_largest_cluster": True,
    }
    return EvaluationRecord(
        evaluation_run_id=RUN,
        ordinal=ordinal,
        question_id=qid,
        analysis_id=f"analysis-{ordinal}",
        analysis_status="complete",
        failed_stage=None,
        failure_reason_code=None,
        primary_answer_text=prediction,
        correctness_label=match.label,
        matched_alias_index=match.matched_alias_index,
        usable_alias_count=len(aliases),
        features=tuple((name, values[name]) for name in (*FEATURE_FIELDS, *TIMING_FIELDS)),
    )


EXPECT = ms.InputExpectations(
    evaluation_run_id=RUN,
    audit_selection_id="0" * 64,
    decisions_sha256="1" * 64,
    record_count=len(ROWS),
    decision_count=len(ROWS),
    reviewer_groups=(("1-2", "Assistant-A"), ("3-6", "Assistant-B")),
)


def _inputs() -> tuple[dict[str, ms.PilotItem], list[Any], list[ms.AuditRow]]:
    pilot = {
        row[0]: ms.PilotItem(row[0], row[2], "FreeForm" if i % 2 else "WikipediaEntity")
        for i, row in enumerate(ROWS)
    }
    records = [_record(i, row) for i, row in enumerate(ROWS)]
    audit = [
        ms.AuditRow(
            position=i + 1,
            question_id=row[0],
            stratum=STRATA[i],
            automatic_label=records[i].correctness_label,
            judgement=row[6],
            reviewer_group=EXPECT.group_of(i + 1),
        )
        for i, row in enumerate(ROWS)
    ]
    return pilot, records, audit


def _analyze() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pilot, records, audit = _inputs()
    return ms.analyze(pilot, records, audit, evaluation_run_id=RUN, expectations=EXPECT)


def test_full_pilot_changed_label_counts() -> None:
    aggregate, details = _analyze()
    full = aggregate["full_pilot"]
    assert [full[rule]["labelled_correct"] for rule in ms.RULES] == [1, 2, 5, 3]
    assert [full[rule]["changed_from_exact"] for rule in ms.RULES] == [0, 1, 4, 2]
    assert full[ms.SYMMETRIC]["changed_direction_counts"] == {
        "exact": 0,
        "alias_in_prediction": 1,
        "prediction_in_alias": 3,
    }
    assert full[ms.GUARDED]["guard_rejected_records_unmatched"] == 2
    assert full[ms.GUARDED]["guard_rejection_reasons_unmatched"] == {
        ms.GUARD_TOO_FEW_ALNUM: 1,
        ms.GUARD_TOO_MANY_EXTRA: 1,
    }
    assert full[ms.FORWARD]["changed_primary_truncated"] == 1
    assert full[ms.FORWARD]["changed_full_agreement"] == 1
    assert full[ms.SYMMETRIC]["changed_cluster_count_distribution"] == {
        "1": 1,
        "2": 1,
        "3": 1,
        "5": 1,
    }
    assert full[ms.FORWARD]["changed_question_ids_sha256"] == ms.question_ids_digest(["syn-2"])
    assert len(details) == len(ROWS)
    risk = aggregate["risk_categories_among_changed"][ms.SYMMETRIC]
    assert risk["forward_only_containment"] == 1 and risk["reverse_only_containment"] == 3
    assert risk["single_token_contained_sequence"] == 3
    assert risk["more_than_three_extra_tokens"] == 1
    assert risk["fewer_than_four_alphanumeric_characters"] == 1
    assert risk["exact_incorrect_all_samples_agree"] == 1
    assert risk["exact_incorrect_multiple_semantic_clusters"] == 3


def test_audit_confusion_counts_and_ambiguous_exclusion() -> None:
    aggregate, _ = _analyze()
    overall = {rule: aggregate["audit_comparison"][rule]["overall"] for rule in ms.RULES}
    assert all(o["binary_compared"] == 5 and o["items"] == 6 for o in overall.values())
    assert [o["agreement"] for o in overall.values()] == [3, 4, 4, 3]
    s = overall[ms.SYMMETRIC]
    assert (
        s["candidate_positive_llm_acceptable"],
        s["candidate_positive_llm_unacceptable"],
        s["candidate_negative_llm_acceptable"],
        s["candidate_negative_llm_unacceptable"],
    ) == (3, 1, 0, 1)
    assert s["candidate_positive"] + s["candidate_negative"] == 5
    assert s["not_binary"]["ambiguous"] == {
        "items": 1,
        "candidate_positive": 1,
        "candidate_negative": 0,
    }
    assert overall[ms.GUARDED]["not_binary"]["ambiguous"]["candidate_negative"] == 1
    assert overall[ms.EXACT]["agreement_rate"] == pytest.approx(3 / 5)
    strata = aggregate["audit_comparison"][ms.SYMMETRIC]["by_stratum"]
    assert strata["alias_overlap_incorrect"]["binary_compared"] == 3
    assert overall[ms.GUARDED]["guard_rejected_items_unmatched"] == 2


def test_provenance_split_is_reported_separately() -> None:
    aggregate, _ = _analyze()
    groups = aggregate["audit_comparison"][ms.FORWARD]["by_reviewer_group"]
    assert list(groups) == ["positions_1-2_Assistant-A", "positions_3-6_Assistant-B"]
    assert groups["positions_1-2_Assistant-A"]["agreement"] == 2
    assert groups["positions_3-6_Assistant-B"]["binary_compared"] == 3
    assert EXPECT.group_of(2) == "positions_1-2_Assistant-A"
    with pytest.raises(ms.MatchingSensitivityError):
        EXPECT.group_of(7)


def test_auroc_recomputation_and_delta() -> None:
    aggregate, _ = _analyze()
    _, records, _ = _inputs()
    exact = aggregate["auroc_sensitivity"][ms.EXACT]
    direct = tie_aware_auroc(
        [r.feature_map["mean_nll"] for r in records], [r.is_incorrect is True for r in records]
    )
    assert exact["features"]["mean_nll"]["auroc"] == direct == 1.0
    assert exact["class_counts"] == {"incorrect": 5, "correct": 1}
    forward = aggregate["auroc_sensitivity"][ms.FORWARD]["features"]["mean_nll"]
    assert forward["auroc"] == pytest.approx(0.5)
    assert forward["delta_from_exact"] == pytest.approx(-0.5)
    disagreement = exact["features"]["semantic_disagreement"]
    assert disagreement["source_feature"] == "dominant_cluster_share"
    assert disagreement["auroc"] == tie_aware_auroc(
        [1 - r.feature_map["dominant_cluster_share"] for r in records],
        [r.is_incorrect is True for r in records],
    )


def test_missing_class_is_reported_unavailable() -> None:
    pilot, records, audit = _inputs()
    only = [records[4]]
    expect = ms.InputExpectations(
        evaluation_run_id=RUN, record_count=1, reviewer_groups=EXPECT.reviewer_groups
    )
    aggregate, _ = ms.analyze(
        {"syn-5": pilot["syn-5"]}, only, [audit[4]], evaluation_run_id=RUN, expectations=expect
    )
    for rule in ms.RULES:
        feature = aggregate["auroc_sensitivity"][rule]["features"]["mean_nll"]
        assert feature["auroc"] is None and feature["delta_from_exact"] is None
        assert feature["unavailable_reason"] == "no_correct_records"


def test_output_is_deterministic() -> None:
    first = ms.artifact_bytes(*_analyze())
    second = ms.artifact_bytes(*_analyze())
    assert first == second
    aggregate, _ = _analyze()
    assert ms.render_markdown(aggregate, "f" * 64) == ms.render_markdown(aggregate, "f" * 64)


def test_tracked_report_has_no_protected_content() -> None:
    aggregate, _ = _analyze()
    text = ms.render_markdown(aggregate, "f" * 64)
    for qid, prediction, aliases, *_ in ROWS:
        assert qid not in text and prediction not in text
        for alias in aliases:
            assert alias not in text
    assert "not human ground truth" in text and "remains the only authoritative" in text
    assert "No candidate rule was selected" in text and "oversampled" in text
    assert "No validation or test record was used" in text
    assert "/Users/" not in text and ":\\" not in text


def test_identity_mismatches_are_rejected() -> None:
    pilot, records, audit = _inputs()
    with pytest.raises(ms.MatchingSensitivityError, match="run ID"):
        ms.analyze(pilot, records, audit, evaluation_run_id="other", expectations=EXPECT)
    with pytest.raises(ms.MatchingSensitivityError, match="expected 6"):
        ms.analyze(pilot, records[:5], audit, evaluation_run_id=RUN, expectations=EXPECT)
    # the ledger says correct (matched a different alias list) but the pilot aliases disagree
    stored = ("syn-2", "Bravo Charlie Team", ("Bravo Charlie Team",), 0.0, 1, 1.0, "")
    tampered = [records[0], _record(1, stored)]
    with pytest.raises(ms.MatchingSensitivityError, match="reproduce"):
        ms.analyze(
            {k: pilot[k] for k in ("syn-1", "syn-2")},
            tampered,
            [],
            evaluation_run_id=RUN,
            expectations=ms.InputExpectations(evaluation_run_id=RUN, record_count=2),
        )
    wrong_label = [*audit[:1], ms.AuditRow(2, "syn-2", "x", "correct", "acceptable", "g")]
    with pytest.raises(ms.MatchingSensitivityError, match="hidden label"):
        ms.analyze(pilot, records, wrong_label, evaluation_run_id=RUN, expectations=EXPECT)


def _provenance(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "synthetic",
        "audit_selection_id": EXPECT.audit_selection_id,
        "review_mode": "llm_assisted_exploratory",
        "reviewers_by_position": [
            {"positions": "1-2", "reviewer": "Assistant-A"},
            {"positions": "3-6", "reviewer": "Assistant-B"},
        ],
        "human_ground_truth": False,
        "ground_truth_statement": "synthetic",
        "external_verification_used": False,
        "external_verification_statement": "synthetic",
        "decisions_file_sha256": EXPECT.decisions_sha256,
        "completed_at_utc": "2026-01-01T00:00:00Z",
    }
    return base | changes


def test_provenance_validation() -> None:
    ms.validate_provenance(_provenance(), EXPECT, EXPECT.decisions_sha256)
    bad = [
        _provenance(human_ground_truth=True),
        _provenance(external_verification_used=True),
        _provenance(review_mode="human"),
        _provenance(audit_selection_id="2" * 64),
        _provenance(decisions_file_sha256="3" * 64),
        _provenance(reviewers_by_position=[{"positions": "1-6", "reviewer": "Assistant-A"}]),
        _provenance(extra_field=1),
    ]
    for provenance in bad:
        with pytest.raises(ms.MatchingSensitivityError):
            ms.validate_provenance(provenance, EXPECT, EXPECT.decisions_sha256)
    with pytest.raises(ms.MatchingSensitivityError):
        ms.validate_provenance(_provenance(decisions_file_sha256="4" * 64), EXPECT, "4" * 64)
    gap = ms.InputExpectations(decision_count=6, reviewer_groups=(("1-2", "A"), ("4-6", "B")))
    with pytest.raises(ms.MatchingSensitivityError, match="cover"):
        ms.validate_provenance(
            _provenance(
                audit_selection_id=gap.audit_selection_id,
                decisions_file_sha256=gap.decisions_sha256,
                reviewers_by_position=[
                    {"positions": "1-2", "reviewer": "A"},
                    {"positions": "4-6", "reviewer": "B"},
                ],
            ),
            gap,
            gap.decisions_sha256,
        )


def test_position_range_parsing() -> None:
    assert ms.parse_position_range("6-80") == (6, 80)
    for text in ("0-3", "5-4", "1", "a-b", "1-2-3"):
        with pytest.raises(ms.MatchingSensitivityError):
            ms.parse_position_range(text)


def test_module_imports_no_model_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import secondlook.matching_sensitivity\n"
            "for name in ('torch', 'transformers', 'duckdb'):\n"
            "    assert name not in sys.modules, name\n",
        ],
        cwd=REPOSITORY / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
