"""Tests for secondlook.state_policy. All scores, targets and shares are SYNTHETIC."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from typing import Any

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import binom

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import state_policy as sp

HEX = "ab" * 32


def arrays(z: list[float], y: list[int], agree: list[bool] | None = None) -> tuple[Any, Any, Any]:
    guard = [True] * len(z) if agree is None else agree
    return (
        np.array(z, dtype=np.float64),
        np.array(y, dtype=np.int64),
        np.array(guard, dtype=np.bool_),
    )


# --- exact binomial bounds --------------------------------------------------------------------


@pytest.mark.parametrize(("errors", "size"), [(0, 10), (3, 40), (17, 97), (95, 100), (1, 1)])
def test_clopper_pearson_bounds_solve_the_binomial_tail_equations(errors: int, size: int) -> None:
    upper = sp.clopper_pearson_upper(errors, size, 0.025)
    lower = sp.clopper_pearson_lower(errors, size, 0.025)
    if errors < size:
        assert binom.cdf(errors, size, upper) == pytest.approx(0.025, abs=1e-10)
    else:
        assert upper == 1.0
    if errors > 0:
        assert binom.sf(errors - 1, size, lower) == pytest.approx(0.025, abs=1e-10)
    else:
        assert lower == 0.0
    assert lower <= errors / size <= upper


def test_clopper_pearson_closed_forms_and_input_checks() -> None:
    assert sp.clopper_pearson_upper(0, 15) == pytest.approx(1 - 0.025 ** (1 / 15), abs=1e-14)
    assert sp.clopper_pearson_lower(36, 36) == pytest.approx(0.025 ** (1 / 36), abs=1e-14)
    # a high-risk group of 35 all-incorrect answers cannot reach 0.90; 36 can
    assert sp.clopper_pearson_lower(35, 35) < 0.90 <= sp.clopper_pearson_lower(36, 36)
    for bad in [(-1, 5), (6, 5), (0, 0), (True, 5)]:
        with pytest.raises(sp.StatePolicyError):
            sp.clopper_pearson_upper(*bad)
    with pytest.raises(sp.StatePolicyError):
        sp.clopper_pearson_lower(1, 5, 0.5)


# --- candidates -------------------------------------------------------------------------------


def test_coverage_uses_the_guarded_group_when_agreement_removes_low_scores() -> None:
    n = 1000
    z = np.linspace(-5.0, 5.0, n)
    y = np.zeros(n, dtype=np.int64)
    agree = np.ones(n, dtype=np.bool_)
    agree[:200] = False  # the 200 lowest scores are not unanimous
    candidates, end = sp.consistent_candidates(z, y, agree)
    first = candidates[0]
    assert first.requested == 25 and first.required_size == 25 and first.size == 25
    # the threshold is the 25th guarded score, not the 25th score overall
    assert first.threshold == z[224] and first.threshold > z[24]
    assert all(c.size >= c.required_size for c in candidates)
    assert all(c.size == -(-c.requested * n // 1000) for c in candidates)
    assert end == sp.STOP_GRID_EXHAUSTED and candidates[-1].requested == 500


def test_tied_scores_crossing_a_coverage_boundary_are_all_included() -> None:
    n = 400
    z = np.arange(n, dtype=np.float64)
    z[5:15] = 5.0  # ten tied scores straddle the first required size, ceil(0.025 * 400) = 10
    y = np.zeros(n, dtype=np.int64)
    candidates, _ = sp.consistent_candidates(z, y, np.ones(n, dtype=np.bool_))
    first = candidates[0]
    assert first.required_size == 10 and first.threshold == 5.0 and first.size == 15
    group = (z <= first.threshold).sum()
    assert group == first.size  # every tied record is in the group
    high, _ = sp.high_risk_candidates(z[::-1].copy(), y, None)
    assert all((z[::-1] >= c.threshold).sum() == c.size for c in high)


def test_repeated_candidate_groups_are_tested_once() -> None:
    n = 200
    z = np.concatenate([np.full(50, -1.0), np.linspace(0.0, 1.0, 150)])
    y = np.zeros(n, dtype=np.int64)
    candidates, _ = sp.consistent_candidates(z, y, np.ones(n, dtype=np.bool_))
    # requested sizes 5 .. 50 all fall in the 50-way tie: one candidate, not ten
    assert candidates[0].size == 50 and candidates[0].requested == 25
    assert candidates[1].size > 50
    assert len({c.threshold for c in candidates}) == len(candidates)
    result = sp.select_thresholds(z, y, np.ones(n, dtype=np.bool_))
    assert len(result.consistent.tested) == len(candidates)


def test_empty_guarded_state_when_too_few_unanimous_records() -> None:
    z, y, agree = arrays([float(i) for i in range(400)], [0] * 400, [False] * 395 + [True] * 5)
    candidates, end = sp.consistent_candidates(z, y, agree)
    assert candidates == [] and end == sp.STOP_NO_GROUP  # ceil(0.025 * 400) = 10 > 5
    result = sp.select_thresholds(z, y, agree)
    assert result.consistent.accepted is None and result.consistent.threshold is None
    assert result.consistent.stop_reason == sp.STOP_NO_GROUP


def test_high_risk_state_can_exist_when_the_lower_risk_state_is_empty() -> None:
    n = 1000
    z = np.linspace(-3.0, 3.0, n)
    y = np.ones(n, dtype=np.int64)  # every answer incorrect
    result = sp.select_thresholds(z, y, np.ones(n, dtype=np.bool_))
    assert result.consistent.accepted is None
    assert result.consistent.stop_reason == sp.STOP_FIRST_FAILURE
    assert len(result.consistent.tested) == 1  # nothing after the first failure
    assert result.high_risk.accepted is not None
    assert result.high_risk.accepted.requested == 90  # the whole grid passed
    assert result.high_risk.stop_reason == sp.STOP_GRID_EXHAUSTED


def test_high_risk_sequence_stops_before_overlapping_the_lower_risk_group() -> None:
    n = 1000
    z = np.linspace(-3.0, 3.0, n)
    y = np.ones(n, dtype=np.int64)  # SYNTHETIC: every answer wrong
    low, _ = sp.consistent_candidates(z, y, np.ones(n, dtype=np.bool_))
    t_low = low[-1].threshold  # the 50% lower-risk group
    assert low[-1].requested == 500 and (z <= t_low).sum() == 500
    high, end = sp.high_risk_candidates(z, y, t_low)
    full, full_end = sp.high_risk_candidates(z, y, None)
    assert full_end == sp.STOP_GRID_EXHAUSTED and full[-1].requested == 90
    assert end == sp.STOP_OVERLAP and len(high) < len(full)
    assert all(c.threshold > t_low for c in high)
    assert high[-1].size <= 500  # the groups are disjoint
    # through select_thresholds: a lower group of half the records, then high risk above it
    y2 = np.zeros(n, dtype=np.int64)
    y2[n // 2 :] = 1
    selection = sp.select_thresholds(z, y2, np.ones(n, dtype=np.bool_))
    lo, hi = selection.consistent.threshold, selection.high_risk.threshold
    assert lo is not None and hi is not None and hi > lo
    assert selection.consistent.accepted is not None
    assert selection.consistent.accepted.requested == 500
    assert selection.high_risk.stop_reason in (sp.STOP_OVERLAP, sp.STOP_FIRST_FAILURE)
    states = [
        sp.assign_state("complete", float(v), 1.0, consistent_threshold=lo, high_risk_threshold=hi)
        for v in z
    ]
    consistent = {i for i, s in enumerate(states) if s == sp.CONSISTENT}
    high_risk = {i for i, s in enumerate(states) if s == sp.HIGH_RISK}
    assert consistent and high_risk and not consistent & high_risk


@pytest.mark.parametrize(
    ("low_fails", "high_fails"), list(itertools.product([False, True], repeat=2))
)
def test_every_first_step_failure_combination(low_fails: bool, high_fails: bool) -> None:
    n = 1000
    z = np.linspace(-3.0, 3.0, n)
    y = np.zeros(n, dtype=np.int64)
    y[n // 2 :] = 1
    if low_fails:
        y[:25] = 1  # the first lower-risk group is all wrong
    if high_fails:
        y[-50:] = 0  # the first high-risk group is all right
    result = sp.select_thresholds(z, y, np.ones(n, dtype=np.bool_))
    for family, fails in ((result.consistent, low_fails), (result.high_risk, high_fails)):
        if fails:
            assert family.accepted is None and family.threshold is None
            assert len(family.tested) == 1 and family.stop_reason == sp.STOP_FIRST_FAILURE
            assert family.tested[0][2] is False
        else:
            assert family.accepted is not None and family.tested[0][2] is True
    states = {
        sp.assign_state(
            "complete",
            float(v),
            1.0,
            consistent_threshold=result.consistent.threshold,
            high_risk_threshold=result.high_risk.threshold,
        )
        for v in z
    }
    assert (sp.CONSISTENT in states) is not low_fails
    assert (sp.HIGH_RISK in states) is not high_fails


def test_fixed_sequence_never_examines_a_candidate_after_the_first_failure() -> None:
    candidates = [sp.Candidate(i, i, float(i), 10, e) for i, e in enumerate([0, 0, 9, 0, 0])]
    seen: list[int] = []

    def bound(errors: int, size: int) -> float:
        seen.append(errors)
        return errors / size

    result = sp.run_fixed_sequence(
        "consistent", candidates, bound, lambda b: b <= 0.5, ended_early="grid_exhausted"
    )
    assert seen == [0, 0, 9]  # the two later passing candidates are never examined
    assert result.accepted == candidates[1] and result.stop_reason == sp.STOP_FIRST_FAILURE
    assert [t[2] for t in result.tested] == [True, True, False]


def test_targets_and_grids_are_frozen() -> None:
    assert sp.ALPHA_PER_CLAIM == 0.025 and sp.JOINT_CONFIDENCE == 0.95
    assert sp.CONSISTENT_MAX_ERROR_UPPER_BOUND == 0.25
    assert sp.HIGH_RISK_MIN_ERROR_LOWER_BOUND == 0.90
    assert sp.CONSISTENT_GRID_PER_MILLE[0] == 25 and sp.CONSISTENT_GRID_PER_MILLE[-1] == 500
    assert len(sp.CONSISTENT_GRID_PER_MILLE) == 96
    assert tuple(range(5, 91)) == sp.HIGH_RISK_GRID_PERCENT
    assert sp.UI_LABELS == {
        "consistent": "Consistent \u2014 lower risk",
        "uncertain": "Uncertain",
        "high_risk": "High risk \u2014 verify",
        "not_assessed": "Can't tell",
    }
    meanings = " ".join(sp.STATE_MEANINGS.values()).lower()
    assert "does not mean that an individual answer is correct" in meanings
    assert "does not mean that an individual answer is wrong" in meanings


# --- states -----------------------------------------------------------------------------------


def test_state_assignment_invariants() -> None:
    def state(
        status: str, z: float | None, share: float | None, lo: Any = 0.0, hi: Any = 2.0
    ) -> str:
        return sp.assign_state(status, z, share, consistent_threshold=lo, high_risk_threshold=hi)

    assert state("cant_tell", None, None) == sp.NOT_ASSESSED
    assert state("complete", -1.0, 1.0) == sp.CONSISTENT
    assert state("complete", 0.0, 1.0) == sp.CONSISTENT  # ties at the threshold included
    assert state("complete", -1.0, 0.8) == sp.UNCERTAIN  # guard: not unanimous
    assert state("complete", 1.0, 1.0) == sp.UNCERTAIN
    assert state("complete", 2.0, 0.4) == sp.HIGH_RISK  # ties included; no guard
    assert state("complete", 5.0, 1.0, lo=None) == sp.HIGH_RISK
    assert state("complete", -5.0, 1.0, lo=None, hi=None) == sp.UNCERTAIN
    for bad in [
        ("cant_tell", 1.0, None),
        ("complete", None, 1.0),
        ("complete", float("nan"), 1.0),
        ("complete", 1.0, None),
        ("complete", 1.0, 0.0),
        ("complete", 1, 1.0),
        ("failed", None, None),
    ]:
        with pytest.raises(sp.StatePolicyError):
            state(*bad)
    with pytest.raises(sp.StatePolicyError, match="exceed"):
        state("complete", 1.0, 1.0, lo=2.0, hi=2.0)


# --- artifact ---------------------------------------------------------------------------------


def calibrator(slope: float = 1.2, intercept: float = 0.3) -> dict[str, Any]:
    """An invented token-only calibrator body that passes schema validation."""
    body: dict[str, Any] = {
        "schema_version": cal.CALIBRATOR_SCHEMA_VERSION,
        "protocol_version": cal.PROTOCOL_VERSION,
        "protocol_id": cal.FROZEN_PROTOCOL_ID,
        "method": cb.TOKEN,
        "input": "combiner_raw_logit",
        "combiner_protocol_id": "b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4",
        "combiner_artifact_sha256": cal.FROZEN_COMBINERS[cb.TOKEN][0],
        "combiner_file_sha256": cal.FROZEN_COMBINERS[cb.TOKEN][1],
        "training_run_id": "e0f05a53a636f0d4901189cbfa3aae746975b68d662e494768c459513e4be195",
        "calibration_run_id": "1" * 64,
        "eligible_data_digest": "2" * 64,
        "slope": slope,
        "intercept": intercept,
        "n_fit": 300,
        "n_correct": 100,
        "n_incorrect": 200,
        "n_iter": 5,
        "class_order": [dict(e) for e in cb.CLASS_ORDER],
        "positive_class": dict(cb.POSITIVE_CLASS),
        "solver_configuration": cal.solver_configuration(),
        "package_versions": dict(cb.REQUIRED_PACKAGE_VERSIONS),
    }
    body["artifact_sha256"] = cal._artifact_hash(body)
    return cal.validate_calibrator_artifact(body)


def policy(z: Any = None, y: Any = None) -> tuple[dict[str, Any], dict[str, Any], str]:
    n = 1000
    z = np.linspace(-3.0, 3.0, n) if z is None else z
    if y is None:
        y = np.zeros(n, dtype=np.int64)
        y[n // 2 :] = 1
    token = calibrator()
    file_hash = hashlib.sha256(cal.calibrator_artifact_bytes(token)).hexdigest()
    selection = sp.select_thresholds(z, y, np.ones(z.size, dtype=np.bool_))
    built = sp.build_policy_artifact(selection, calibrator=token, calibrator_file_sha256=file_hash)
    return built, token, file_hash


def resign(data: dict[str, Any]) -> dict[str, Any]:
    data["artifact_sha256"] = sp._artifact_hash(data)
    return data


def test_policy_artifact_round_trip_links_and_holds_no_record_data() -> None:
    built, token, file_hash = policy()
    data = sp.policy_artifact_bytes(built)
    loaded = sp.load_policy_artifact(
        data,
        calibrator=token,
        calibrator_file_sha256=file_hash,
        expected_protocol_id=cal.FROZEN_PROTOCOL_ID,
    )
    assert loaded == built and data.endswith(b"\n") and b"\r" not in data
    assert loaded["calibrator_artifact_sha256"] == token["artifact_sha256"]
    assert loaded["combiner_artifact_sha256"] == cal.FROZEN_COMBINERS[cb.TOKEN][0]
    for name in ("consistent", "high_risk"):
        family = loaded[name]
        assert family["probability_at_threshold"] == float(
            expit(token["slope"] * family["threshold_z"] + token["intercept"])
        )
    assert loaded["consistent"]["threshold_z"] < loaded["high_risk"]["threshold_z"]
    text = data.decode("utf-8")
    for forbidden in ("question", "alias", "answer_text", "C:\\", "/Users/", "created_at"):
        assert forbidden not in text
    assert set(json.loads(text)) == sp.POLICY_KEYS


def test_empty_states_serialize_as_null() -> None:
    n = 1000
    built, _, _ = policy(np.linspace(-3.0, 3.0, n), np.ones(n, dtype=np.int64))
    assert built["consistent"]["threshold_z"] is None and built["consistent"]["achieved"] is None
    assert built["consistent"]["probability_at_threshold"] is None
    assert built["high_risk"]["threshold_z"] is not None


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(policy_version="other"),
        lambda d: d.update(method="combined"),
        lambda d: d.update(alpha_per_claim=0.05),
        lambda d: d.update(n_determinate=0),
        lambda d: d["consistent"].update(target=0.3),
        lambda d: d["consistent"].update(agreement_guard=None),
        lambda d: d["high_risk"].update(threshold_z=-10.0),
        lambda d: d["high_risk"].update(probability_at_threshold=None),
        lambda d: d["consistent"].update(stop_reason="relaxed"),
        lambda d: d["consistent"]["achieved"].update(errors=10_000),
        lambda d: d.update(states=[]),
        lambda d: d.update(package_versions={"numpy": "0"}),
        lambda d: d.update(calibrator_artifact_sha256="Z" * 64),
        lambda d: d.update(created_at="2026-12-08"),
    ],
)
def test_invalid_policy_artifacts_are_refused(change: Any) -> None:
    built, _, _ = policy()
    data = json.loads(json.dumps(built))
    change(data)
    with pytest.raises(sp.StatePolicyError):
        sp.validate_policy_artifact(resign(data))


def test_policy_links_to_the_exact_calibrator_and_its_file() -> None:
    built, token, _ = policy()
    data = sp.policy_artifact_bytes(built)
    other = calibrator(slope=1.3)
    with pytest.raises(sp.StatePolicyError, match="calibrator"):
        sp.load_policy_artifact(data, calibrator=other)
    with pytest.raises(sp.StatePolicyError, match="file"):
        sp.load_policy_artifact(data, calibrator=token, calibrator_file_sha256="3" * 64)
    with pytest.raises(sp.StatePolicyError, match="token-only"):
        sp.load_policy_artifact(data, calibrator={**token, "method": "combined"})
    with pytest.raises(sp.StatePolicyError, match="protocol"):
        sp.load_policy_artifact(data, expected_protocol_id="4" * 64)
    tampered = json.loads(data)
    tampered["high_risk"]["threshold_z"] += 1e-9
    with pytest.raises(sp.StatePolicyError, match="hash"):
        sp.validate_policy_artifact(tampered)


def test_crlf_or_reformatted_policy_bytes_are_refused() -> None:
    built, token, _ = policy()
    data = sp.policy_artifact_bytes(built)
    with pytest.raises(sp.StatePolicyError, match="canonical"):
        sp.load_policy_artifact(data.replace(b"\n", b"\r\n"), calibrator=token)
    with pytest.raises(sp.StatePolicyError, match="canonical"):
        sp.load_policy_artifact(json.dumps(built, indent=1).encode(), calibrator=token)
    assert sp.policy_artifact_bytes(built) == sp.policy_artifact_bytes(dict(built))


def test_policy_definition_matches_the_constants() -> None:
    definition = sp.policy_definition()
    assert definition["consistent"]["target"] == 0.25
    assert definition["high_risk"]["target"] == 0.90
    assert definition["consistent"]["grid_per_mille"] == [25, 500, 5]
    assert definition["high_risk"]["grid_percent"] == [5, 90, 1]
    assert definition["consistent"]["group"] == "z <= t_low and dominant_cluster_share == 1.0"
    assert [s["risk_state"] for s in definition["states"]] == list(sp.STATES)
    candidate = sp.Candidate(25, 10, 0.5, 12, 1)
    assert dataclasses.asdict(candidate) == candidate.to_dict()
