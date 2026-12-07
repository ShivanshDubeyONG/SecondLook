"""Answer states and the fixed-sequence state-threshold rule (``CALIBRATION_PROTOCOL.md``, D40).

Policy ``fixed_sequence_clopper_pearson_v1`` for the deployment method (token-only, D39):

- Thresholds are cut-points on the frozen combiner's **raw logit** ``z``. ``z`` is a fixed
  function of the features, computed before any calibration label is seen, and Platt
  scaling with a positive slope is monotone, so a group defined by ``z`` is the same group
  defined by calibrated probability.
- **Consistent (lower risk):** ``z <= t_low`` **and** all five samples in one meaning cluster
  (``dominant_cluster_share == 1.0``). Candidates are tested in a fixed order of increasing
  guarded group size; a candidate passes when the one-sided Clopper-Pearson upper bound on
  its error rate, at alpha 0.025, is at most 0.25. Testing stops at the first failure and no
  later candidate is examined. If the first candidate fails, the state is empty.
- **High risk:** ``z >= t_high``, in a fixed order of increasing group size from the top;
  a candidate passes when the one-sided lower bound on its error rate, at alpha 0.025, is
  at least 0.90. ``t_high > t_low`` is required; the sequence ends where it would overlap.
- **Uncertain:** every other complete analysis. It makes no error promise.
- **Not assessed** ("Can't tell"): exactly the analyses that did not complete.

Each claim is a statement about a group of answers under the sampling and exchangeability
assumptions, with a Bonferroni joint 95% statement across the two claims. It is never a
statement that an individual answer is correct or wrong, and it does not guarantee future
performance. Agreement between samples is evidence of consistency, not of truth.

This module imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import beta

from secondlook import combiner as cb
from secondlook.datasets.triviaqa import canonical_json

__all__ = [
    "AGREEMENT_SHARE",
    "ALPHA_PER_CLAIM",
    "CONSISTENT",
    "CONSISTENT_GRID_PER_MILLE",
    "CONSISTENT_MAX_ERROR_UPPER_BOUND",
    "HIGH_RISK",
    "HIGH_RISK_GRID_PERCENT",
    "HIGH_RISK_MIN_ERROR_LOWER_BOUND",
    "JOINT_CONFIDENCE",
    "NOT_ASSESSED",
    "POLICY_NAME",
    "POLICY_SCHEMA_VERSION",
    "POLICY_VERSION",
    "STATES",
    "UI_LABELS",
    "UNCERTAIN",
    "Candidate",
    "FamilyResult",
    "PolicySelection",
    "StatePolicyError",
    "assign_state",
    "build_policy_artifact",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "consistent_candidates",
    "high_risk_candidates",
    "load_policy_artifact",
    "policy_artifact_bytes",
    "policy_definition",
    "run_fixed_sequence",
    "select_thresholds",
    "validate_policy_artifact",
]

POLICY_NAME: Final = "triviaqa_state_policy_v1"
POLICY_VERSION: Final = "fixed_sequence_clopper_pearson_v1"
POLICY_SCHEMA_VERSION: Final = "secondlook.state_policy.v1"
METHOD: Final = cb.TOKEN
SCORE: Final = "combiner_raw_logit"

ALPHA_PER_CLAIM: Final = 0.025
JOINT_CONFIDENCE: Final = 0.95
CONSISTENT_MAX_ERROR_UPPER_BOUND: Final = 0.25
HIGH_RISK_MIN_ERROR_LOWER_BOUND: Final = 0.90
# Requested coverages as exact integers: 0.025, 0.030, ..., 0.500 and 0.05, 0.06, ..., 0.90.
CONSISTENT_GRID_PER_MILLE: Final = tuple(range(25, 501, 5))
HIGH_RISK_GRID_PERCENT: Final = tuple(range(5, 91, 1))
AGREEMENT_SHARE: Final = 1.0

CONSISTENT: Final = "consistent"
UNCERTAIN: Final = "uncertain"
HIGH_RISK: Final = "high_risk"
NOT_ASSESSED: Final = "not_assessed"
STATES: Final = (CONSISTENT, UNCERTAIN, HIGH_RISK, NOT_ASSESSED)
UI_LABELS: Final[Mapping[str, str]] = {
    CONSISTENT: "Consistent — lower risk",
    UNCERTAIN: "Uncertain",
    HIGH_RISK: "High risk — verify",
    NOT_ASSESSED: "Can't tell",
}
STATE_MEANINGS: Final[Mapping[str, str]] = {
    CONSISTENT: (
        "complete analysis, token-only raw logit z <= consistent threshold and all five samples "
        "in one meaning cluster. Calibration supports a group-level error upper bound under the "
        "sampling and exchangeability assumptions; it does not mean that an individual answer "
        "is correct"
    ),
    UNCERTAIN: "complete analysis in neither other state; no error promise",
    HIGH_RISK: (
        "complete analysis, token-only raw logit z >= high-risk threshold. Calibration supports "
        "a group-level error lower bound under the sampling and exchangeability assumptions; "
        "it does not mean that an individual answer is wrong"
    ),
    NOT_ASSESSED: "the analysis did not complete (pipeline status cant_tell); no risk estimate",
}

# Why a fixed sequence stopped.
STOP_FIRST_FAILURE: Final = "first_failure"
STOP_GRID_EXHAUSTED: Final = "grid_exhausted"
STOP_NO_GROUP: Final = "no_group_of_requested_size"
STOP_OVERLAP: Final = "would_overlap_consistent"
STOP_REASONS: Final = (STOP_FIRST_FAILURE, STOP_GRID_EXHAUSTED, STOP_NO_GROUP, STOP_OVERLAP)

POLICY_KEYS: Final = frozenset(
    {
        "schema_version",
        "policy_name",
        "policy_version",
        "calibration_protocol_version",
        "calibration_protocol_id",
        "method",
        "score",
        "combiner_artifact_sha256",
        "combiner_file_sha256",
        "calibrator_artifact_sha256",
        "calibrator_file_sha256",
        "calibration_run_id",
        "eligible_data_digest",
        "n_determinate",
        "alpha_per_claim",
        "joint_confidence",
        "consistent",
        "high_risk",
        "states",
        "package_versions",
        "artifact_sha256",
    }
)
_FAMILY_KEYS: Final = frozenset(
    {
        "threshold_z",
        "comparison",
        "agreement_guard",
        "probability_at_threshold",
        "bound",
        "target",
        "grid",
        "candidates_tested",
        "stop_reason",
        "achieved",
    }
)
_ACHIEVED_KEYS: Final = frozenset(
    {"requested", "required_size", "size", "errors", "coverage", "observed_error", "bound"}
)
_HEX_DIGITS: Final = frozenset("0123456789abcdef")


class StatePolicyError(ValueError):
    """Invalid input, a broken invariant, or an invalid state-policy artifact. Fails closed."""


# --- exact binomial bounds --------------------------------------------------------------------


def _check_counts(errors: int, size: int, alpha: float) -> None:
    if type(errors) is not int or type(size) is not int or not 0 <= errors <= size or size < 1:
        raise StatePolicyError("counts must be integers with 0 <= errors <= size and size >= 1")
    if not 0.0 < alpha < 0.5:
        raise StatePolicyError("alpha must be in (0, 0.5)")


def clopper_pearson_upper(errors: int, size: int, alpha: float = ALPHA_PER_CLAIM) -> float:
    """One-sided exact upper bound: the p with P(X <= errors; size, p) = alpha (1 if all)."""
    _check_counts(errors, size, alpha)
    if errors == size:
        return 1.0
    return float(beta.ppf(1.0 - alpha, errors + 1, size - errors))


def clopper_pearson_lower(errors: int, size: int, alpha: float = ALPHA_PER_CLAIM) -> float:
    """One-sided exact lower bound: the p with P(X >= errors; size, p) = alpha (0 if none)."""
    _check_counts(errors, size, alpha)
    if errors == 0:
        return 0.0
    return float(beta.ppf(alpha, errors, size - errors + 1))


# --- candidates -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One group in a fixed sequence: a threshold and everything tied with it."""

    requested: int  # per mille (consistent) or percent (high risk) of n
    required_size: int
    threshold: float
    size: int
    errors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "required_size": self.required_size,
            "threshold": self.threshold,
            "size": self.size,
            "errors": self.errors,
        }


def _inputs(
    z: Any, y: Any, guard: Any | None = None
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.bool_]]:
    scores = np.asarray(z)
    targets = np.asarray(y)
    if scores.dtype != np.float64 or scores.ndim != 1 or scores.size == 0:
        raise StatePolicyError("scores must be a non-empty float64 vector")
    if not np.all(np.isfinite(scores)):
        raise StatePolicyError("scores must be finite")
    if targets.dtype != np.int64 or targets.shape != scores.shape:
        raise StatePolicyError("targets must be an int64 vector matching the scores")
    if not set(np.unique(targets).tolist()) <= {0, 1}:
        raise StatePolicyError("targets must be 0 (correct) or 1 (incorrect)")
    mask = np.ones(scores.shape, dtype=np.bool_) if guard is None else np.asarray(guard)
    if mask.dtype != np.bool_ or mask.shape != scores.shape:
        raise StatePolicyError("the agreement guard must be a boolean vector matching the scores")
    return scores, targets, mask


def consistent_candidates(z: Any, y: Any, agreement: Any) -> tuple[list[Candidate], str]:
    """The fixed sequence of guarded lower-risk groups, smallest first.

    ``n`` is the number of determinate complete records given. For each requested coverage
    c (0.025 to 0.500 by 0.005) the required size is ceil(c * n); the candidate is the
    smallest unique z among *guarded* records whose guarded group ``z <= t`` holds at least
    that many records, so coverage refers to the actual guarded group, ties included. A
    requested size that repeats the previous group is skipped; the sequence ends at the first
    requested size that no guarded group reaches. Also returns why the sequence ended.
    """
    scores, targets, guard = _inputs(z, y, agreement)
    n = int(scores.size)
    values, sizes, errors = _cumulative(scores[guard], targets[guard], ascending=True)
    candidates: list[Candidate] = []
    previous = -1
    for per_mille in CONSISTENT_GRID_PER_MILLE:
        required = -(-per_mille * n // 1000)
        position = int(np.searchsorted(sizes, required, side="left"))
        if position >= sizes.size:
            return candidates, STOP_NO_GROUP
        if position == previous:
            continue
        previous = position
        candidates.append(
            Candidate(
                per_mille,
                required,
                float(values[position]),
                int(sizes[position]),
                int(errors[position]),
            )
        )
    return candidates, STOP_GRID_EXHAUSTED


def high_risk_candidates(
    z: Any, y: Any, consistent_threshold: float | None
) -> tuple[list[Candidate], str]:
    """The fixed sequence of high-risk groups ``z >= t``, smallest first.

    For each requested coverage c (0.05 to 0.90 by 0.01) the required size is ceil(c * n);
    the candidate is the largest unique z whose group ``z >= t`` holds at least that many
    records, ties included. Repeated groups are skipped. When a consistent threshold exists,
    the sequence ends at the first candidate with ``t <= t_low``, so the groups never overlap.
    Also returns why the sequence ended.
    """
    scores, targets, _ = _inputs(z, y)
    n = int(scores.size)
    values, sizes, errors = _cumulative(scores, targets, ascending=False)
    candidates: list[Candidate] = []
    previous = -1
    for percent in HIGH_RISK_GRID_PERCENT:
        required = -(-percent * n // 100)
        position = int(np.searchsorted(sizes, required, side="left"))
        if position >= sizes.size:
            return candidates, STOP_NO_GROUP
        if position == previous:
            continue
        previous = position
        threshold = float(values[position])
        if consistent_threshold is not None and threshold <= consistent_threshold:
            return candidates, STOP_OVERLAP
        candidates.append(
            Candidate(percent, required, threshold, int(sizes[position]), int(errors[position]))
        )
    return candidates, STOP_GRID_EXHAUSTED


def _cumulative(
    scores: NDArray[np.float64], targets: NDArray[np.int64], *, ascending: bool
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Unique scores in order, and the size and errors of the group up to each, ties included."""
    if scores.size == 0:
        empty = np.array([], dtype=np.int64)
        return np.array([], dtype=np.float64), empty, empty
    values, inverse = np.unique(scores, return_inverse=True)
    counts = np.bincount(inverse, minlength=values.size).astype(np.int64)
    wrong = np.bincount(inverse, weights=targets, minlength=values.size).astype(np.int64)
    if not ascending:
        values, counts, wrong = values[::-1], counts[::-1], wrong[::-1]
    return values, np.cumsum(counts), np.cumsum(wrong)


# --- fixed-sequence testing -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FamilyResult:
    """The outcome of one fixed sequence. ``accepted`` is None when the state is empty."""

    family: str
    tested: tuple[tuple[Candidate, float, bool], ...]
    accepted: Candidate | None
    accepted_bound: float | None
    stop_reason: str

    @property
    def threshold(self) -> float | None:
        return None if self.accepted is None else self.accepted.threshold

    def trace(self) -> list[dict[str, Any]]:
        return [
            candidate.to_dict() | {"bound": bound, "passed": passed}
            for candidate, bound, passed in self.tested
        ]


def run_fixed_sequence(
    family: str,
    candidates: Sequence[Candidate],
    bound: Callable[[int, int], float],
    passes: Callable[[float], bool],
    *,
    ended_early: str,
) -> FamilyResult:
    """Test ``candidates`` in order; stop at the first failure and examine nothing after it.

    ``ended_early`` is the stop reason when every candidate passed: why the candidates ended.
    """
    tested: list[tuple[Candidate, float, bool]] = []
    accepted: Candidate | None = None
    accepted_bound: float | None = None
    for candidate in candidates:
        value = bound(candidate.errors, candidate.size)
        ok = bool(passes(value))
        tested.append((candidate, value, ok))
        if not ok:
            return FamilyResult(family, tuple(tested), accepted, accepted_bound, STOP_FIRST_FAILURE)
        accepted, accepted_bound = candidate, value
    return FamilyResult(family, tuple(tested), accepted, accepted_bound, ended_early)


@dataclass(frozen=True, slots=True)
class PolicySelection:
    n_determinate: int
    consistent: FamilyResult
    high_risk: FamilyResult


def select_thresholds(z: Any, y: Any, agreement: Any) -> PolicySelection:
    """Both fixed sequences on the determinate complete calibration records."""
    scores, targets, guard = _inputs(z, y, agreement)
    low, low_end = consistent_candidates(scores, targets, guard)
    consistent = run_fixed_sequence(
        CONSISTENT,
        low,
        clopper_pearson_upper,
        lambda b: b <= CONSISTENT_MAX_ERROR_UPPER_BOUND,
        ended_early=low_end,
    )
    high, high_end = high_risk_candidates(scores, targets, consistent.threshold)
    high_risk = run_fixed_sequence(
        HIGH_RISK,
        high,
        clopper_pearson_lower,
        lambda b: b >= HIGH_RISK_MIN_ERROR_LOWER_BOUND,
        ended_early=high_end,
    )
    t_low, t_high = consistent.threshold, high_risk.threshold
    if t_low is not None and t_high is not None and not t_high > t_low:
        raise StatePolicyError("the high-risk threshold must exceed the consistent threshold")
    return PolicySelection(int(scores.size), consistent, high_risk)


# --- state assignment -------------------------------------------------------------------------


def assign_state(
    analysis_status: str,
    z: float | None,
    dominant_cluster_share: float | None,
    *,
    consistent_threshold: float | None,
    high_risk_threshold: float | None,
) -> str:
    """Exactly one state per analysis; ``not_assessed`` exactly when it did not complete."""
    if (
        consistent_threshold is not None
        and high_risk_threshold is not None
        and not high_risk_threshold > consistent_threshold
    ):
        raise StatePolicyError("the high-risk threshold must exceed the consistent threshold")
    if analysis_status != "complete":
        if analysis_status != "cant_tell":
            raise StatePolicyError(f"unknown analysis status {analysis_status!r}")
        if z is not None:
            raise StatePolicyError("an analysis that did not complete has no score")
        return NOT_ASSESSED
    if type(z) is not float or not math.isfinite(z):
        raise StatePolicyError("a complete analysis needs a finite float score")
    if type(dominant_cluster_share) is not float or not 0.0 < dominant_cluster_share <= 1.0:
        raise StatePolicyError("a complete analysis needs a dominant cluster share in (0, 1]")
    consistent = (
        consistent_threshold is not None
        and z <= consistent_threshold
        and dominant_cluster_share == AGREEMENT_SHARE
    )
    high = high_risk_threshold is not None and z >= high_risk_threshold
    if consistent and high:
        raise StatePolicyError("an analysis fell in two states")
    if consistent:
        return CONSISTENT
    return HIGH_RISK if high else UNCERTAIN


# --- frozen definition ------------------------------------------------------------------------


def policy_definition() -> dict[str, Any]:
    """Every frozen choice of the threshold rule; part of the calibration protocol ID."""
    return {
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "method": METHOD,
        "score": SCORE,
        "score_definition": "intercept + sum_i coef_i * (x_i - mean_i) / scale_i, float64",
        "population": "determinate (correct or incorrect) complete calibration records",
        "excluded_from_threshold_selection": ["ambiguous", "cant_tell"],
        "alpha_per_claim": ALPHA_PER_CLAIM,
        "joint_confidence": JOINT_CONFIDENCE,
        "joint_rule": "Bonferroni over the consistent and high-risk claims",
        "consistent": {
            "group": "z <= t_low and dominant_cluster_share == 1.0",
            "bound": "clopper_pearson_one_sided_upper",
            "pass": "upper bound <= target",
            "target": CONSISTENT_MAX_ERROR_UPPER_BOUND,
            "grid_per_mille": [
                CONSISTENT_GRID_PER_MILLE[0],
                CONSISTENT_GRID_PER_MILLE[-1],
                CONSISTENT_GRID_PER_MILLE[1] - CONSISTENT_GRID_PER_MILLE[0],
            ],
            "required_size": "ceil(per_mille * n / 1000), exact integer arithmetic",
            "candidate": (
                "smallest unique z among guarded records whose guarded group z <= t has at "
                "least the required size; ties included; coverage is that of the guarded group"
            ),
        },
        "high_risk": {
            "group": "z >= t_high",
            "bound": "clopper_pearson_one_sided_lower",
            "pass": "lower bound >= target",
            "target": HIGH_RISK_MIN_ERROR_LOWER_BOUND,
            "grid_percent": [
                HIGH_RISK_GRID_PERCENT[0],
                HIGH_RISK_GRID_PERCENT[-1],
                HIGH_RISK_GRID_PERCENT[1] - HIGH_RISK_GRID_PERCENT[0],
            ],
            "required_size": "ceil(percent * n / 100), exact integer arithmetic",
            "candidate": (
                "largest unique z whose group z >= t has at least the required size; ties included"
            ),
            "non_overlap": "t_high > t_low; the sequence ends at the first candidate violating it",
        },
        "sequence": {
            "order": "fixed grid order, increasing requested coverage",
            "repeated_groups": "tested once",
            "stop": "at the first failed candidate; no later candidate is examined",
            "empty_state": "if the first candidate fails or no group reaches its size",
            "targets_after_results": "never relaxed; a change needs a new protocol version",
            "comparison": "exact float comparison of the bound with the target",
        },
        "deployment": {
            "state_from": "z compared with the frozen thresholds; the calibrator only displays",
            "precedence": "not_assessed, then consistent, then high_risk, else uncertain",
        },
        "states": [
            {"risk_state": state, "ui_label": UI_LABELS[state], "meaning": STATE_MEANINGS[state]}
            for state in STATES
        ],
        "not_assessed_rule": "exactly when analysis_status != complete",
        "ambiguous_records": "may receive a display state; never in fitting, thresholds or metrics",
        "truncated_primary": "scored normally; the truncation flag is kept and reported",
    }


# --- artifact ---------------------------------------------------------------------------------


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX_DIGITS


def _artifact_hash(body: Mapping[str, Any]) -> str:
    text = canonical_json({k: v for k, v in body.items() if k != "artifact_sha256"})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _family_record(
    result: FamilyResult,
    *,
    n: int,
    comparison: str,
    guard: str | None,
    bound: str,
    target: float,
    grid: Sequence[int],
    unit: str,
    slope: float,
    intercept: float,
) -> dict[str, Any]:
    accepted = result.accepted
    threshold = result.threshold
    return {
        "threshold_z": threshold,
        "comparison": comparison,
        "agreement_guard": guard,
        "probability_at_threshold": (
            None if threshold is None else float(expit(slope * threshold + intercept))
        ),
        "bound": bound,
        "target": target,
        "grid": {"unit": unit, "start": grid[0], "stop": grid[-1], "step": grid[1] - grid[0]},
        "candidates_tested": len(result.tested),
        "stop_reason": result.stop_reason,
        "achieved": (
            None
            if accepted is None
            else {
                "requested": accepted.requested,
                "required_size": accepted.required_size,
                "size": accepted.size,
                "errors": accepted.errors,
                "coverage": accepted.size / n,
                "observed_error": accepted.errors / accepted.size,
                "bound": result.accepted_bound,
            }
        ),
    }


def build_policy_artifact(
    selection: PolicySelection,
    *,
    calibrator: Mapping[str, Any],
    calibrator_file_sha256: str,
) -> dict[str, Any]:
    """The tracked state policy, linked to the token-only combiner and its calibrator."""
    slope, intercept = calibrator["slope"], calibrator["intercept"]
    body: dict[str, Any] = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "calibration_protocol_version": calibrator["protocol_version"],
        "calibration_protocol_id": calibrator["protocol_id"],
        "method": METHOD,
        "score": SCORE,
        "combiner_artifact_sha256": calibrator["combiner_artifact_sha256"],
        "combiner_file_sha256": calibrator["combiner_file_sha256"],
        "calibrator_artifact_sha256": calibrator["artifact_sha256"],
        "calibrator_file_sha256": calibrator_file_sha256,
        "calibration_run_id": calibrator["calibration_run_id"],
        "eligible_data_digest": calibrator["eligible_data_digest"],
        "n_determinate": selection.n_determinate,
        "alpha_per_claim": ALPHA_PER_CLAIM,
        "joint_confidence": JOINT_CONFIDENCE,
        "consistent": _family_record(
            selection.consistent,
            n=selection.n_determinate,
            comparison="z <= threshold_z",
            guard="dominant_cluster_share == 1.0",
            bound="clopper_pearson_one_sided_upper",
            target=CONSISTENT_MAX_ERROR_UPPER_BOUND,
            grid=CONSISTENT_GRID_PER_MILLE,
            unit="per_mille",
            slope=slope,
            intercept=intercept,
        ),
        "high_risk": _family_record(
            selection.high_risk,
            n=selection.n_determinate,
            comparison="z >= threshold_z",
            guard=None,
            bound="clopper_pearson_one_sided_lower",
            target=HIGH_RISK_MIN_ERROR_LOWER_BOUND,
            grid=HIGH_RISK_GRID_PERCENT,
            unit="percent",
            slope=slope,
            intercept=intercept,
        ),
        "states": [{"risk_state": s, "ui_label": UI_LABELS[s]} for s in STATES],
        "package_versions": dict(cb.REQUIRED_PACKAGE_VERSIONS),
    }
    body["artifact_sha256"] = _artifact_hash(body)
    return validate_policy_artifact(body)


def _optional_float(value: object, what: str) -> float | None:
    if value is None:
        return None
    if type(value) is not float or not math.isfinite(value):
        raise StatePolicyError(f"{what} must be a finite float or null")
    return value


def _check_family(data: object, name: str, n: int) -> dict[str, Any]:
    if not isinstance(data, Mapping) or set(data) != _FAMILY_KEYS:
        raise StatePolicyError(f"{name} keys differ from the frozen schema")
    family = dict(data)
    threshold = _optional_float(family["threshold_z"], f"{name} threshold")
    probability = _optional_float(family["probability_at_threshold"], f"{name} probability")
    achieved = family["achieved"]
    if (threshold is None) != (achieved is None) or (threshold is None) != (probability is None):
        raise StatePolicyError(f"{name}: threshold, probability and achieved group must agree")
    if family["stop_reason"] not in STOP_REASONS:
        raise StatePolicyError(f"{name}: unknown stop reason")
    tested = family["candidates_tested"]
    if type(tested) is not int or tested < 0 or (achieved is not None and tested < 1):
        raise StatePolicyError(f"{name}: invalid number of tested candidates")
    if achieved is not None:
        if not isinstance(achieved, Mapping) or set(achieved) != _ACHIEVED_KEYS:
            raise StatePolicyError(f"{name}: achieved keys differ from the frozen schema")
        size, errors = achieved["size"], achieved["errors"]
        if type(size) is not int or type(errors) is not int or not 0 <= errors <= size <= n:
            raise StatePolicyError(f"{name}: invalid achieved counts")
        if size < achieved["required_size"]:
            raise StatePolicyError(f"{name}: the achieved group is smaller than required")
        if achieved["coverage"] != size / n or achieved["observed_error"] != errors / size:
            raise StatePolicyError(f"{name}: achieved coverage or error is inconsistent")
    return family


def validate_policy_artifact(
    data: Mapping[str, Any],
    *,
    calibrator: Mapping[str, Any] | None = None,
    calibrator_file_sha256: str | None = None,
    expected_protocol_id: str | None = None,
) -> dict[str, Any]:
    """Refuse anything but an exact, self-consistent state policy; check its links if given."""
    if not isinstance(data, Mapping) or set(data) != POLICY_KEYS:
        raise StatePolicyError("state-policy keys differ from the frozen schema")
    policy = dict(data)
    fixed = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "method": METHOD,
        "score": SCORE,
        "alpha_per_claim": ALPHA_PER_CLAIM,
        "joint_confidence": JOINT_CONFIDENCE,
    }
    for key, value in fixed.items():
        if policy[key] != value or type(policy[key]) is not type(value):
            raise StatePolicyError(f"{key} differs from the frozen policy")
    for key in (
        "calibration_protocol_id",
        "combiner_artifact_sha256",
        "combiner_file_sha256",
        "calibrator_artifact_sha256",
        "calibrator_file_sha256",
        "calibration_run_id",
        "eligible_data_digest",
        "artifact_sha256",
    ):
        if not _is_hex64(policy[key]):
            raise StatePolicyError(f"{key} must be a lowercase SHA-256 hex digest")
    n = policy["n_determinate"]
    if type(n) is not int or n < 1:
        raise StatePolicyError("n_determinate must be a positive integer")
    consistent = _check_family(policy["consistent"], CONSISTENT, n)
    high = _check_family(policy["high_risk"], HIGH_RISK, n)
    if (
        consistent["comparison"] != "z <= threshold_z"
        or consistent["agreement_guard"] != "dominant_cluster_share == 1.0"
        or consistent["target"] != CONSISTENT_MAX_ERROR_UPPER_BOUND
        or high["comparison"] != "z >= threshold_z"
        or high["agreement_guard"] is not None
        or high["target"] != HIGH_RISK_MIN_ERROR_LOWER_BOUND
    ):
        raise StatePolicyError("state groups differ from the frozen definition")
    t_low, t_high = consistent["threshold_z"], high["threshold_z"]
    if t_low is not None and t_high is not None and not t_high > t_low:
        raise StatePolicyError("the high-risk threshold must exceed the consistent threshold")
    if policy["states"] != [{"risk_state": s, "ui_label": UI_LABELS[s]} for s in STATES]:
        raise StatePolicyError("state vocabulary differs from the frozen vocabulary")
    if policy["package_versions"] != dict(cb.REQUIRED_PACKAGE_VERSIONS):
        raise StatePolicyError("package versions differ from the pinned analysis packages")
    if expected_protocol_id is not None and policy["calibration_protocol_id"] != (
        expected_protocol_id
    ):
        raise StatePolicyError("the policy is from a different calibration protocol")
    if calibrator is not None:
        _check_calibrator_link(policy, calibrator, calibrator_file_sha256)
    if policy["artifact_sha256"] != _artifact_hash(policy):
        raise StatePolicyError("state-policy hash does not match its content")
    return policy


def _check_calibrator_link(
    policy: Mapping[str, Any], calibrator: Mapping[str, Any], file_sha256: str | None
) -> None:
    links = {
        "calibrator_artifact_sha256": calibrator["artifact_sha256"],
        "combiner_artifact_sha256": calibrator["combiner_artifact_sha256"],
        "combiner_file_sha256": calibrator["combiner_file_sha256"],
        "calibration_protocol_id": calibrator["protocol_id"],
        "calibration_run_id": calibrator["calibration_run_id"],
        "eligible_data_digest": calibrator["eligible_data_digest"],
    }
    if calibrator["method"] != METHOD:
        raise StatePolicyError("the state policy needs the token-only calibrator")
    for key, value in links.items():
        if policy[key] != value:
            raise StatePolicyError(f"state policy {key} does not match the calibrator")
    if file_sha256 is not None and policy["calibrator_file_sha256"] != file_sha256:
        raise StatePolicyError("state policy calibrator_file_sha256 does not match the file")
    slope, intercept = calibrator["slope"], calibrator["intercept"]
    for name in (CONSISTENT, HIGH_RISK):
        family = policy[name]
        if family["threshold_z"] is not None and family["probability_at_threshold"] != float(
            expit(slope * family["threshold_z"] + intercept)
        ):
            raise StatePolicyError(f"{name} probability does not follow the calibrator")


def policy_artifact_bytes(policy: Mapping[str, Any]) -> bytes:
    """Canonical UTF-8 JSON with a trailing newline."""
    return (canonical_json(validate_policy_artifact(policy)) + "\n").encode("utf-8")


def load_policy_artifact(
    data: bytes,
    *,
    calibrator: Mapping[str, Any] | None = None,
    calibrator_file_sha256: str | None = None,
    expected_protocol_id: str | None = None,
) -> dict[str, Any]:
    """Exact canonical bytes only: a CRLF checkout or a hand edit is refused."""
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StatePolicyError("state policy is not UTF-8 JSON") from exc
    policy = validate_policy_artifact(
        parsed,
        calibrator=calibrator,
        calibrator_file_sha256=calibrator_file_sha256,
        expected_protocol_id=expected_protocol_id,
    )
    if policy_artifact_bytes(policy) != data:
        raise StatePolicyError("state-policy bytes are not canonical")
    return policy
