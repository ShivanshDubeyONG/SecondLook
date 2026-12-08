"""Application-time risk and answer state from the frozen token-only model (D44).

This applies, unchanged, the D39 token-only combiner, its D41 Platt calibrator and the D41
state thresholds to one serialized analysis (``AnalysisResult.to_dict()``). It fits nothing,
selects nothing and reads no partition, label, alias or reference answer: none exists at live
inference time.

- The three artifacts are read from fixed repository paths and accepted only when the SHA-256
  of each file and the content hash inside it equal the frozen D39/D41 constants, and only
  through the existing strict loaders with their combiner → calibrator → policy links.
- Features, in the frozen order (``combiner.TOKEN_INPUTS``): ``mean_nll``,
  ``negative_logprob_p10 = -logprob_p10``, ``mean_token_entropy`` and
  ``float(answer_token_count)``, from the primary answer's ``basic_token_features``.
- ``z`` is the stored linear model (``combiner.artifact_logit``), recomputed independently in
  plain Python; the two must agree. The probability is the D41 Platt transform, also recomputed
  independently. The state is ``state_policy.assign_state`` with the D41 thresholds, so
  equality at a threshold counts, and ``consistent`` needs ``dominant_cluster_share == 1.0``.
- A ``cant_tell`` analysis gets no risk. A complete analysis with missing, inconsistent or
  non-finite inputs raises :class:`LiveRiskError`; the caller must not guess a state.

The probability is calibrated on TriviaQA only. It is an uncertainty signal, not a statement
that an answer is right or wrong. This module imports no torch, transformers or web framework.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

import numpy as np

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import final_test as ft
from secondlook import state_policy as sp

__all__ = [
    "CALIBRATOR_FILE",
    "COMBINER_FILE",
    "FEATURE_ORDER",
    "FROZEN_RISK_ARTIFACTS",
    "LIVE_RISK_VERSION",
    "METHOD",
    "POLICY_FILE",
    "FrozenRiskArtifacts",
    "LiveRisk",
    "LiveRiskError",
    "RiskArtifacts",
    "load_risk_artifacts",
    "score_analysis",
    "token_only_features",
]

LIVE_RISK_VERSION: Final = "token_only_live_risk_v1"
METHOD: Final = cb.TOKEN
FEATURE_ORDER: Final = cb.TOKEN_INPUTS
SCORE: Final = cal.SCORE_INPUT
SAMPLE_COUNT: Final = 5

COMBINER_FILE: Final = PurePosixPath(ft.COMBINER_DIR) / f"{METHOD}.json"
CALIBRATOR_FILE: Final = PurePosixPath(ft.CALIBRATOR_DIR) / f"{METHOD}.json"
POLICY_FILE: Final = PurePosixPath(ft.POLICY_FILE)

# The independent recomputations must agree with the stored-model path to this tolerance.
LOGIT_RELATIVE_TOLERANCE: Final = 1e-12
PROBABILITY_TOLERANCE: Final = 1e-12

_BASIC_FEATURE_KEYS: Final = frozenset(
    {
        "mean_nll",
        "logprob_p10",
        "mean_token_entropy",
        "answer_token_count",
        "minimum_selected_probability_diagnostic",
        "is_truncated",
    }
)


class LiveRiskError(ValueError):
    """A frozen artifact or a live input failed a check. Fails closed: no state is guessed."""


@dataclass(frozen=True, slots=True)
class FrozenRiskArtifacts:
    """The identities the live artifacts must have. Production uses the frozen constants only."""

    combiner: tuple[str, str]  # (content hash, file SHA-256)
    calibrator: tuple[str, str]
    policy: tuple[str, str]
    combiner_protocol_id: str
    calibration_protocol_id: str
    calibration_run_id: str


FROZEN_RISK_ARTIFACTS: Final = FrozenRiskArtifacts(
    combiner=cal.FROZEN_COMBINERS[METHOD],
    calibrator=ft.FROZEN_CALIBRATORS[METHOD],
    policy=ft.FROZEN_POLICY,
    combiner_protocol_id=cs.FROZEN_PROTOCOL_ID,
    calibration_protocol_id=cal.FROZEN_PROTOCOL_ID,
    calibration_run_id=ft.CALIBRATION_RUN_ID,
)


@dataclass(frozen=True, slots=True)
class RiskArtifacts:
    """The three validated frozen artifacts and the SHA-256 of their files."""

    combiner: Mapping[str, Any]
    calibrator: Mapping[str, Any]
    policy: Mapping[str, Any]
    combiner_file_sha256: str
    calibrator_file_sha256: str
    policy_file_sha256: str

    @property
    def slope(self) -> float:
        value: float = self.calibrator["slope"]
        return value

    @property
    def intercept(self) -> float:
        value: float = self.calibrator["intercept"]
        return value

    @property
    def consistent_threshold(self) -> float:
        value: float = self.policy["consistent"]["threshold_z"]
        return value

    @property
    def high_risk_threshold(self) -> float:
        value: float = self.policy["high_risk"]["threshold_z"]
        return value

    def identity(self) -> dict[str, Any]:
        """Hashes and links that identify the artifacts; no paths."""
        return {
            "combiner": {
                "artifact_sha256": self.combiner["artifact_sha256"],
                "file_sha256": self.combiner_file_sha256,
            },
            "calibrator": {
                "artifact_sha256": self.calibrator["artifact_sha256"],
                "file_sha256": self.calibrator_file_sha256,
            },
            "state_policy": {
                "artifact_sha256": self.policy["artifact_sha256"],
                "file_sha256": self.policy_file_sha256,
            },
            "combiner_protocol_id": self.combiner["protocol_id"],
            "calibration_protocol_id": self.calibrator["protocol_id"],
            "calibration_run_id": self.calibrator["calibration_run_id"],
        }


def _read(root: Path, relative: PurePosixPath, what: str) -> tuple[bytes, str]:
    try:
        data = (root / relative).read_bytes()
    except OSError as exc:
        raise LiveRiskError(f"the frozen {what} cannot be read") from exc
    return data, hashlib.sha256(data).hexdigest()


def load_risk_artifacts(
    root: Path, frozen: FrozenRiskArtifacts = FROZEN_RISK_ARTIFACTS
) -> RiskArtifacts:
    """Load and check the token-only combiner, calibrator and state policy under ``root``.

    ``frozen`` exists so that tests can show that a valid artifact of another method is
    refused; production always uses :data:`FROZEN_RISK_ARTIFACTS`.
    """
    if not (METHOD == cal.DEPLOYMENT_METHOD == sp.METHOD) or SCORE != sp.SCORE:
        raise LiveRiskError("the deployment method or score differs between frozen modules")
    try:
        cb.check_package_versions()
    except cb.CombinerError as exc:
        raise LiveRiskError("the pinned analysis packages are not installed") from exc

    data, file_hash = _read(root, COMBINER_FILE, "combiner")
    if file_hash != frozen.combiner[1]:
        raise LiveRiskError("the combiner file differs from the frozen D39 file")
    try:
        combiner = cb.load_artifact(data, expected_protocol_id=frozen.combiner_protocol_id)
    except cb.CombinerError as exc:
        raise LiveRiskError(f"the combiner is invalid: {exc}") from exc
    if combiner["artifact_sha256"] != frozen.combiner[0]:
        raise LiveRiskError("the combiner content differs from the frozen D39 combiner")
    if combiner["method"] != METHOD or tuple(combiner["feature_order"]) != FEATURE_ORDER:
        raise LiveRiskError("the combiner is not the token-only model with the frozen features")

    data, calibrator_hash = _read(root, CALIBRATOR_FILE, "calibrator")
    if calibrator_hash != frozen.calibrator[1]:
        raise LiveRiskError("the calibrator file differs from the frozen D41 file")
    try:
        calibrator = cal.load_calibrator_artifact(
            data,
            expected_protocol_id=frozen.calibration_protocol_id,
            combiner=combiner,
            combiner_file_sha256=file_hash,
        )
    except cal.CalibrationError as exc:
        raise LiveRiskError(f"the calibrator is invalid: {exc}") from exc
    if calibrator["artifact_sha256"] != frozen.calibrator[0]:
        raise LiveRiskError("the calibrator content differs from the frozen D41 calibrator")
    if calibrator["method"] != METHOD or calibrator["input"] != SCORE:
        raise LiveRiskError("the calibrator is not the token-only raw-logit calibrator")
    if calibrator["calibration_run_id"] != frozen.calibration_run_id:
        raise LiveRiskError("the calibrator is from a different calibration run")

    data, policy_hash = _read(root, POLICY_FILE, "state policy")
    if policy_hash != frozen.policy[1]:
        raise LiveRiskError("the state-policy file differs from the frozen D41 file")
    try:
        policy = sp.load_policy_artifact(
            data,
            calibrator=calibrator,
            calibrator_file_sha256=calibrator_hash,
            expected_protocol_id=frozen.calibration_protocol_id,
        )
    except sp.StatePolicyError as exc:
        raise LiveRiskError(f"the state policy is invalid: {exc}") from exc
    if policy["artifact_sha256"] != frozen.policy[0]:
        raise LiveRiskError("the state-policy content differs from the frozen D41 policy")
    if policy["calibration_run_id"] != frozen.calibration_run_id:
        raise LiveRiskError("the state policy is from a different calibration run")
    thresholds = (policy["consistent"]["threshold_z"], policy["high_risk"]["threshold_z"])
    if not all(type(t) is float and math.isfinite(t) for t in thresholds):
        raise LiveRiskError("the state policy lacks a finite threshold for a state")
    return RiskArtifacts(
        combiner=combiner,
        calibrator=calibrator,
        policy=policy,
        combiner_file_sha256=file_hash,
        calibrator_file_sha256=calibrator_hash,
        policy_file_sha256=policy_hash,
    )


# --- scoring ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LiveRisk:
    """Risk and state of one complete analysis. ``probability`` is P(incorrect), calibrated."""

    feature_values: tuple[float, ...]  # FEATURE_ORDER
    z: float
    probability: float
    dominant_cluster_share: float
    risk_state: str

    @property
    def agreement_guard_met(self) -> bool:
        return self.dominant_cluster_share == sp.AGREEMENT_SHARE


def _float(value: object, what: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise LiveRiskError(f"{what} must be a finite float")
    return value


def _mapping(value: object, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LiveRiskError(f"{what} is missing")
    return value


def _sequence(value: object, what: str) -> Sequence[Any]:
    if not isinstance(value, list | tuple):
        raise LiveRiskError(f"{what} is missing")
    return value


def token_only_features(primary: Mapping[str, Any]) -> tuple[float, ...]:
    """The frozen feature vector of a serialized primary answer, checked for consistency."""
    features = _mapping(primary.get("basic_token_features"), "basic_token_features")
    if set(features) != _BASIC_FEATURE_KEYS:
        raise LiveRiskError("basic_token_features has missing or unexpected keys")
    count = features["answer_token_count"]
    if type(count) is not int or count < 1:
        raise LiveRiskError("answer_token_count must be a positive integer")
    tokens = _sequence(primary.get("tokens"), "tokens")
    answer_tokens = 0
    for token in tokens:
        statistic = _mapping(_mapping(token, "token").get("statistic"), "token statistic")
        special = statistic.get("is_special_token")
        if type(special) is not bool:
            raise LiveRiskError("is_special_token must be a boolean")
        answer_tokens += not special
    if answer_tokens != count:
        raise LiveRiskError("answer_token_count differs from the non-special tokens")
    values = {
        "mean_nll": _float(features["mean_nll"], "mean_nll"),
        "negative_logprob_p10": -_float(features["logprob_p10"], "logprob_p10"),
        "mean_token_entropy": _float(features["mean_token_entropy"], "mean_token_entropy"),
        "answer_token_count": float(count),
    }
    if values["mean_nll"] < 0.0 or values["mean_token_entropy"] < 0.0:
        raise LiveRiskError("mean_nll and mean_token_entropy cannot be negative")
    if values["negative_logprob_p10"] < 0.0:
        raise LiveRiskError("logprob_p10 cannot be positive")
    return tuple(values[name] for name in FEATURE_ORDER)


def _dominant_cluster_share(clustering: Mapping[str, Any]) -> float:
    features = _mapping(clustering.get("features"), "semantic features")
    share = _float(features.get("dominant_cluster_share"), "dominant_cluster_share")
    count = features.get("sample_count")
    if type(count) is not int or count != SAMPLE_COUNT:
        raise LiveRiskError(f"sample_count must be {SAMPLE_COUNT}")
    sizes = []
    for cluster in _sequence(clustering.get("clusters"), "clusters"):
        size = _mapping(cluster, "cluster").get("size")
        if type(size) is not int or size < 1:
            raise LiveRiskError("cluster sizes must be positive integers")
        sizes.append(size)
    if not sizes or sum(sizes) != count or max(sizes) / count != share:
        raise LiveRiskError("dominant_cluster_share differs from the cluster sizes")
    return share


def _independent_logit(combiner: Mapping[str, Any], values: Sequence[float]) -> float:
    terms = [
        coefficient * (value - mean) / scale
        for value, mean, scale, coefficient in zip(
            values,
            combiner["scaler"]["mean"],
            combiner["scaler"]["scale"],
            combiner["coefficients"],
            strict=True,
        )
    ]
    return math.fsum([*terms, combiner["intercept"]])


def score_analysis(artifacts: RiskArtifacts, analysis: Mapping[str, Any]) -> LiveRisk | None:
    """Risk and state of one serialized analysis; ``None`` for ``cant_tell``.

    Raises :class:`LiveRiskError` for a complete analysis whose risk cannot be computed.
    """
    if not isinstance(artifacts, RiskArtifacts):
        raise LiveRiskError("artifacts must come from load_risk_artifacts")
    analysis = _mapping(analysis, "analysis")
    status = analysis.get("status")
    if status == "cant_tell":
        if analysis.get("clustering") is not None:
            raise LiveRiskError("an analysis that did not complete has no clustering")
        return None
    if status != "complete":
        raise LiveRiskError("unknown analysis status")
    values = token_only_features(_mapping(analysis.get("primary"), "primary answer"))
    share = _dominant_cluster_share(_mapping(analysis.get("clustering"), "clustering"))
    try:
        z = float(cb.artifact_logit(artifacts.combiner, np.array([values]))[0])
        probability = float(
            cal.calibrator_probability(
                artifacts.slope, artifacts.intercept, np.array([z], dtype=np.float64)
            )[0]
        )
        state = sp.assign_state(
            "complete",
            z,
            share,
            consistent_threshold=artifacts.consistent_threshold,
            high_risk_threshold=artifacts.high_risk_threshold,
        )
    except (cb.CombinerError, cal.CalibrationError, sp.StatePolicyError) as exc:
        raise LiveRiskError(f"the frozen model could not score this analysis: {exc}") from exc
    if abs(z - _independent_logit(artifacts.combiner, values)) > LOGIT_RELATIVE_TOLERANCE * max(
        1.0, abs(z)
    ):
        raise LiveRiskError("the logit differs from its independent recomputation")
    independent = ft.math_probability(artifacts.slope, artifacts.intercept, z)
    if not (0.0 <= probability <= 1.0) or abs(probability - independent) > PROBABILITY_TOLERANCE:
        raise LiveRiskError("the probability differs from its independent recomputation")
    return LiveRisk(
        feature_values=values,
        z=z,
        probability=probability,
        dominant_cluster_share=share,
        risk_state=state,
    )
