"""Frozen final-test analysis plan ``triviaqa_final_test_plan_v1`` (``docs/FINAL_TEST_PLAN.md``).

Frozen before any calibration inference (D40). The final test is evaluation only: no fit,
threshold selection, vocabulary, metric or report-layout change may follow from final-test
results unless it is reported explicitly as post-test analysis. Out-of-distribution sets are
a later phase and are not part of this result.

``secondlook.partition_evaluation`` loads the final test only for the frozen executor
``triviaqa_final_test_execution_v1`` (``experiments/run_triviaqa_final_test.py``, D42), and
only with an authorization from ``secondlook.final_test.authorize``. The plan was executed
once, unchanged (D43); any further final-test run is a rerun and is reported as one. This
module only defines the plan and the input check that the final-test runner must pass: the
exact calibration protocol, the four D39 combiners, the four D41 calibrators, the D41 state
policy and this plan's ID, all linked by hash.

This module imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Final

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import state_policy as sp
from secondlook.correctness import POLICY_VERSION
from secondlook.datasets import partitions as pt
from secondlook.datasets.triviaqa import canonical_json

__all__ = [
    "BOOTSTRAP_SEED_NAME",
    "FINAL_TEST_EXPECTATION",
    "FROZEN_PLAN_ID",
    "PLAN_VERSION",
    "REPORT_LAYOUT",
    "FinalTestPlanError",
    "check_final_test_inputs",
    "check_plan",
    "plan_definition",
    "plan_id",
]

PLAN_VERSION: Final = "triviaqa_final_test_plan_v1"
BOOTSTRAP_SEED_NAME: Final = "secondlook-final-test-bootstrap-v1"

# From data/manifests/triviaqa_partitions_v1.json (D36). Aggregate digests only.
FINAL_TEST_EXPECTATION: Final[Mapping[str, Any]] = {
    "partition": pt.FINAL_TEST,
    "record_count": 11313,
    "source_split": "validation",
    "ordered_question_ids_sha256": (
        "9eab554fd8b75074eb510780bae41fa4f351957dfc181dbbb5d22f833e7cd866"
    ),
    "membership_sha256": "4805ff72f50244ad4bea8849207d515c777f6a56120848178c4892ac37469985",
    "jsonl_sha256": "9f132e1579080979c8a00cc6fd50eadcb8805fcbcaad024118441f3e880bec98",
}

# The tracked final-test report, section by section. Frozen: tables, columns and order.
REPORT_LAYOUT: Final[tuple[Mapping[str, Any], ...]] = (
    {
        "section": "Identity",
        "content": [
            "plan ID, calibration protocol ID, combiner protocol ID",
            "final-test evaluation run ID and partition digests",
            "combiner, calibrator and state-policy content and file hashes",
            "package versions",
        ],
    },
    {
        "section": "Population",
        "table": [
            "records",
            "complete",
            "correct",
            "ambiguous",
            "incorrect",
            "cant_tell",
            "determinate",
            "incorrect prevalence",
        ],
        "also": ["cant_tell by stage", "cant_tell by reason", "truncated primary by label"],
    },
    {
        "section": "Primary endpoint (token-only, calibrated)",
        "table": ["AUROC", "ECE equal-mass", "Brier", "log loss"],
        "each_with": "point estimate and 95% bootstrap interval",
    },
    {
        "section": "All methods",
        "rows": [*cb.METHODS, cb.DIAGNOSTIC],
        "table": [
            "AUROC",
            "AUPRC",
            "incorrect prevalence",
            "Brier",
            "log loss",
            "ECE equal-mass",
            "ECE equal-width",
        ],
        "each_with": "point estimate and 95% bootstrap interval",
        "diagnostic": "AUROC and AUPRC only, uncalibrated",
    },
    {
        "section": "Paired comparisons",
        "rows": [f"{a} - {b}" for a, b in cs.PAIRS],
        "table": [
            "delta AUROC",
            "delta AUPRC",
            "delta Brier",
            "delta log loss",
            "delta ECE equal-mass",
            "delta ECE equal-width",
        ],
        "each_with": "point difference and paired 95% bootstrap interval",
        "status": "descriptive; the deployment method is fixed (D39)",
    },
    {
        "section": "Reliability",
        "per_method": list(cb.METHODS),
        "schemes": ["equal_mass", "equal_width"],
        "table": ["bin", "n", "min p", "max p", "mean p", "observed error", "Wilson 95%"],
        "figure": "reliability diagram with bin counts, both schemes",
    },
    {
        "section": "Selective accuracy and risk",
        "per_method": list(cb.METHODS),
        "coverages": list(cal.SELECTIVE_COVERAGES),
        "table": ["coverage", "kept", "accuracy", "risk", "risk 95% interval"],
        "figure": "selective risk against coverage",
    },
    {
        "section": "Answer states (token-only)",
        "rows": list(sp.STATES),
        "table": [
            "UI label",
            "records",
            "share of determinate",
            "correct",
            "incorrect",
            "ambiguous",
            "cant_tell",
            "truncated primary",
            "observed error",
            "Clopper-Pearson 95%",
            "one-sided bound (alpha 0.025)",
        ],
        "promise_checks": [
            "consistent: one-sided upper bound <= 0.25 (met / not met / state empty)",
            "high_risk: one-sided lower bound >= 0.90 (met / not met / state empty)",
        ],
    },
    {
        "section": "Answer type (descriptive)",
        "table": [
            "answer type",
            "records",
            "correct",
            "ambiguous",
            "incorrect",
            "cant_tell",
            "consistent",
            "uncertain",
            "high_risk",
            "not_assessed",
        ],
    },
    {
        "section": "Limitations",
        "content": [
            "uncertainty signal, not a truth detector; consistent answers can be wrong",
            "automatic labels; ambiguous answers excluded from binary metrics",
            "group-level bounds under sampling and exchangeability assumptions only",
            "one model, prompt, sampling seed and dataset; OOD not evaluated here",
            "pretraining overlap cannot be ruled out",
        ],
    },
)


class FinalTestPlanError(ValueError):
    """The plan differs from the frozen plan, or a final-test input is not the frozen one."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_definition() -> dict[str, Any]:
    """Every frozen choice of the final-test analysis. Its hash is the plan ID."""
    return {
        "plan_version": PLAN_VERSION,
        "experiment_contract_version": pt.EXPERIMENT_CONTRACT_VERSION,
        "calibration_protocol_version": cal.PROTOCOL_VERSION,
        "calibration_protocol_id": cal.FROZEN_PROTOCOL_ID,
        "combiner_protocol_id": cs.FROZEN_PROTOCOL_ID,
        "combiners": {m: list(hashes) for m, hashes in cal.FROZEN_COMBINERS.items()},
        "input": {
            **FINAL_TEST_EXPECTATION,
            "partition_version": pt.PARTITION_VERSION,
            "correctness_policy_version": POLICY_VERSION,
            "inference": "frozen secondlook_experiment_v1 pipeline, once, no pilot prefix",
            "reruns": "any rerun is reported as a rerun",
        },
        "frozen_inputs": {
            "calibrators": "the four calibration-partition Platt calibrators recorded in D41",
            "state_policy": "the token-only state policy recorded in D41",
            "check": "content and file hashes; every link between them; this plan ID",
            "no_refit": "z from the D39 combiners, probabilities from the frozen calibrators",
        },
        "population": {
            "binary_metrics": "complete analyses labelled correct or incorrect",
            "excluded_from_binary_metrics": ["ambiguous", "cant_tell"],
            "states": "every record; not_assessed exactly when the analysis did not complete",
        },
        "methods": {
            "calibrated": list(cb.METHODS),
            "deployment": cal.DEPLOYMENT_METHOD,
            "diagnostic": f"{cb.DIAGNOSTIC}: AUROC and AUPRC of 1 - value, uncalibrated",
        },
        "primary_endpoint": {
            "method": cal.DEPLOYMENT_METHOD,
            "metrics": ["auroc", "ece_equal_mass", "brier", "log_loss"],
            "probabilities": "final calibrator applied to the final-test raw logit",
        },
        "metrics": {
            "names": list(cal.METRIC_NAMES),
            "ece_bins": cal.ECE_BINS,
            "ece_primary": "equal_mass",
            "ece_secondary": "equal_width",
            "selective_coverages": list(cal.SELECTIVE_COVERAGES),
            "definitions": "identical to triviaqa_calibration_v1",
        },
        "bootstrap": {
            "resamples": cal.BOOTSTRAP_RESAMPLES,
            "seed_name": BOOTSTRAP_SEED_NAME,
            "generator": "numpy.random.PCG64",
            "paired": True,
            "interval": "percentile",
            "level": cal.CI_LEVEL,
            "quantile_method": "linear",
            "pairs": [list(pair) for pair in cs.PAIRS],
        },
        "states": {
            "policy": sp.POLICY_VERSION,
            "vocabulary": {state: sp.UI_LABELS[state] for state in sp.STATES},
            "per_state": "count, share, observed error, two-sided Clopper-Pearson 95%",
            "promise_checks": {
                "consistent": {
                    "bound": "one-sided upper, alpha 0.025",
                    "target": sp.CONSISTENT_MAX_ERROR_UPPER_BOUND,
                },
                "high_risk": {
                    "bound": "one-sided lower, alpha 0.025",
                    "target": sp.HIGH_RISK_MIN_ERROR_LOWER_BOUND,
                },
                "empty_state": "reported as empty, not as met",
            },
        },
        "descriptive": ["answer type by label and state", "failures by stage and reason"],
        "report_layout": [dict(section) for section in REPORT_LAYOUT],
        "rules": {
            "evaluation_only": True,
            "after_results": (
                "no fit, threshold selection, vocabulary, metric or report-layout change "
                "unless reported explicitly as post-test analysis"
            ),
            "out_of_scope": "OOD datasets (TruthfulQA, science QA); a later, separate phase",
        },
        "package_versions": dict(cb.REQUIRED_PACKAGE_VERSIONS),
    }


def plan_id() -> str:
    return _sha256_text(canonical_json(plan_definition()))


# Frozen by D40. Any change to the plan changes this value and fails check_plan().
FROZEN_PLAN_ID: Final = "fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c"


def check_plan() -> str:
    current = plan_id()
    if current != FROZEN_PLAN_ID:
        raise FinalTestPlanError("the plan differs from the frozen triviaqa_final_test_plan_v1")
    return current


def check_final_test_inputs(
    *,
    combiner_files: Mapping[str, bytes],
    calibrator_files: Mapping[str, bytes],
    policy_file: bytes,
    expected_calibrators: Mapping[str, tuple[str, str]],
    expected_policy: tuple[str, str],
    plan: str,
    protocol: str | None = None,
    expected_combiners: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Refuse to start a final test unless every frozen input is exactly the recorded one.

    ``expected_calibrators`` and ``expected_policy`` are (content hash, file SHA-256) pairs
    recorded in D41. Checks: the plan ID and the calibration protocol ID are the frozen
    ones; the combiners are the D39 artifacts; each calibrator is the recorded one, from
    this protocol, and linked to its combiner; all calibrators share one calibration run and
    eligible-data digest; and the state policy is the recorded one, linked to the token-only
    calibrator and combiner.
    """
    protocol = cal.FROZEN_PROTOCOL_ID if protocol is None else protocol
    expected_combiners = cal.FROZEN_COMBINERS if expected_combiners is None else expected_combiners
    if plan != FROZEN_PLAN_ID or plan != plan_id():
        raise FinalTestPlanError("the final-test plan ID is not the frozen plan")
    if protocol != cal.FROZEN_PROTOCOL_ID or protocol != cal.protocol_id():
        raise FinalTestPlanError("the calibration protocol ID is not the frozen protocol")
    try:
        combiners = cal.check_combiners(combiner_files, expected_combiners)
    except cal.CalibrationError as error:
        raise FinalTestPlanError(str(error)) from error
    if set(calibrator_files) != set(cb.METHODS) or set(expected_calibrators) != set(cb.METHODS):
        raise FinalTestPlanError("exactly the four calibrators are needed")
    calibrators = {}
    for method in cb.METHODS:
        data = calibrator_files[method]
        content_hash, file_hash = expected_calibrators[method]
        if hashlib.sha256(data).hexdigest() != file_hash:
            raise FinalTestPlanError(f"the {method} calibrator file differs from the record")
        try:
            calibrator = cal.load_calibrator_artifact(
                data,
                expected_protocol_id=protocol,
                combiner=combiners[method],
                combiner_file_sha256=expected_combiners[method][1],
            )
        except cal.CalibrationError as error:
            raise FinalTestPlanError(f"the {method} calibrator is invalid: {error}") from error
        if calibrator["artifact_sha256"] != content_hash or calibrator["method"] != method:
            raise FinalTestPlanError(f"the {method} calibrator content differs from the record")
        calibrators[method] = calibrator
    runs = {(c["calibration_run_id"], c["eligible_data_digest"]) for c in calibrators.values()}
    if len(runs) != 1:
        raise FinalTestPlanError("the calibrators come from different calibration data")
    if hashlib.sha256(policy_file).hexdigest() != expected_policy[1]:
        raise FinalTestPlanError("the state-policy file differs from the record")
    token = calibrators[cal.DEPLOYMENT_METHOD]
    try:
        policy = sp.load_policy_artifact(
            policy_file,
            calibrator=token,
            calibrator_file_sha256=expected_calibrators[cal.DEPLOYMENT_METHOD][1],
            expected_protocol_id=protocol,
        )
    except sp.StatePolicyError as error:
        raise FinalTestPlanError(f"the state policy is invalid: {error}") from error
    if policy["artifact_sha256"] != expected_policy[0]:
        raise FinalTestPlanError("the state-policy content differs from the record")
    return {"combiners": combiners, "calibrators": calibrators, "policy": policy}
