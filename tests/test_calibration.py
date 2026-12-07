"""Tests for secondlook.calibration.

Everything is SYNTHETIC: invented ledger records ("synqid..."), invented feature values and
combiners fitted on invented data. The only real files read are the four tracked, aggregate
D39 combiner artifacts (to check their recorded hashes). No partition, ledger or model store
is opened.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import state_policy as sp
from secondlook.datasets.triviaqa import question_ids_sha256
from secondlook.partition_evaluation import PartitionEvaluation
from test_combiner_selection import synthetic_evaluation

REPOSITORY = Path(__file__).resolve().parents[1]
FROZEN_PROTOCOL_ID = "88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9"
CAL_RUN = "c" * 64
D39 = {
    "single_feature": (
        "ce9bf16ea1d5ccd43da1f014e69f24a17220f2700261f298ee94d0dc6e883fc3",
        "3f4c70d4fd1bc02df346134e4296b1816f9a2529c3620eb078ab302710cac57f",
    ),
    "semantic_only": (
        "bacc4a3e40ad05e33e2a93b45eb3df3288f1087d84b2b85a2b3cfe263db41f30",
        "83c94bed2cff1712f1649f60cc36220b748066bb15e376881781fc344ea90940",
    ),
    "token_only": (
        "81965012ad8d87ff6d2dc817565804873e24ae5122eb0cacfc311537ea38f646",
        "0dfb35e347bb5139614d3709fd296899a2e891216cd24b54472ba1f3350377d7",
    ),
    "combined": (
        "9de379174148d7903d0dfebc25e30b9b5a264d839161de85e9d2069cff118b0a",
        "025499cb7da74320928ac52665c409056642ac7cd28f2e79b2011f4e843c6131",
    ),
}


# --- synthetic data ---------------------------------------------------------------------------


def calibration_values(rng: np.random.Generator, target: int) -> dict[str, Any]:
    """SYNTHETIC feature values: token and semantic inputs both shift with the target."""
    share = float(
        rng.choice(
            [1.0, 0.8, 0.6, 0.4], p=[0.4, 0.2, 0.2, 0.2] if target else [0.85, 0.1, 0.05, 0.0]
        )
    )
    clusters = {1.0: 1, 0.8: 2, 0.6: 2, 0.4: 3}[share]
    negative_p10 = float(1.0 + 0.9 * target + rng.normal())
    return {
        "mean_nll": float(1.0 + 0.8 * target + rng.normal()),
        "logprob_p10": -negative_p10,
        "negative_logprob_p10": negative_p10,
        "mean_token_entropy": float(1.0 + 0.5 * target + rng.normal()),
        "answer_token_count": int(rng.integers(1, 9)),
        "minimum_selected_probability_diagnostic": float(rng.random()),
        "sample_semantic_entropy": 0.0 if share == 1.0 else float(0.3 + rng.random()),
        "dominant_cluster_share": share,
        "semantic_disagreement": 1.0 - share,
        "cluster_count": clusters,
    }


def calibration_ledger(
    run_id: str = CAL_RUN, determinate: int = 400, ambiguous: int = 6, cant_tell: int = 3
) -> tuple[list[PartitionEvaluation], cal.CalibrationExpectation]:
    """SYNTHETIC calibration-partition ledger records and their expectation."""
    rng = np.random.default_rng(7)
    labels = ["incorrect" if rng.random() < 0.6 else "correct" for _ in range(determinate)]
    for position in range(ambiguous):
        labels.insert(7 * position + 3, "ambiguous")
    for position in range(cant_tell):
        labels.insert(11 * position + 5, "cant_tell")
    evaluations = []
    for ordinal, label in enumerate(labels):
        values = None if label == "cant_tell" else calibration_values(rng, int(label != "correct"))
        record = synthetic_evaluation(run_id, ordinal, label, values)
        evaluations.append(dataclasses.replace(record, partition="calibration"))
    ids = [e.question_id for e in evaluations]
    expectation = cal.CalibrationExpectation(
        len(evaluations), question_ids_sha256(ids), question_ids_sha256(sorted(ids)), "7" * 64
    )
    return evaluations, expectation


def synthetic_combiners() -> tuple[dict[str, bytes], dict[str, tuple[str, str]]]:
    """Four combiners fitted on INVENTED training data (never the real artifacts)."""
    rng = np.random.default_rng(11)
    evaluations = [
        synthetic_evaluation("5" * 64, i, label, calibration_values(rng, int(label == "incorrect")))
        for i, label in enumerate(
            "incorrect" if rng.random() < 0.6 else "correct" for _ in range(300)
        )
    ]
    records = [
        cs.EligibleRecord(e.ordinal, e.question_id, e.binary_target, cs._input_values(e.field_map))
        for e in evaluations
        if e.binary_target is not None
    ]
    data = cs.TrainingData.from_records("5" * 64, records, {})
    files = {}
    for method in cb.METHODS:
        features = ("mean_nll",) if method == cb.SINGLE else cb.METHOD_INPUTS[method][0]
        model = cb.fit_combiner(data.matrix[:, data.columns(features)], data.targets, features, 1.0)
        artifact = cb.build_artifact(
            model,
            method=method,
            protocol_id=cs.FROZEN_PROTOCOL_ID,
            training_run_id=cs.TRAINING_EXPECTATION.run_id,
            eligible_data_digest="8" * 64,
        )
        files[method] = cb.artifact_bytes(artifact)
    hashes = {
        m: (cb.load_artifact(files[m])["artifact_sha256"], hashlib.sha256(files[m]).hexdigest())
        for m in cb.METHODS
    }
    return files, hashes


def synthetic_result(resamples: int = 30) -> cal.CalibrationResult:
    evaluations, expectation = calibration_ledger()
    data = cal.calibration_data(evaluations, CAL_RUN, expectation)
    files, hashes = synthetic_combiners()
    combiners = cal.check_combiners(files, hashes)
    return cal.run_calibration(
        data,
        combiners,
        {m: h[1] for m, h in hashes.items()},
        protocol=FROZEN_PROTOCOL_ID,
        resamples=resamples,
    )


def logistic(n: int, slope: float, intercept: float, seed: int = 0) -> tuple[Any, Any]:
    """SYNTHETIC scores whose incorrect-probability follows a known logistic curve."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n) * 2.0
    y = (rng.random(n) < expit(slope * z + intercept)).astype(np.int64)
    return z, y


# --- protocol and frozen inputs ---------------------------------------------------------------


def test_protocol_is_frozen() -> None:
    assert cal.protocol_id() == cal.FROZEN_PROTOCOL_ID == FROZEN_PROTOCOL_ID
    assert cal.check_protocol() == FROZEN_PROTOCOL_ID
    d = cal.protocol_definition()
    assert d["protocol_version"] == "triviaqa_calibration_v1"
    assert d["platt"]["solver_configuration"]["estimator_parameters"]["C"] == "inf"
    assert d["platt"]["solver_configuration"]["label_smoothing"] == "none"
    assert d["platt"]["solver_configuration"]["min_slope"] == 1e-4
    assert d["platt"]["solver_configuration"]["min_class_count"] == 50
    assert d["crossfit"]["folds"] == 5
    assert d["crossfit"]["seed"] == "secondlook-calibration-crossfit-v1"
    assert d["metrics"]["ece_bins"] == 10
    assert d["metrics"]["selective_coverages"][0] == 0.05
    assert d["metrics"]["selective_coverages"][-1] == 1.0
    assert len(d["metrics"]["selective_coverages"]) == 20
    assert d["bootstrap"]["resamples"] == 2000
    assert d["bootstrap"]["seed_name"] == "secondlook-calibration-bootstrap-v1"
    assert len(d["comparisons"]["pairs"]) == 6
    assert d["combiners"]["deployment_method"] == "token_only"
    assert d["combiners"]["artifacts"] == {m: list(h) for m, h in D39.items()}
    assert d["calibration_input"]["record_count"] == 4000
    assert d["state_policy"] == sp.policy_definition()
    json.dumps(d, allow_nan=False)  # JSON-safe: C is recorded as "inf"


def test_any_protocol_change_changes_the_id(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in [
        ("MIN_SLOPE", 1e-3),
        ("CROSSFIT_SEED", "x"),
        ("ECE_BINS", 15),
        ("BOOTSTRAP_RESAMPLES", 1000),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(cal, name, value)
            assert cal.protocol_id() != FROZEN_PROTOCOL_ID
            with pytest.raises(cal.CalibrationError, match="frozen"):
                cal.check_protocol()
    with monkeypatch.context() as patch:
        patch.setattr(sp, "CONSISTENT_MAX_ERROR_UPPER_BOUND", 0.30)
        assert cal.protocol_id() != FROZEN_PROTOCOL_ID


def test_real_tracked_d39_combiners_pass_and_anything_else_is_refused() -> None:
    files = {
        m: (REPOSITORY / cal.COMBINER_DIRECTORY / f"{m}.json").read_bytes() for m in cb.METHODS
    }
    assert dict(cal.FROZEN_COMBINERS) == D39
    artifacts = cal.check_combiners(files)
    assert {a["method"] for a in artifacts.values()} == set(cb.METHODS)
    with pytest.raises(cal.CalibrationError, match="differs from D39"):
        cal.check_combiners({**files, "token_only": files["token_only"].replace(b"\n", b"\r\n")})
    with pytest.raises(cal.CalibrationError, match="four"):
        cal.check_combiners({m: files[m] for m in cb.METHODS if m != "combined"})
    with pytest.raises(cal.CalibrationError, match="differs from D39"):
        cal.check_combiners({**files, "token_only": files["combined"]})
    synthetic, hashes = synthetic_combiners()
    with pytest.raises(cal.CalibrationError, match="differs from D39"):
        cal.check_combiners(synthetic)  # invented combiners never pass as D39
    assert cal.check_combiners(synthetic, hashes)


def test_package_version_mismatch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    result = synthetic_result(5)
    token = result.calibrators["token_only"]
    monkeypatch.setattr(
        cb, "installed_package_versions", lambda: {**cb.REQUIRED_PACKAGE_VERSIONS, "scipy": "0"}
    )
    with pytest.raises(cb.CombinerError, match="package versions"):
        cb.check_package_versions()
    with pytest.raises(cal.CalibrationError, match="package versions"):
        cal.build_calibrator_artifact(
            result.final_fits["token_only"],
            method="token_only",
            protocol=FROZEN_PROTOCOL_ID,
            combiner={
                "artifact_sha256": token["combiner_artifact_sha256"],
                "protocol_id": token["combiner_protocol_id"],
                "training_run_id": token["training_run_id"],
                "method": "token_only",
            },
            combiner_file_sha256=token["combiner_file_sha256"],
            calibration_run_id=CAL_RUN,
            eligible_data_digest="9" * 64,
        )


# --- input --------------------------------------------------------------------------------------


def test_calibration_data_keeps_every_record_and_marks_only_determinate_ones() -> None:
    evaluations, expectation = calibration_ledger()
    data = cal.calibration_data(evaluations, CAL_RUN, expectation)
    counts = data.label_counts()
    assert counts["ambiguous"] == 6 and counts["cant_tell"] == 3
    assert len(data.records) == 409 and data.determinate.size == 400
    assert data.complete.size == 406
    assert all(data.records[i].target is not None for i in data.determinate)
    assert {data.records[i].label for i in data.determinate} <= {"correct", "incorrect"}
    assert np.all(np.diff(data.ordinals) > 0)
    again = cal.calibration_data(list(reversed(evaluations)), CAL_RUN, expectation)
    assert again.eligible_digest == data.eligible_digest


def test_ambiguous_records_never_reach_fitting_thresholds_or_metrics() -> None:
    evaluations, expectation = calibration_ledger()
    base = synthetic_result(5)
    ambiguous = [i for i, e in enumerate(evaluations) if e.correctness_label == "ambiguous"]
    changed = list(evaluations)
    for i in ambiguous:
        fields = dict(changed[i].fields)
        fields["mean_nll"] = 50.0  # extreme, would move every fit if it were used
        changed[i] = dataclasses.replace(changed[i], fields=tuple(fields.items()))
    data = cal.calibration_data(changed, CAL_RUN, expectation)
    files, hashes = synthetic_combiners()
    other = cal.run_calibration(
        data,
        cal.check_combiners(files, hashes),
        {m: h[1] for m, h in hashes.items()},
        protocol=FROZEN_PROTOCOL_ID,
        resamples=5,
    )
    assert other.data.eligible_digest == base.data.eligible_digest
    for m in cb.METHODS:
        assert other.calibrators[m] == base.calibrators[m]
        assert other.metrics[m]["values"] == base.metrics[m]["values"]
    assert other.policy == base.policy
    states = {other.data.records[i].label: other.states[i] for i in ambiguous}
    assert set(states.values()) <= {sp.CONSISTENT, sp.UNCERTAIN, sp.HIGH_RISK}


@pytest.mark.parametrize(
    "problem",
    ["training_partition", "other_run", "missing_record", "order_digest", "label_target"],
)
def test_calibration_data_refuses_the_wrong_ledger(problem: str) -> None:
    evaluations, expectation = calibration_ledger()
    run = CAL_RUN
    if problem == "training_partition":
        evaluations[5] = dataclasses.replace(evaluations[5], partition="training")
    elif problem == "other_run":
        run = "d" * 64
    elif problem == "missing_record":
        evaluations = evaluations[:-1]
    elif problem == "order_digest":
        expectation = dataclasses.replace(expectation, ordered_question_ids_sha256="0" * 64)
    else:
        target = next(e for e in evaluations if e.correctness_label == "correct")
        object.__setattr__(target, "binary_target", 1)
    with pytest.raises(cal.CalibrationError):
        cal.calibration_data(evaluations, run, expectation)


def test_calibration_run_and_manifest_checks() -> None:
    expectation = cal.CALIBRATION_EXPECTATION
    identity = {
        "partition": "calibration",
        "expected_count": 4000,
        "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
        "membership_sha256": expectation.membership_sha256,
        "jsonl_sha256": expectation.jsonl_sha256,
    }
    config = {
        "partition": identity,
        "record_limit": None,
        "correctness_policy_version": "exact_with_forward_containment_ambiguity_v1",
    }
    status = {"completed": True, "expected_count": 4000}
    cal.check_calibration_run(config, status, expectation)
    bad: list[tuple[Any, Any]] = [
        ({**config, "partition": {**identity, "partition": "training"}}, status),
        ({**config, "partition": {**identity, "partition": "final_test"}}, status),
        ({**config, "record_limit": 10}, status),
        ({**config, "partition": {**identity, "pilot_prefix_count": 500}}, status),
        ({**config, "partition": {**identity, "jsonl_sha256": "0" * 64}}, status),
        (config, {"completed": False, "expected_count": 4000}),
        (None, status),
    ]
    for c, s in bad:
        with pytest.raises(cal.CalibrationError):
            cal.check_calibration_run(c, s, expectation)
    manifest = json.loads((REPOSITORY / "data/manifests/triviaqa_partitions_v1.json").read_text())
    cal.check_calibration_manifest(manifest, expectation)  # tracked, aggregate-only manifest
    manifest["partitions"]["calibration"]["count"] = 3999
    with pytest.raises(cal.CalibrationError):
        cal.check_calibration_manifest(manifest, expectation)


# --- Platt scaling ------------------------------------------------------------------------------


def test_platt_is_the_unpenalized_maximum_likelihood_fit() -> None:
    z, y = logistic(4000, 1.3, -0.4)
    fit = cal.fit_platt(z, y)
    p = fit.probability(z)
    # score equations of the logistic likelihood hold at the MLE
    assert abs(np.sum(y - p)) < 1e-6 and abs(np.sum((y - p) * z)) < 1e-6
    assert fit.slope == pytest.approx(1.3, abs=0.15) and fit.slope > 0
    assert fit.intercept == pytest.approx(-0.4, abs=0.15)
    assert fit.n_correct + fit.n_incorrect == 4000 and fit.n_incorrect == int(y.sum())
    assert 0 < fit.n_iter < 100
    np.testing.assert_array_equal(p, expit(fit.slope * z + fit.intercept))


def test_platt_is_monotone_so_ranking_metrics_do_not_change() -> None:
    z, y = logistic(2000, 0.9, 0.2, seed=4)
    fit = cal.fit_platt(z, y)
    p = fit.probability(z)
    assert cs.auroc(y, p) == cs.auroc(y, z)
    assert cs.average_precision(y, p) == cs.average_precision(y, z)
    ordinals = np.arange(z.size, dtype=np.int64)
    assert np.array_equal(np.lexsort((ordinals, p)), np.lexsort((ordinals, z)))


def test_platt_orientation_incorrect_is_positive() -> None:
    z, y = logistic(1000, 2.0, 0.0, seed=1)
    assert cal.fit_platt(z, y).slope > 0
    with pytest.raises(cal.CalibrationError, match="slope"):
        cal.fit_platt(z, 1 - y)  # reversed relation: negative slope is refused


@pytest.mark.parametrize("case", ["separated", "quasi_separated", "few_correct", "few_wrong"])
def test_platt_fails_closed(case: str) -> None:
    if case == "separated":
        z = np.concatenate([np.linspace(-3, -1, 60), np.linspace(1, 3, 60)])
        y = np.repeat(np.array([0, 1], dtype=np.int64), 60)
        match = "separated"
    elif case == "quasi_separated":
        z = np.concatenate([np.linspace(-3, 0, 60), np.linspace(0, 3, 60)])
        y = np.repeat(np.array([0, 1], dtype=np.int64), 60)
        match = "separated"
    elif case == "few_correct":
        z, y = logistic(200, 1.0, 4.0)
        y[:] = 1
        y[:49] = 0
        match = "at least 50"
    else:
        z, y = logistic(200, 1.0, -4.0)
        y[:] = 0
        y[:49] = 1
        match = "at least 50"
    with pytest.raises(cal.CalibrationError, match=match):
        cal.fit_platt(z, y)


def test_platt_non_convergence_and_bad_inputs_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    z, y = logistic(1000, 1.0, 0.0)
    with pytest.raises(cal.CalibrationError):
        cal.fit_platt(z.astype(np.float32), y)
    with pytest.raises(cal.CalibrationError):
        cal.fit_platt(np.where(np.arange(z.size) == 3, np.nan, z), y)
    with pytest.raises(cal.CalibrationError):
        cal.fit_platt(z, y.astype(np.int32))
    monkeypatch.setattr(cal, "PLATT_OPTIONS", {**cal.PLATT_OPTIONS, "max_iter": 1})
    with pytest.raises(cal.CalibrationError, match=r"max_iter|ConvergenceWarning"):
        cal.fit_platt(z, y)


def test_platt_estimator_is_fully_pinned() -> None:
    params = cal.estimator_parameters()
    assert params["C"] == math.inf and params["solver"] == "newton-cholesky"
    assert params["tol"] == 1e-10 and params["max_iter"] == 100
    assert params["fit_intercept"] is True and params["class_weight"] is None
    assert cal.solver_configuration()["estimator_parameters"]["C"] == "inf"


# --- cross-fitting ------------------------------------------------------------------------------


def test_crossfit_folds_are_stratified_deterministic_and_run_specific() -> None:
    ids = [f"synqid{i:04d}" for i in range(503)]
    y = np.array([int(i % 3 == 0) for i in range(503)], dtype=np.int64)
    folds = cal.crossfit_folds(ids, y, CAL_RUN)
    assert np.array_equal(folds, cal.crossfit_folds(ids, y, CAL_RUN))
    assert not np.array_equal(folds, cal.crossfit_folds(ids, y, "e" * 64))
    for label in (0, 1):
        sizes = np.bincount(folds[y == label], minlength=5)
        assert sizes.max() - sizes.min() <= 1
    with pytest.raises(cal.CalibrationError, match="fewer than 5"):
        cal.crossfit_folds(ids[:8], np.array([0] * 4 + [1] * 4, dtype=np.int64), CAL_RUN)


def test_crossfit_never_fits_on_the_records_it_predicts() -> None:
    z, y = logistic(600, 1.0, 0.3)
    ordinals = np.arange(600, dtype=np.int64) * 2
    folds = cal.crossfit_folds([f"q{i}" for i in range(600)], y, CAL_RUN)
    seen: list[set[int]] = []

    def spy(zz: Any, yy: Any) -> cal.PlattFit:
        seen.append({int(o) for o in ordinals if z[ordinals // 2 == o // 2][0] in set(zz)})
        return cal.fit_platt(zz, yy)

    result = cal.crossfit(z, y, folds, ordinals, fit=spy)
    assert len(result.folds) == 5 and len(seen) == 5
    for (fold, fit, held_out), used in zip(result.folds, seen, strict=True):
        assert not held_out & used
        mask = folds == fold
        assert held_out == {int(o) for o in ordinals[mask]}
        np.testing.assert_array_equal(result.probability[mask], fit.probability(z[mask]))
    assert np.all(np.isfinite(result.probability))


def test_all_methods_share_one_fold_assignment() -> None:
    result = synthetic_result(5)
    y = result.data.targets
    assert np.array_equal(result.folds, cal.crossfit_folds(result.data.question_ids, y, CAL_RUN))
    held = [{frozenset(h) for _, _, h in result.crossfits[m].folds} for m in cb.METHODS]
    assert all(h == held[0] for h in held)


# --- metrics ------------------------------------------------------------------------------------


def test_ece_and_reliability_by_hand() -> None:
    y = np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.int64)
    p = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0])
    ordinals = np.arange(10, dtype=np.int64)
    # equal width: each record in its own bin; equal mass with n = 10: one record per bin
    expected = np.mean(np.abs(p - y))
    assert cal.ece(y, p, ordinals, "equal_width") == pytest.approx(expected, abs=1e-15)
    assert cal.ece(y, p, ordinals, "equal_mass") == pytest.approx(expected, abs=1e-15)
    rows = cal.reliability(y, p, ordinals, "equal_width")
    assert [r["n"] for r in rows] == [1] * 10  # p = 1.0 is in the last bin
    assert rows[9]["mean_probability"] == 1.0 and rows[9]["observed_error"] == 1.0


def test_ece_bins_empty_bins_and_ties() -> None:
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.9, 0.1, 1.0])
    ordinals = np.array([3, 1, 2, 0], dtype=np.int64)
    width = cal.reliability(y, p, ordinals, "equal_width")
    assert [r["n"] for r in width] == [0, 1, 0, 0, 0, 0, 0, 0, 0, 3]
    assert width[0]["mean_probability"] is None and "wilson_95" not in width[0]
    assert cal.ece(y, p, ordinals, "equal_width") == pytest.approx(
        (1 * 0.1 + 3 * abs((0.9 + 0.9 + 1.0) / 3 - 2 / 3)) / 4, abs=1e-15
    )
    mass = cal.reliability(y, p, ordinals, "equal_mass")
    assert sum(r["n"] for r in mass) == 4 and sum(1 for r in mass if r["n"]) == 4
    # ties at 0.9 broken by ordinal: ordinal 1 ranks before ordinal 3
    bins = cal._bins(p, ordinals, "equal_mass")
    assert bins[1] < bins[0]
    big = np.linspace(0.0, 1.0, 1001)
    sizes = np.bincount(cal._bins(big, np.arange(1001, dtype=np.int64), "equal_mass"))
    assert sizes.max() - sizes.min() <= 1 and sizes.size == 10


def test_wilson_interval_known_values() -> None:
    low, high = cal.wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.27753, abs=1e-5)
    low, high = cal.wilson_interval(5, 10)
    assert low == pytest.approx(0.23659, abs=1e-5) and high == pytest.approx(0.76341, abs=1e-5)
    with pytest.raises(cal.CalibrationError):
        cal.wilson_interval(3, 0)


def test_selective_table_keeps_the_lowest_probabilities() -> None:
    y = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    p = np.linspace(0.01, 0.99, 20)
    rows = cal.selective_table(y, p, np.arange(20, dtype=np.int64))
    assert [r["kept"] for r in rows] == list(range(1, 21))
    assert rows[0]["risk"] == 0.0 and rows[1]["risk"] == 0.5
    assert all(r["accuracy"] == pytest.approx(1 - r["risk"]) for r in rows)
    assert rows[-1]["risk"] == pytest.approx(y.mean())


def test_bootstrap_is_paired_deterministic_and_covers_every_pair() -> None:
    z, y = logistic(300, 1.0, 0.5)
    ordinals = np.arange(300, dtype=np.int64)
    probabilities = {m: expit(z * (1 + k / 10)) for k, m in enumerate(cb.METHODS)}
    first = cal.bootstrap(y, probabilities, ordinals, resamples=25)
    second = cal.bootstrap(y, probabilities, ordinals, resamples=25)
    assert first == second
    assert set(first["pairs"]) == {f"{a}-{b}" for a, b in cs.PAIRS} and len(first["pairs"]) == 6
    for method in cb.METHODS:
        for low, high in first["methods"][method]["metrics"].values():
            assert low <= high
        assert len(first["methods"][method]["selective_risk"]) == 20
    # monotone transforms of one score: ranking deltas are exactly zero in every replicate
    assert first["pairs"]["token_only-single_feature"]["auroc"] == [0.0, 0.0]
    assert cal.bootstrap_seed() == int(
        hashlib.sha256(b"secondlook-calibration-bootstrap-v1").hexdigest()[:16], 16
    )


# --- calibrator artifact ------------------------------------------------------------------------


def test_calibrator_artifacts_link_to_their_combiners_and_round_trip() -> None:
    result = synthetic_result(5)
    _, hashes = synthetic_combiners()
    for method in cb.METHODS:
        artifact = result.calibrators[method]
        data = cal.calibrator_artifact_bytes(artifact, frozen_combiners=hashes)
        loaded = cal.load_calibrator_artifact(
            data, expected_protocol_id=FROZEN_PROTOCOL_ID, frozen_combiners=hashes
        )
        assert loaded == artifact and set(loaded) == cal.CALIBRATOR_KEYS
        assert loaded["combiner_artifact_sha256"] == hashes[method][0]
        assert loaded["combiner_file_sha256"] == hashes[method][1]
        assert loaded["slope"] == result.final_fits[method].slope
        assert loaded["calibration_run_id"] == CAL_RUN
        with pytest.raises(cal.CalibrationError, match="D39"):
            cal.validate_calibrator_artifact(artifact)  # invented combiners are not D39
        with pytest.raises(cal.CalibrationError, match="canonical"):
            cal.load_calibrator_artifact(data.replace(b"\n", b"\r\n"), frozen_combiners=hashes)
        text = data.decode("utf-8")
        assert "synqid" not in text and "created" not in text and ":\\\\" not in text


@pytest.mark.parametrize(
    "change",
    [
        {"slope": -0.5},
        {"slope": 5e-5},
        {"intercept": "0.5"},
        {"n_fit": 1},
        {"n_correct": 10, "n_fit": 210},
        {"method": "minimum_probability_diagnostic"},
        {"input": "probability"},
        {"protocol_version": "triviaqa_calibration_v2"},
        {"combiner_protocol_id": "0" * 64},
        {"package_versions": {"scikit-learn": "1.0"}},
        {"positive_class": {"value": 0, "label": "correct"}},
    ],
)
def test_invalid_calibrators_are_refused(change: dict[str, Any]) -> None:
    result = synthetic_result(5)
    _, hashes = synthetic_combiners()
    data = {**result.calibrators["token_only"], **change}
    data["artifact_sha256"] = cal._artifact_hash(data)
    with pytest.raises(cal.CalibrationError):
        cal.validate_calibrator_artifact(data, frozen_combiners=hashes)


def test_calibrator_refuses_a_different_combiner_or_file() -> None:
    result = synthetic_result(5)
    files, hashes = synthetic_combiners()
    combiners = cal.check_combiners(files, hashes)
    token = result.calibrators["token_only"]
    cal.validate_calibrator_artifact(
        token, combiner=combiners["token_only"], combiner_file_sha256=hashes["token_only"][1]
    )
    with pytest.raises(cal.CalibrationError, match="combiner"):
        cal.validate_calibrator_artifact(token, combiner=combiners["combined"])
    with pytest.raises(cal.CalibrationError, match="file"):
        cal.validate_calibrator_artifact(
            token, combiner=combiners["token_only"], combiner_file_sha256="0" * 64
        )
    with pytest.raises(cal.CalibrationError, match="protocol"):
        cal.validate_calibrator_artifact(
            token, expected_protocol_id="0" * 64, frozen_combiners=hashes
        )


# --- whole protocol -----------------------------------------------------------------------------


def test_run_calibration_is_deterministic_and_aggregate_only() -> None:
    first, second = synthetic_result(20), synthetic_result(20)
    summary = json.dumps(first.summary(), sort_keys=True, allow_nan=False)
    assert summary == json.dumps(second.summary(), sort_keys=True, allow_nan=False)
    assert first.policy == second.policy and first.calibrators == second.calibrators
    assert "synqid" not in summary
    rows = first.score_rows()
    assert len(rows) == len(first.data.records)
    assert rows[0]["question_id"].startswith("synqid")
    for row in rows:
        if row["analysis_status"] != "complete":
            assert row["risk_state"] == "not_assessed" and row["z"]["token_only"] is None
        else:
            assert row["risk_state"] != "not_assessed"
        if row["binary_target"] is None:
            assert row["crossfit_fold"] is None
            assert row["crossfit_probability"]["token_only"] is None


def test_states_follow_the_policy_and_metrics_use_crossfitted_probabilities() -> None:
    result = synthetic_result(5)
    lo = result.policy["consistent"]["threshold_z"]
    hi = result.policy["high_risk"]["threshold_z"]
    for row in result.score_rows():
        expected = sp.assign_state(
            row["analysis_status"],
            row["z"]["token_only"],
            row["dominant_cluster_share"],
            consistent_threshold=lo,
            high_risk_threshold=hi,
        )
        assert row["risk_state"] == expected
    y, ordinals = result.data.targets, result.data.ordinals
    for m in cb.METHODS:
        p = result.crossfits[m].probability
        assert result.metrics[m]["values"] == cal.metric_values(y, p, ordinals)
        final = result.final_fits[m].probability(
            result.logits[m][[list(result.data.complete).index(i) for i in result.data.determinate]]
        )
        assert not np.array_equal(final, p)  # in-sample probabilities are not the evidence
    table = {row["risk_state"]: row for row in result.state_table()}
    assert table["not_assessed"]["records"] == 3 and table["not_assessed"]["determinate"] == 0
    assert sum(row["determinate"] for row in table.values()) == 400


def test_calibration_fitting_imports_no_torch_or_transformers() -> None:
    code = (
        "import sys\n"
        "sys.path[:0] = ['src', 'tests', 'experiments']\n"
        "import test_calibration as t\n"
        "t.synthetic_result(3)\n"
        "import secondlook.final_test_plan\n"
        "names = ('torch', 'transformers', 'duckdb', 'secondlook.analysis', 'secondlook.nli')\n"
        "for name in names:\n"
        "    assert name not in sys.modules, name\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPOSITORY, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_a_failing_crossfit_fold_stops_the_run_and_names_the_fold() -> None:
    z, y = logistic(400, 1.0, 0.0)
    ids = [f"synqid{i:04d}" for i in range(y.size)]
    folds = cal.crossfit_folds(ids, y, CAL_RUN)
    ordinals = np.arange(y.size, dtype=np.int64)

    def refuse(_z: Any, _y: Any) -> cal.PlattFit:
        raise cal.CalibrationError("synthetic refusal")

    with pytest.raises(cal.CalibrationError, match="cross-fit fold 0: synthetic refusal"):
        cal.crossfit(z, y, folds, ordinals, fit=refuse)
