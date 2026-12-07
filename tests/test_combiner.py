"""Tests for secondlook.combiner. All data here is SYNTHETIC (invented random numbers)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import expit

from secondlook import combiner as cb

REPOSITORY = Path(__file__).resolve().parents[1]
HEX = "ab" * 32


def synthetic_xy(n: int = 200, width: int = 7, seed: int = 0) -> tuple[Any, Any]:
    """SYNTHETIC: the first column raises the chance of the incorrect (1) class."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, width))
    y = (x[:, 0] + rng.normal(size=n) > 0).astype(np.int64)
    return x, y


def fitted(c: float = 1.0) -> tuple[cb.FittedCombiner, NDArray[np.float64]]:
    x, y = synthetic_xy()
    return cb.fit_combiner(x, y, cb.CANDIDATE_INPUTS, c), x


def artifact(method: str = cb.COMBINED) -> dict[str, Any]:
    model, _ = fitted()
    return cb.build_artifact(
        model, method=method, protocol_id=HEX, training_run_id=HEX, eligible_data_digest=HEX
    )


def resign(data: dict[str, Any]) -> dict[str, Any]:
    data["artifact_sha256"] = cb._artifact_hash(data)
    return data


def test_installed_analysis_packages_are_the_pinned_versions() -> None:
    assert cb.check_package_versions() == dict(cb.REQUIRED_PACKAGE_VERSIONS)


def test_package_version_mismatch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "installed_package_versions", lambda: {"scikit-learn": "0.0"})
    with pytest.raises(cb.CombinerError, match="package versions"):
        cb.check_package_versions()


def test_estimator_configuration_is_fully_pinned() -> None:
    model, _ = fitted(0.1)
    assert model.model.get_params() == cb.estimator_parameters(0.1)
    params = cb.estimator_parameters(0.1)
    assert params["solver"] == "newton-cholesky" and params["l1_ratio"] == 0.0
    assert params["tol"] == 1e-8 and params["max_iter"] == 100 and params["C"] == 0.1
    assert params["fit_intercept"] is True and params["class_weight"] is None
    assert model.scaler.get_params() == dict(cb.SCALER_OPTIONS)
    assert 0 < model.n_iter < 100


def test_class_order_and_positive_orientation() -> None:
    model, x = fitted()
    assert [int(v) for v in model.model.classes_] == [0, 1]
    assert model.model.coef_[0][0] > 0  # higher first input -> more incorrect in this data
    low, high = x.copy(), x.copy()
    low[:, 0], high[:, 0] = -2.0, 2.0
    assert np.all(model.predict_risk(high) > model.predict_risk(low))


def test_serialized_parameters_reproduce_scikit_learn_predictions() -> None:
    model, x = fitted()
    data = artifact()
    loaded = cb.load_artifact(cb.artifact_bytes(data), expected_protocol_id=HEX)
    assert loaded["coefficients"] == [float(v) for v in model.model.coef_[0]]
    assert loaded["intercept"] == float(model.model.intercept_[0])
    assert loaded["scaler"] == {
        "mean": [float(v) for v in model.scaler.mean_],
        "scale": [float(v) for v in model.scaler.scale_],
    }
    np.testing.assert_allclose(cb.artifact_risk(loaded, x), model.predict_risk(x), atol=1e-12)
    np.testing.assert_allclose(
        model.predict_risk(x), model.model.predict_proba(model.scaler.transform(x))[:, 1], atol=0
    )


def test_artifact_logit_reproduces_the_decision_function_and_the_risk() -> None:
    """Platt input (D40): the raw logit, unrounded, from the stored parameters alone."""
    model, x = fitted()
    loaded = cb.load_artifact(cb.artifact_bytes(artifact()), expected_protocol_id=HEX)
    z = cb.artifact_logit(loaded, x)
    assert z.dtype == np.float64 and z.shape == (x.shape[0],)
    decision = model.model.decision_function(model.scaler.transform(x))
    np.testing.assert_allclose(z, decision, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(cb.artifact_risk(loaded, x), expit(z))
    assert not np.all(z == np.round(z, 6))  # not rounded
    # incorrect is positive: a larger first input gives a larger logit in this data
    low, high = x.copy(), x.copy()
    low[:, 0], high[:, 0] = -2.0, 2.0
    assert np.all(cb.artifact_logit(loaded, high) > cb.artifact_logit(loaded, low))
    with pytest.raises(cb.CombinerError, match="float64"):
        cb.artifact_logit(loaded, x.astype(np.float32))
    with pytest.raises(cb.CombinerError):
        cb.artifact_logit({**loaded, "intercept": 1.5}, x)  # hash no longer matches


def test_scaler_uses_only_the_fitting_rows() -> None:
    x, y = synthetic_xy()
    model = cb.fit_combiner(x[:100], y[:100], cb.CANDIDATE_INPUTS, 1.0)
    np.testing.assert_array_equal(model.scaler.mean_, x[:100].mean(axis=0))
    assert not np.allclose(model.scaler.mean_, x.mean(axis=0))


def test_convergence_failure_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "SOLVER_OPTIONS", {**cb.SOLVER_OPTIONS, "max_iter": 1})
    x, y = synthetic_xy()
    with pytest.raises(cb.CombinerError, match="ConvergenceWarning"):
        cb.fit_combiner(x, y, cb.CANDIDATE_INPUTS, 1.0)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda x, y: (x.astype(np.float32), y), "float64"),
        (lambda x, y: (np.where(np.arange(x.size).reshape(x.shape) == 3, np.nan, x), y), "finite"),
        (lambda x, y: (x, y.astype(np.int32)), "int64"),
        (lambda x, y: (x, np.ones_like(y)), "both"),
        (lambda x, y: (x, np.where(y == 1, 2, y)), "0 \\(correct\\)"),
        (lambda x, y: (np.column_stack([np.ones(len(x)), x[:, 1:]]), y), "constant"),
        (lambda x, y: (x[:, :3], y), "shape"),
    ],
)
def test_invalid_inputs_are_refused(change: Any, match: str) -> None:
    x, y = synthetic_xy()
    x, y = change(x, y)
    with pytest.raises(cb.CombinerError, match=match):
        cb.fit_combiner(x, y, cb.CANDIDATE_INPUTS, 1.0)


@pytest.mark.parametrize(
    "features",
    [
        ("dominant_cluster_share",),
        ("logprob_p10",),
        ("semantic_disagreement", "dominant_cluster_share"),
        ("mean_nll", "cluster_count"),
        ("mean_nll", "mean_nll"),
        (),
        tuple(reversed(cb.CANDIDATE_INPUTS)),
    ],
)
def test_only_frozen_feature_sets_are_allowed(features: tuple[str, ...]) -> None:
    with pytest.raises(cb.CombinerError):
        cb.validate_feature_set(features)


def test_frozen_feature_sets() -> None:
    assert cb.CANDIDATE_INPUTS == (
        "mean_nll",
        "negative_logprob_p10",
        "mean_token_entropy",
        "answer_token_count",
        "sample_semantic_entropy",
        "semantic_disagreement",
        "cluster_count",
    )
    assert cb.METHODS == ("single_feature", "semantic_only", "token_only", "combined")
    assert "answer_token_count" in cb.TOKEN_INPUTS
    assert "dominant_cluster_share" not in cb.CANDIDATE_INPUTS
    assert cb.DIAGNOSTIC_INPUT not in cb.CANDIDATE_INPUTS
    assert (cb.DIAGNOSTIC_INPUT,) not in cb.METHOD_INPUTS[cb.SINGLE]
    assert cb.C_GRID == (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


@pytest.mark.parametrize("c", [1, 0.5, 1000.0, float("nan")])
def test_c_outside_the_grid_is_refused(c: Any) -> None:
    x, y = synthetic_xy()
    with pytest.raises(cb.CombinerError, match="C must be"):
        cb.fit_combiner(x, y, cb.CANDIDATE_INPUTS, c)


def test_artifact_schema_holds_only_allowed_content() -> None:
    data = artifact()
    assert set(data) == cb.ARTIFACT_KEYS
    assert data["feature_order"] == list(cb.CANDIDATE_INPUTS)
    assert data["class_order"] == [
        {"value": 0, "label": "correct"},
        {"value": 1, "label": "incorrect"},
    ]
    assert data["positive_class"] == {"value": 1, "label": "incorrect"}
    assert data["package_versions"] == dict(cb.REQUIRED_PACKAGE_VERSIONS)
    text = cb.artifact_bytes(data).decode("utf-8")
    for forbidden in ("question", "alias", "answer_text", "created", "time", "path", ":\\"):
        assert forbidden not in text
    assert cb.load_artifact(cb.artifact_bytes(data)) == data


def test_diagnostic_and_unknown_methods_cannot_be_frozen() -> None:
    x, y = synthetic_xy(width=1)
    model = cb.fit_combiner(x, y, (cb.DIAGNOSTIC_INPUT,), 1.0)
    with pytest.raises(cb.CombinerError, match="cannot be frozen"):
        cb.build_artifact(
            model,
            method=cb.DIAGNOSTIC,
            protocol_id=HEX,
            training_run_id=HEX,
            eligible_data_digest=HEX,
        )


def _tamper(key: str, value: Any) -> dict[str, Any]:
    data = artifact()
    data[key] = value
    return resign(data)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (lambda: {**artifact(), "question_id": "x"}, "keys"),
        (lambda: {**artifact(), "created_at": "2026-12-07"}, "keys"),
        (lambda: {k: v for k, v in artifact().items() if k != "intercept"}, "keys"),
        (lambda: {**artifact(), "intercept": 0.5}, "hash"),
        (lambda: _tamper("schema_version", "v0"), "schema"),
        (lambda: _tamper("protocol_id", "x"), "SHA-256"),
        (lambda: _tamper("method", cb.TOKEN), "not allowed"),
        (lambda: _tamper("method", cb.DIAGNOSTIC), "cannot be frozen"),
        (lambda: _tamper("feature_order", list(reversed(cb.CANDIDATE_INPUTS))), "not allowed"),
        (lambda: _tamper("coefficients", [1.0]), "coefficients"),
        (lambda: _tamper("coefficients", [1] * 7), "finite floats"),
        (lambda: _tamper("scaler", {"mean": [0.0] * 7, "scale": [0.0] * 7}), "positive"),
        (lambda: _tamper("selected_c", 2.0), "C must be"),
        (lambda: _tamper("positive_class", {"value": 0, "label": "correct"}), "positive"),
        (lambda: _tamper("class_order", [{"value": 1, "label": "incorrect"}]), "class order"),
        (lambda: _tamper("package_versions", {"scikit-learn": "1.0"}), "package"),
        (lambda: _tamper("solver_configuration", cb.solver_configuration(10.0)), "solver"),
    ],
)
def test_invalid_artifacts_are_refused(data: Any, match: str) -> None:
    with pytest.raises(cb.CombinerError, match=match):
        cb.validate_artifact(data())


def test_artifact_bytes_must_be_canonical_and_for_the_protocol() -> None:
    data = artifact()
    raw = cb.artifact_bytes(data)
    with pytest.raises(cb.CombinerError, match="canonical"):
        cb.load_artifact(json.dumps(data, indent=1).encode("utf-8"))
    with pytest.raises(cb.CombinerError, match="protocol ID"):
        cb.load_artifact(raw, expected_protocol_id="cd" * 32)
    with pytest.raises(cb.CombinerError, match="UTF-8 JSON"):
        cb.load_artifact(b"\xff")


def test_module_imports_no_model_code() -> None:
    code = (
        "import sys\n"
        "import secondlook.combiner, secondlook.combiner_selection\n"
        "for name in ('torch', 'transformers', 'duckdb', 'secondlook.analysis',"
        " 'secondlook.generation', 'secondlook.nli', 'secondlook.storage'):\n"
        "    assert name not in sys.modules, name\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
