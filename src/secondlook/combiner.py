"""L2 logistic-regression risk combiner over fixed uncertainty features (D38).

Model fitting for ``triviaqa_combiner_selection_v1``: a ``StandardScaler`` followed by an
L2-penalized ``LogisticRegression``, both from scikit-learn, fitted only on the rows they
are given. Every option that can change behaviour is pinned here, warnings during fitting
or prediction are failures, inputs are float64 and the feature order and class order are
fixed.

The fitted probability is an **uncalibrated** answer-incorrect score from a
training-partition fit. It is not a calibrated correctness probability and not a truth
signal: SecondLook measures uncertainty, and consistent answers can be consistently wrong.
Platt scaling and state thresholds belong to the calibration partition
(``secondlook.calibration``, ``secondlook.state_policy``); :func:`artifact_logit` gives them
the frozen model's raw logit.

This module also defines the small, tracked frozen-model artifact. It holds only versions,
digests, feature order, scaler and model parameters, selected ``C``, class order, solver
configuration and package versions; never question IDs, questions, aliases, answers, local
paths or timestamps.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import ThreadpoolController

from secondlook.datasets.triviaqa import canonical_json

__all__ = [
    "ARTIFACT_KEYS",
    "ARTIFACT_SCHEMA_VERSION",
    "BLAS_THREADS",
    "CANDIDATE_INPUTS",
    "CLASS_ORDER",
    "COMBINED",
    "C_GRID",
    "DIAGNOSTIC",
    "DIAGNOSTIC_INPUT",
    "EXCLUDED_INPUTS",
    "METHODS",
    "METHOD_INPUTS",
    "POSITIVE_CLASS",
    "PROTOCOL_VERSION",
    "REQUIRED_PACKAGE_VERSIONS",
    "SCALER_OPTIONS",
    "SELECTABLE_METHODS",
    "SEMANTIC",
    "SEMANTIC_INPUTS",
    "SINGLE",
    "SOLVER_OPTIONS",
    "TOKEN",
    "TOKEN_INPUTS",
    "CombinerError",
    "FittedCombiner",
    "artifact_bytes",
    "artifact_logit",
    "artifact_risk",
    "build_artifact",
    "check_package_versions",
    "estimator_parameters",
    "fit_combiner",
    "installed_package_versions",
    "load_artifact",
    "solver_configuration",
    "validate_artifact",
    "validate_feature_set",
]

PROTOCOL_VERSION: Final = "triviaqa_combiner_selection_v1"
ARTIFACT_SCHEMA_VERSION: Final = "secondlook.combiner_artifact.v1"

# The seven frozen candidate inputs (D36, EXPERIMENT_CONTRACT section 5), in canonical order.
# ``semantic_disagreement`` (1 - dominant_cluster_share) represents the affine pair; the
# share itself is never a model input.
TOKEN_INPUTS: Final = (
    "mean_nll",
    "negative_logprob_p10",
    "mean_token_entropy",
    "answer_token_count",
)
SEMANTIC_INPUTS: Final = ("sample_semantic_entropy", "semantic_disagreement", "cluster_count")
CANDIDATE_INPUTS: Final = (*TOKEN_INPUTS, *SEMANTIC_INPUTS)
DIAGNOSTIC_INPUT: Final = "minimum_selected_probability_diagnostic"
EXCLUDED_INPUTS: Final = frozenset({"dominant_cluster_share", "logprob_p10"})

SINGLE: Final = "single_feature"
SEMANTIC: Final = "semantic_only"
TOKEN: Final = "token_only"
COMBINED: Final = "combined"
DIAGNOSTIC: Final = "minimum_probability_diagnostic"
# Complexity order, simplest first. Only these four may be selected, frozen or deployed.
METHODS: Final = (SINGLE, SEMANTIC, TOKEN, COMBINED)
SELECTABLE_METHODS: Final = frozenset(METHODS)
# The feature tuples each method may use. S1 chooses one of seven inside the folds.
METHOD_INPUTS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {
    SINGLE: tuple((name,) for name in CANDIDATE_INPUTS),
    SEMANTIC: (SEMANTIC_INPUTS,),
    TOKEN: (TOKEN_INPUTS,),
    COMBINED: (CANDIDATE_INPUTS,),
    DIAGNOSTIC: ((DIAGNOSTIC_INPUT,),),
}

# Binary target: correct = 0, incorrect = 1. The positive (risk) class is incorrect.
CLASS_ORDER: Final = ({"value": 0, "label": "correct"}, {"value": 1, "label": "incorrect"})
POSITIVE_CLASS: Final = {"value": 1, "label": "incorrect"}
_POSITIVE_INDEX: Final = 1

C_GRID: Final = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)

# scikit-learn 1.9.1 LogisticRegression. ``penalty`` is deprecated in 1.8+ and left at its
# sentinel; ``l1_ratio=0.0`` is a pure L2 penalty. With fit_intercept the intercept is not
# penalized. The newton-cholesky objective is scikit-learn's:
#     mean_i log_loss_i + ||w||^2 / (2 * C * n)
# (equivalently C * sum_i log_loss_i + ||w||^2 / 2). ``random_state`` has no effect for
# this solver and is fixed only so that no option is left implicit.
SOLVER_OPTIONS: Final[Mapping[str, Any]] = {
    "l1_ratio": 0.0,
    "solver": "newton-cholesky",
    "tol": 1e-8,
    "max_iter": 100,
    "fit_intercept": True,
    "intercept_scaling": 1.0,
    "class_weight": None,
    "dual": False,
    "random_state": 0,
    "warm_start": False,
    "n_jobs": None,
    "verbose": 0,
}
_PENALTY_SENTINEL: Final = "deprecated"
SCALER_OPTIONS: Final[Mapping[str, Any]] = {"copy": True, "with_mean": True, "with_std": True}
BLAS_THREADS: Final = 1

REQUIRED_PACKAGE_VERSIONS: Final[Mapping[str, str]] = {
    "joblib": "1.6.0",
    "numpy": "2.4.6",
    "scikit-learn": "1.9.1",
    "scipy": "1.17.1",
    "threadpoolctl": "3.8.0",
}

ARTIFACT_KEYS: Final = frozenset(
    {
        "schema_version",
        "protocol_version",
        "protocol_id",
        "method",
        "training_run_id",
        "eligible_data_digest",
        "feature_order",
        "scaler",
        "coefficients",
        "intercept",
        "selected_c",
        "class_order",
        "positive_class",
        "solver_configuration",
        "package_versions",
        "artifact_sha256",
    }
)
_HEX_DIGITS: Final = frozenset("0123456789abcdef")


class CombinerError(ValueError):
    """Invalid input, a fitting failure, or an invalid frozen-model artifact."""


_CONTROLLER: list[ThreadpoolController] = []


def _single_thread() -> Any:
    """Limit BLAS/OpenMP pools to BLAS_THREADS. One controller is reused: creating it is slow."""
    if not _CONTROLLER:
        _CONTROLLER.append(ThreadpoolController())
    return _CONTROLLER[0].limit(limits=BLAS_THREADS)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX_DIGITS


# --- environment ------------------------------------------------------------------------------


def installed_package_versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in sorted(REQUIRED_PACKAGE_VERSIONS)}


def check_package_versions() -> dict[str, str]:
    """The exact pinned analysis packages must be installed; anything else is refused."""
    installed = installed_package_versions()
    if installed != dict(REQUIRED_PACKAGE_VERSIONS):
        raise CombinerError(
            f"analysis package versions {installed} differ from {dict(REQUIRED_PACKAGE_VERSIONS)}"
        )
    return installed


# --- validation -------------------------------------------------------------------------------


def validate_feature_set(features: Sequence[str]) -> tuple[str, ...]:
    """A feature tuple one of the candidate methods may use; anything else is refused."""
    names = tuple(features)
    if not names or len(set(names)) != len(names):
        raise CombinerError("a feature set must be non-empty and without duplicates")
    if set(names) & EXCLUDED_INPUTS:
        raise CombinerError(f"{sorted(set(names) & EXCLUDED_INPUTS)} are never model inputs")
    if not any(names in allowed for allowed in METHOD_INPUTS.values()):
        raise CombinerError(f"{names} is not a frozen candidate feature set")
    return names


def _check_c(c: object) -> float:
    if type(c) is not float or c not in C_GRID:
        raise CombinerError(f"C must be one of {C_GRID}")
    return c


def _matrix(values: Any, width: int) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.dtype != np.float64:
        raise CombinerError("feature values must be float64")
    if array.ndim != 2 or array.shape[1] != width or array.shape[0] == 0:
        raise CombinerError(f"feature values must have shape (n, {width}) with n > 0")
    if not np.all(np.isfinite(array)):
        raise CombinerError("feature values must be finite")
    return np.ascontiguousarray(array)


def _targets(values: Any, rows: int) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.dtype != np.int64 or array.shape != (rows,):
        raise CombinerError("targets must be an int64 vector matching the rows")
    if not set(np.unique(array).tolist()) <= {0, 1}:
        raise CombinerError("targets must be 0 (correct) or 1 (incorrect)")
    return array


def estimator_parameters(c: float) -> dict[str, Any]:
    """The complete ``get_params()`` the logistic regression must report."""
    return {**SOLVER_OPTIONS, "C": _check_c(c), "penalty": _PENALTY_SENTINEL}


def solver_configuration(c: float) -> dict[str, Any]:
    """Everything about the fit that is not data: estimator, options and execution."""
    return {
        "scaler": "sklearn.preprocessing.StandardScaler",
        "scaler_options": dict(SCALER_OPTIONS),
        "estimator": "sklearn.linear_model.LogisticRegression",
        "estimator_parameters": estimator_parameters(c),
        "objective": "mean_log_loss_plus_l2_over_2Cn_intercept_unpenalized",
        "blas_threads": BLAS_THREADS,
        "warnings": "error",
        "dtype": "float64",
    }


# --- fitting ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class FittedCombiner:
    """A scaler and logistic regression fitted together on the same rows."""

    features: tuple[str, ...]
    c: float
    scaler: StandardScaler
    model: LogisticRegression
    n_iter: int

    def predict_risk(self, values: Any) -> NDArray[np.float64]:
        """Uncalibrated P(incorrect) for rows in ``self.features`` order."""
        matrix = _matrix(values, len(self.features))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with _single_thread():
                probabilities = self.model.predict_proba(self.scaler.transform(matrix))
        risk = np.asarray(probabilities[:, _POSITIVE_INDEX], dtype=np.float64)
        if not np.all(np.isfinite(risk)):
            raise CombinerError("prediction produced a non-finite value")
        return risk

    def parameters(self) -> dict[str, Any]:
        return {
            "mean": [float(v) for v in self.scaler.mean_],
            "scale": [float(v) for v in self.scaler.scale_],
            "coefficients": [float(v) for v in self.model.coef_[0]],
            "intercept": float(self.model.intercept_[0]),
        }


def fit_combiner(values: Any, targets: Any, features: Sequence[str], c: float) -> FittedCombiner:
    """Standardize and fit on exactly these rows. Any warning or non-convergence fails."""
    names = validate_feature_set(features)
    c = _check_c(c)
    matrix = _matrix(values, len(names))
    y = _targets(targets, matrix.shape[0])
    if set(np.unique(y).tolist()) != {0, 1}:
        raise CombinerError("fitting needs both correct and incorrect rows")
    scaler = StandardScaler(**SCALER_OPTIONS)
    model = LogisticRegression(C=c, **SOLVER_OPTIONS)
    if model.get_params() != estimator_parameters(c):
        raise CombinerError("LogisticRegression parameters differ from the frozen configuration")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with _single_thread():
                scaler.fit(matrix)
                if np.any(scaler.var_ <= 0.0):
                    raise CombinerError("a feature is constant in the fitting rows")
                model.fit(scaler.transform(matrix), y)
    except Warning as exc:  # warnings were promoted to exceptions above
        raise CombinerError(f"fitting failed: {type(exc).__name__}: {exc}") from exc
    if [int(v) for v in model.classes_] != [entry["value"] for entry in CLASS_ORDER]:
        raise CombinerError("unexpected class order")
    n_iter = int(model.n_iter_[0])
    if n_iter >= int(SOLVER_OPTIONS["max_iter"]):
        raise CombinerError("the solver reached max_iter without converging")
    if not (np.all(np.isfinite(model.coef_)) and np.all(np.isfinite(model.intercept_))):
        raise CombinerError("non-finite fitted parameters")
    return FittedCombiner(names, c, scaler, model, n_iter)


# --- frozen-model artifact --------------------------------------------------------------------


def _artifact_hash(body: Mapping[str, Any]) -> str:
    return _sha256_text(canonical_json({k: v for k, v in body.items() if k != "artifact_sha256"}))


def build_artifact(
    fitted: FittedCombiner,
    *,
    method: str,
    protocol_id: str,
    training_run_id: str,
    eligible_data_digest: str,
) -> dict[str, Any]:
    """The tracked frozen-model record for one of the four selectable methods."""
    parameters = fitted.parameters()
    body: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_id": protocol_id,
        "method": method,
        "training_run_id": training_run_id,
        "eligible_data_digest": eligible_data_digest,
        "feature_order": list(fitted.features),
        "scaler": {"mean": parameters["mean"], "scale": parameters["scale"]},
        "coefficients": parameters["coefficients"],
        "intercept": parameters["intercept"],
        "selected_c": fitted.c,
        "class_order": [dict(entry) for entry in CLASS_ORDER],
        "positive_class": dict(POSITIVE_CLASS),
        "solver_configuration": solver_configuration(fitted.c),
        "package_versions": installed_package_versions(),
    }
    body["artifact_sha256"] = _artifact_hash(body)
    return validate_artifact(body, expected_protocol_id=protocol_id)


def _float_list(value: object, length: int, what: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise CombinerError(f"{what} must be a list of {length} numbers")
    for item in value:
        if type(item) is not float or not math.isfinite(item):
            raise CombinerError(f"{what} must hold finite floats")
    return value


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for k, v in value.items() for s in (*_strings(k), *_strings(v))]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def validate_artifact(
    data: Mapping[str, Any], *, expected_protocol_id: str | None = None
) -> dict[str, Any]:
    """Refuse anything but an exact, self-consistent frozen-model record."""
    if not isinstance(data, Mapping) or set(data) != ARTIFACT_KEYS:
        raise CombinerError("artifact keys differ from the frozen schema")
    artifact = dict(data)
    if artifact["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise CombinerError("unsupported artifact schema version")
    if artifact["protocol_version"] != PROTOCOL_VERSION:
        raise CombinerError("artifact is for a different protocol version")
    for key in ("protocol_id", "training_run_id", "eligible_data_digest", "artifact_sha256"):
        if not _is_hex64(artifact[key]):
            raise CombinerError(f"{key} must be a lowercase SHA-256 hex digest")
    if expected_protocol_id is not None and artifact["protocol_id"] != expected_protocol_id:
        raise CombinerError("artifact protocol ID differs from the frozen protocol")
    method = artifact["method"]
    if method not in SELECTABLE_METHODS:
        raise CombinerError(f"method {method!r} cannot be frozen")
    features = artifact["feature_order"]
    if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise CombinerError("feature_order must be a list of names")
    if tuple(features) not in METHOD_INPUTS[method]:
        raise CombinerError(f"feature order {features} is not allowed for {method}")
    n = len(features)
    scaler = artifact["scaler"]
    if not isinstance(scaler, Mapping) or set(scaler) != {"mean", "scale"}:
        raise CombinerError("scaler must hold exactly mean and scale")
    _float_list(scaler["mean"], n, "scaler mean")
    if any(v <= 0.0 for v in _float_list(scaler["scale"], n, "scaler scale")):
        raise CombinerError("scaler scale must be positive")
    _float_list(artifact["coefficients"], n, "coefficients")
    _float_list([artifact["intercept"]], 1, "intercept")
    c = _check_c(artifact["selected_c"])
    if artifact["class_order"] != [dict(entry) for entry in CLASS_ORDER]:
        raise CombinerError("class order differs from correct = 0, incorrect = 1")
    if artifact["positive_class"] != dict(POSITIVE_CLASS):
        raise CombinerError("the positive class must be incorrect = 1")
    if artifact["solver_configuration"] != solver_configuration(c):
        raise CombinerError("solver configuration differs from the frozen configuration")
    if artifact["package_versions"] != dict(REQUIRED_PACKAGE_VERSIONS):
        raise CombinerError("package versions differ from the pinned analysis packages")
    if any("/" in s or "\\" in s for s in _strings(artifact)):
        raise CombinerError("artifact strings may not contain path separators")
    if artifact["artifact_sha256"] != _artifact_hash(artifact):
        raise CombinerError("artifact hash does not match its content")
    return artifact


def artifact_bytes(artifact: Mapping[str, Any]) -> bytes:
    """Canonical UTF-8 JSON with a trailing newline. Floats keep their exact repr."""
    return (canonical_json(validate_artifact(artifact)) + "\n").encode("utf-8")


def load_artifact(data: bytes, *, expected_protocol_id: str | None = None) -> dict[str, Any]:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CombinerError("artifact is not UTF-8 JSON") from exc
    artifact = validate_artifact(parsed, expected_protocol_id=expected_protocol_id)
    if artifact_bytes(artifact) != data:
        raise CombinerError("artifact bytes are not canonical")
    return artifact


def artifact_logit(artifact: Mapping[str, Any], values: Any) -> NDArray[np.float64]:
    """The frozen model's raw logit z, in float64, from the stored parameters alone.

    z = intercept + sum_i coef_i * (x_i - mean_i) / scale_i, with ``values`` in the artifact's
    feature order. This unrounded value is the input of Platt scaling and of the state
    thresholds (D40). It is not a probability.
    """
    checked = validate_artifact(artifact)
    n = len(checked["feature_order"])
    matrix = _matrix(values, n)
    mean = np.asarray(checked["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(checked["scaler"]["scale"], dtype=np.float64)
    coefficients = np.asarray(checked["coefficients"], dtype=np.float64)
    with _single_thread():
        logits = ((matrix - mean) / scale) @ coefficients + checked["intercept"]
    result = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise CombinerError("the logit is not finite")
    return result


def artifact_risk(artifact: Mapping[str, Any], values: Any) -> NDArray[np.float64]:
    """Uncalibrated P(incorrect) from the stored parameters alone (no scikit-learn objects)."""
    return np.asarray(expit(artifact_logit(artifact, values)), dtype=np.float64)
