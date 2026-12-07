"""Calibration-partition Platt scaling and diagnostics, protocol ``triviaqa_calibration_v1`` (D40).

``docs/CALIBRATION_PROTOCOL.md`` describes every choice frozen here. In short:

- The only input is the completed evaluation ledger of the TriviaQA **calibration**
  partition and the four frozen D39 combiners. Training, final test, reserve and source test
  are not inputs.
- The Platt input is each frozen combiner's raw logit ``z`` (:func:`combiner.artifact_logit`),
  float64 and never rounded. Incorrect is the positive class (1).
- Platt scaling is plain maximum-likelihood logistic regression of the target on ``z``
  (``C=inf``, no label smoothing, ``z`` not standardized), one BLAS thread, every warning a
  failure. Non-convergence, non-finite parameters, (quasi-)separation, a slope below 1e-4 or
  fewer than 50 records of either class stop the run.
- A positive slope makes Platt scaling monotone: it changes how the score reads as a
  probability, not its ranking, so AUROC, AUPRC and selective accuracy equal those of ``z``.
- Diagnostics use deterministic label-stratified 5-fold cross-fitted probabilities (the same
  folds for all four methods). The final calibrators are fitted once on every determinate
  record and are never scored in-sample as evidence.
- Ambiguous and can't-tell records never enter fitting, thresholds or binary metrics.

Calibrated probabilities estimate how often answers like these were labelled incorrect on
the calibration partition. They are not a truth signal, they are not calibrated for single
tokens or sentences, and agreement between samples is not correctness.

This module imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import state_policy as sp
from secondlook.correctness import AMBIGUOUS, CORRECT, INCORRECT, POLICY_VERSION
from secondlook.datasets import partitions as pt
from secondlook.datasets.triviaqa import canonical_json, question_ids_sha256

if TYPE_CHECKING:
    from secondlook.partition_evaluation import PartitionEvaluation

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "CALIBRATION_EXPECTATION",
    "CALIBRATOR_SCHEMA_VERSION",
    "CROSSFIT_FOLDS",
    "ECE_BINS",
    "FROZEN_COMBINERS",
    "FROZEN_PROTOCOL_ID",
    "MIN_CLASS_COUNT",
    "MIN_SLOPE",
    "PROTOCOL_VERSION",
    "SELECTIVE_COVERAGES",
    "CalibrationData",
    "CalibrationError",
    "CalibrationExpectation",
    "CalibrationResult",
    "PlattFit",
    "bootstrap",
    "build_calibrator_artifact",
    "calibration_data",
    "calibrator_artifact_bytes",
    "calibrator_probability",
    "check_calibration_run",
    "check_combiners",
    "check_protocol",
    "crossfit",
    "crossfit_folds",
    "ece",
    "fit_platt",
    "load_calibrator_artifact",
    "protocol_definition",
    "protocol_id",
    "reliability",
    "run_calibration",
    "selective_table",
    "validate_calibrator_artifact",
    "wilson_interval",
]

PROTOCOL_VERSION: Final = "triviaqa_calibration_v1"
CALIBRATOR_SCHEMA_VERSION: Final = "secondlook.platt_calibrator.v1"
RESULT_SCHEMA_VERSION: Final = "secondlook.calibration_result.v1"
SCORE_INPUT: Final = "combiner_raw_logit"
DEPLOYMENT_METHOD: Final = cb.TOKEN
CALIBRATED_METHODS: Final = cb.METHODS

CROSSFIT_ALGORITHM: Final = "sha256_label_stratified_folds_v1"
CROSSFIT_SEED: Final = "secondlook-calibration-crossfit-v1"
CROSSFIT_LEVEL: Final = "calibration"
CROSSFIT_FOLDS: Final = 5
MIN_CLASS_COUNT: Final = 50
MIN_SLOPE: Final = 1e-4

ECE_BINS: Final = 10
EQUAL_MASS: Final = "equal_mass"
EQUAL_WIDTH: Final = "equal_width"
SELECTIVE_COVERAGES: Final = tuple(k / 20 for k in range(1, 21))
BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED_NAME: Final = "secondlook-calibration-bootstrap-v1"
CI_LEVEL: Final = 0.95
METRIC_NAMES: Final = ("auroc", "auprc", "brier", "log_loss", "ece_equal_mass", "ece_equal_width")

# scikit-learn 1.9.1 LogisticRegression on the single column z. C=inf is unpenalized maximum
# likelihood; ``l1_ratio`` is then irrelevant and fixed only so that no option is implicit.
PLATT_OPTIONS: Final[Mapping[str, Any]] = {
    "C": math.inf,
    "l1_ratio": 0.0,
    "solver": "newton-cholesky",
    "tol": 1e-10,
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

# D39: the four frozen combiners, by content hash and by file SHA-256. Nothing else is accepted.
COMBINER_DIRECTORY: Final = "data/combiners/triviaqa_combiner_selection_v1"
FROZEN_COMBINERS: Final[Mapping[str, tuple[str, str]]] = {
    cb.SINGLE: (
        "ce9bf16ea1d5ccd43da1f014e69f24a17220f2700261f298ee94d0dc6e883fc3",
        "3f4c70d4fd1bc02df346134e4296b1816f9a2529c3620eb078ab302710cac57f",
    ),
    cb.SEMANTIC: (
        "bacc4a3e40ad05e33e2a93b45eb3df3288f1087d84b2b85a2b3cfe263db41f30",
        "83c94bed2cff1712f1649f60cc36220b748066bb15e376881781fc344ea90940",
    ),
    cb.TOKEN: (
        "81965012ad8d87ff6d2dc817565804873e24ae5122eb0cacfc311537ea38f646",
        "0dfb35e347bb5139614d3709fd296899a2e891216cd24b54472ba1f3350377d7",
    ),
    cb.COMBINED: (
        "9de379174148d7903d0dfebc25e30b9b5a264d839161de85e9d2069cff118b0a",
        "025499cb7da74320928ac52665c409056642ac7cd28f2e79b2011f4e843c6131",
    ),
}

CALIBRATOR_KEYS: Final = frozenset(
    {
        "schema_version",
        "protocol_version",
        "protocol_id",
        "method",
        "input",
        "combiner_protocol_id",
        "combiner_artifact_sha256",
        "combiner_file_sha256",
        "training_run_id",
        "calibration_run_id",
        "eligible_data_digest",
        "slope",
        "intercept",
        "n_fit",
        "n_correct",
        "n_incorrect",
        "n_iter",
        "class_order",
        "positive_class",
        "solver_configuration",
        "package_versions",
        "artifact_sha256",
    }
)
_HEX_DIGITS: Final = frozenset("0123456789abcdef")


class CalibrationError(ValueError):
    """An integrity, protocol or fitting failure. Nothing is written after one."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX_DIGITS


# --- calibration input ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CalibrationExpectation:
    """The calibration partition identity, from the tracked manifest. The run ID is not known
    before the run; the run is found by this identity."""

    record_count: int
    ordered_question_ids_sha256: str
    membership_sha256: str
    jsonl_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "ordered_question_ids_sha256": self.ordered_question_ids_sha256,
            "membership_sha256": self.membership_sha256,
            "jsonl_sha256": self.jsonl_sha256,
        }


# From data/manifests/triviaqa_partitions_v1.json (D36). Aggregate digests only.
CALIBRATION_EXPECTATION: Final = CalibrationExpectation(
    record_count=4000,
    ordered_question_ids_sha256="6c54095b0749e7651296bfb87c2c861770c7f3d25ed86699d8da9c969c75732a",
    membership_sha256="8f28ce5f488e0c9b3dbf34ead01861fbbcc922e939cf87a8cb93423378027abe",
    jsonl_sha256="692f95e808cb784bccb18faccb07a516b8c2e75c41b63aa1111e1232a1561b84",
)


def require_calibration_partition(partition: object) -> str:
    if partition != pt.CALIBRATION:
        raise CalibrationError(f"partition {partition!r} may not be used for calibration")
    return pt.CALIBRATION


def check_calibration_manifest(
    manifest: Mapping[str, Any], expectation: CalibrationExpectation
) -> None:
    """Read only the calibration entry of the tracked partition manifest and check it."""
    if manifest.get("partition_config", {}).get("partition_version") != pt.PARTITION_VERSION:
        raise CalibrationError("the partition manifest is not triviaqa_partitions_v1")
    entry = manifest["partitions"][require_calibration_partition(pt.CALIBRATION)]
    found = (
        entry["count"],
        entry["ordered_question_ids_sha256"],
        entry["membership_sha256"],
        entry["local_output"]["sha256"],
    )
    if found != (
        expectation.record_count,
        expectation.ordered_question_ids_sha256,
        expectation.membership_sha256,
        expectation.jsonl_sha256,
    ):
        raise CalibrationError(
            "the manifest's calibration entry differs from the expected identity"
        )


def check_calibration_run(
    config: Mapping[str, Any] | None,
    status: Mapping[str, Any] | None,
    expectation: CalibrationExpectation,
) -> None:
    """The ledger run must be a completed, full, calibration-partition run."""
    if config is None or status is None:
        raise CalibrationError("the calibration run is not in the ledger")
    partition = config.get("partition", {})
    require_calibration_partition(partition.get("partition"))
    if not status.get("completed") or status.get("expected_count") != expectation.record_count:
        raise CalibrationError("the calibration run is not complete")
    if config.get("record_limit") is not None:
        raise CalibrationError("a limited (smoke) run cannot be used for calibration")
    if config.get("correctness_policy_version") != POLICY_VERSION:
        raise CalibrationError("the calibration run used a different correctness policy")
    found = (
        partition.get("expected_count"),
        partition.get("ordered_question_ids_sha256"),
        partition.get("membership_sha256"),
        partition.get("jsonl_sha256"),
    )
    if found != (
        expectation.record_count,
        expectation.ordered_question_ids_sha256,
        expectation.membership_sha256,
        expectation.jsonl_sha256,
    ):
        raise CalibrationError("the calibration run's partition identity differs")
    if any(key.startswith("pilot") for key in partition):
        raise CalibrationError("a calibration run has no pilot prefix")


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """One calibration ledger record. Holds a question ID: ignored outputs only."""

    ordinal: int
    question_id: str
    analysis_status: str
    failed_stage: str | None
    failure_reason_code: str | None
    label: str | None
    target: int | None
    values: tuple[float, ...] | None  # cs.ALL_INPUTS order; complete records only
    dominant_cluster_share: float | None
    primary_is_truncated: bool | None


@dataclass(frozen=True, eq=False)
class CalibrationData:
    run_id: str
    records: tuple[CalibrationRecord, ...]
    eligible_digest: str
    complete: NDArray[np.intp]  # record positions of complete analyses
    determinate: NDArray[np.intp]  # record positions of correct or incorrect analyses

    @property
    def targets(self) -> NDArray[np.int64]:
        return np.array([self.records[i].target for i in self.determinate], dtype=np.int64)

    @property
    def ordinals(self) -> NDArray[np.int64]:
        return np.array([self.records[i].ordinal for i in self.determinate], dtype=np.int64)

    @property
    def question_ids(self) -> tuple[str, ...]:
        return tuple(self.records[i].question_id for i in self.determinate)

    def label_counts(self) -> dict[str, int]:
        counts = Counter(r.label if r.label is not None else "cant_tell" for r in self.records)
        return {name: counts.get(name, 0) for name in (CORRECT, AMBIGUOUS, INCORRECT, "cant_tell")}

    def matrix(self, positions: NDArray[np.intp], features: Sequence[str]) -> NDArray[np.float64]:
        columns = [cs.ALL_INPUTS.index(name) for name in features]
        rows = []
        for i in positions:
            values = self.records[i].values
            if values is None:
                raise CalibrationError("a record without features was asked for features")
            rows.append([values[c] for c in columns])
        return np.array(rows, dtype=np.float64).reshape(len(rows), len(columns))


def calibration_data(
    evaluations: Sequence[PartitionEvaluation], run_id: str, expectation: CalibrationExpectation
) -> CalibrationData:
    """Check the whole calibration ledger; keep every record, mark the determinate ones."""
    if len(evaluations) != expectation.record_count:
        raise CalibrationError("the ledger does not hold the expected number of records")
    ordered = sorted(evaluations, key=lambda e: e.ordinal)
    if [e.ordinal for e in ordered] != list(range(expectation.record_count)):
        raise CalibrationError("ledger ordinals are not 0..n-1")
    ids = [e.question_id for e in ordered]
    if len(set(ids)) != len(ids):
        raise CalibrationError("the ledger repeats a question ID")
    if (question_ids_sha256(ids), question_ids_sha256(sorted(ids))) != (
        expectation.ordered_question_ids_sha256,
        expectation.membership_sha256,
    ):
        raise CalibrationError("ledger question IDs differ from the calibration partition")
    records = []
    for e in ordered:
        require_calibration_partition(e.partition)
        if e.evaluation_run_id != run_id:
            raise CalibrationError("a ledger record belongs to a different run")
        if e.correctness_policy_version != POLICY_VERSION:
            raise CalibrationError("a ledger record used a different correctness policy")
        fields = e.field_map
        if e.analysis_status != "complete":
            if e.analysis_status != "cant_tell" or e.correctness_label is not None:
                raise CalibrationError("an incomplete record has a label or unknown status")
            records.append(
                CalibrationRecord(
                    e.ordinal,
                    e.question_id,
                    e.analysis_status,
                    e.failed_stage,
                    e.failure_reason_code,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )
            continue
        label = e.correctness_label
        if label not in (CORRECT, INCORRECT, AMBIGUOUS):
            raise CalibrationError("a complete record has no tri-state label")
        expected_target = {CORRECT: 0, INCORRECT: 1}.get(label)
        if e.binary_target != expected_target or type(e.binary_target) is not type(expected_target):
            raise CalibrationError("binary target does not follow the label")
        try:
            values = cs._input_values(fields)
            share = cs._number(fields, "dominant_cluster_share")
        except cs.SelectionError as error:
            raise CalibrationError(f"record {e.ordinal}: {error}") from error
        truncated = fields["primary_is_truncated"]
        if type(truncated) is not bool:
            raise CalibrationError("primary_is_truncated must be a boolean")
        records.append(
            CalibrationRecord(
                e.ordinal,
                e.question_id,
                "complete",
                None,
                None,
                label,
                e.binary_target,
                values,
                share,
                truncated,
            )
        )
    rows = tuple(records)
    complete = np.array(
        [i for i, r in enumerate(rows) if r.analysis_status == "complete"], dtype=np.intp
    )
    determinate = np.array([i for i, r in enumerate(rows) if r.target is not None], dtype=np.intp)
    digest = _sha256_text(
        canonical_json(
            {
                "protocol_version": PROTOCOL_VERSION,
                "run_id": run_id,
                "inputs": [*cs.ALL_INPUTS, "dominant_cluster_share"],
                "records": [
                    [
                        rows[i].ordinal,
                        rows[i].question_id,
                        rows[i].target,
                        list(rows[i].values or ()),
                        rows[i].dominant_cluster_share,
                    ]
                    for i in determinate
                ],
            }
        )
    )
    return CalibrationData(run_id, rows, digest, complete, determinate)


# --- frozen combiners -------------------------------------------------------------------------


def check_combiners(
    files: Mapping[str, bytes],
    expected: Mapping[str, tuple[str, str]] | None = None,
    expected_protocol_id: str = cs.FROZEN_PROTOCOL_ID,
    expected_training_run_id: str = cs.TRAINING_EXPECTATION.run_id,
) -> dict[str, dict[str, Any]]:
    """The four D39 artifacts, byte-exact and hash-matched; anything else is refused.

    ``expected`` defaults to :data:`FROZEN_COMBINERS`; only tests pass synthetic hashes.
    """
    expected = FROZEN_COMBINERS if expected is None else expected
    if set(files) != set(CALIBRATED_METHODS) or set(expected) != set(CALIBRATED_METHODS):
        raise CalibrationError("exactly the four frozen combiners are needed")
    artifacts = {}
    for method in CALIBRATED_METHODS:
        data = files[method]
        content_hash, file_hash = expected[method]
        if hashlib.sha256(data).hexdigest() != file_hash:
            raise CalibrationError(f"the {method} combiner file differs from D39")
        try:
            artifact = cb.load_artifact(data, expected_protocol_id=expected_protocol_id)
        except cb.CombinerError as error:
            raise CalibrationError(f"the {method} combiner is invalid: {error}") from error
        if artifact["artifact_sha256"] != content_hash or artifact["method"] != method:
            raise CalibrationError(f"the {method} combiner content differs from D39")
        if artifact["training_run_id"] != expected_training_run_id:
            raise CalibrationError(f"the {method} combiner is from a different training run")
        artifacts[method] = artifact
    return artifacts


def method_logits(
    data: CalibrationData, artifacts: Mapping[str, Mapping[str, Any]], positions: NDArray[np.intp]
) -> dict[str, NDArray[np.float64]]:
    """Each frozen combiner's raw logit for the given record positions."""
    return {
        method: cb.artifact_logit(
            artifacts[method], data.matrix(positions, artifacts[method]["feature_order"])
        )
        for method in CALIBRATED_METHODS
    }


# --- Platt scaling ----------------------------------------------------------------------------


def estimator_parameters() -> dict[str, Any]:
    return {**PLATT_OPTIONS, "penalty": _PENALTY_SENTINEL}


def solver_configuration() -> dict[str, Any]:
    """JSON-safe: C is recorded as the string "inf"."""
    return {
        "estimator": "sklearn.linear_model.LogisticRegression",
        "estimator_parameters": {**estimator_parameters(), "C": "inf"},
        "objective": "mean_log_loss_unpenalized_maximum_likelihood",
        "input": "z, one column, not standardized",
        "label_smoothing": "none",
        "separation_check": "max z of one class <= min z of the other class fails",
        "min_class_count": MIN_CLASS_COUNT,
        "min_slope": MIN_SLOPE,
        "blas_threads": cb.BLAS_THREADS,
        "warnings": "error",
        "dtype": "float64",
    }


@dataclass(frozen=True, slots=True)
class PlattFit:
    slope: float
    intercept: float
    n_iter: int
    n_correct: int
    n_incorrect: int

    def probability(self, z: Any) -> NDArray[np.float64]:
        return calibrator_probability(self.slope, self.intercept, z)


def calibrator_probability(slope: float, intercept: float, z: Any) -> NDArray[np.float64]:
    """P(incorrect) = sigmoid(slope * z + intercept), float64."""
    scores = np.asarray(z)
    if scores.dtype != np.float64 or not np.all(np.isfinite(scores)):
        raise CalibrationError("scores must be finite float64")
    return np.asarray(expit(slope * scores + intercept), dtype=np.float64)


def fit_platt(z: Any, y: Any) -> PlattFit:
    """Unpenalized logistic regression of y (incorrect = 1) on z. Fails closed."""
    scores = np.asarray(z)
    targets = np.asarray(y)
    if scores.dtype != np.float64 or scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise CalibrationError("Platt input must be a finite float64 vector")
    if targets.dtype != np.int64 or targets.shape != scores.shape:
        raise CalibrationError("targets must be an int64 vector matching the scores")
    if not set(np.unique(targets).tolist()) <= {0, 1}:
        raise CalibrationError("targets must be 0 (correct) or 1 (incorrect)")
    n_incorrect = int(targets.sum())
    n_correct = int(targets.size - n_incorrect)
    if min(n_correct, n_incorrect) < MIN_CLASS_COUNT:
        raise CalibrationError(f"Platt scaling needs at least {MIN_CLASS_COUNT} of each class")
    correct, incorrect = scores[targets == 0], scores[targets == 1]
    if correct.max() <= incorrect.min() or incorrect.max() <= correct.min():
        raise CalibrationError("the classes are (quasi-)separated by z; the MLE does not exist")
    model = LogisticRegression(**PLATT_OPTIONS)
    if model.get_params() != estimator_parameters():
        raise CalibrationError("LogisticRegression parameters differ from the frozen Platt fit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with cb._single_thread():
                model.fit(scores.reshape(-1, 1), targets)
    except Warning as exc:  # promoted above
        raise CalibrationError(f"Platt fitting failed: {type(exc).__name__}: {exc}") from exc
    if [int(v) for v in model.classes_] != [0, 1]:
        raise CalibrationError("unexpected class order")
    n_iter = int(model.n_iter_[0])
    if n_iter >= int(PLATT_OPTIONS["max_iter"]):
        raise CalibrationError("the Platt solver reached max_iter without converging")
    slope, intercept = float(model.coef_[0][0]), float(model.intercept_[0])
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        raise CalibrationError("non-finite Platt parameters")
    if slope < MIN_SLOPE:
        raise CalibrationError(f"Platt slope {slope:.6g} is below {MIN_SLOPE}; refusing")
    return PlattFit(slope, intercept, n_iter, n_correct, n_incorrect)


# --- cross-fitting ----------------------------------------------------------------------------


def _fold_key(run_id: str, question_id: str) -> str:
    return _sha256_text(
        canonical_json(
            {
                "algorithm_version": CROSSFIT_ALGORITHM,
                "seed": CROSSFIT_SEED,
                "run_id": run_id,
                "level": CROSSFIT_LEVEL,
                "outer_fold": None,
                "question_id": question_id,
            }
        )
    )


def crossfit_folds(
    question_ids: Sequence[str], targets: NDArray[np.int64], run_id: str
) -> NDArray[np.int64]:
    """Label-stratified folds: within each class, rank by hashed key; fold = rank mod 5."""
    labels = [int(t) for t in targets]
    if len(labels) != len(question_ids) or len(set(question_ids)) != len(question_ids):
        raise CalibrationError("fold inputs must be unique IDs with one target each")
    if set(labels) != {0, 1}:
        raise CalibrationError("fold assignment needs both classes")
    folds = np.full(len(labels), -1, dtype=np.int64)
    for label in (0, 1):
        members = [i for i, t in enumerate(labels) if t == label]
        if len(members) < CROSSFIT_FOLDS:
            raise CalibrationError(f"class {label} has fewer than {CROSSFIT_FOLDS} records")
        ranked = sorted(
            members, key=lambda i: (_fold_key(run_id, question_ids[i]), question_ids[i])
        )
        for rank, i in enumerate(ranked):
            folds[i] = rank % CROSSFIT_FOLDS
    return folds


@dataclass(frozen=True, eq=False)
class CrossFit:
    probability: NDArray[np.float64]
    folds: tuple[tuple[int, PlattFit, frozenset[int]], ...]  # fold, fit, held-out ordinals


def crossfit(
    z: NDArray[np.float64],
    y: NDArray[np.int64],
    folds: NDArray[np.int64],
    ordinals: NDArray[np.int64],
    fit: Callable[[Any, Any], PlattFit] = fit_platt,
) -> CrossFit:
    """One probability per record from a calibrator fitted without that record's fold."""
    probability = np.full(y.size, np.nan)
    details = []
    for fold in range(CROSSFIT_FOLDS):
        train, test = folds != fold, folds == fold
        held_out = frozenset(int(v) for v in ordinals[test])
        if held_out & {int(v) for v in ordinals[train]} or not np.all(np.isnan(probability[test])):
            raise CalibrationError("a held-out record was used for fitting or predicted twice")
        try:
            model = fit(z[train], y[train])
        except CalibrationError as error:
            raise CalibrationError(f"cross-fit fold {fold}: {error}") from error
        probability[test] = model.probability(z[test])
        details.append((fold, model, held_out))
    if not np.all(np.isfinite(probability)):
        raise CalibrationError("some records received no cross-fitted probability")
    return CrossFit(probability, tuple(details))


# --- metrics ----------------------------------------------------------------------------------


def _checked(y: NDArray[np.int64], p: NDArray[np.float64]) -> None:
    if y.shape != p.shape or y.ndim != 1 or y.size == 0 or not np.all(np.isfinite(p)):
        raise CalibrationError("metric inputs must be matching finite vectors")


def _bins(p: NDArray[np.float64], ordinals: NDArray[np.int64], scheme: str) -> NDArray[np.int64]:
    if scheme == EQUAL_MASS:
        # rank by (p, ordinal); the record at 0-based rank i is in bin floor(i * B / n)
        order = np.lexsort((ordinals, p))
        bins = np.empty(p.size, dtype=np.int64)
        bins[order] = (np.arange(p.size, dtype=np.int64) * ECE_BINS) // p.size
        return bins
    if scheme == EQUAL_WIDTH:
        # floor(B * p) in float64; p = 1 goes to the last bin
        return np.minimum(np.floor(p * ECE_BINS).astype(np.int64), ECE_BINS - 1)
    raise CalibrationError(f"unknown binning scheme {scheme!r}")


def ece(
    y: NDArray[np.int64], p: NDArray[np.float64], ordinals: NDArray[np.int64], scheme: str
) -> float:
    """Sum over bins of (n_b / n) * |mean p_b - error rate_b|; empty bins contribute 0."""
    _checked(y, p)
    bins = _bins(p, ordinals, scheme)
    counts = np.bincount(bins, minlength=ECE_BINS)
    sum_p = np.bincount(bins, weights=p, minlength=ECE_BINS)
    sum_y = np.bincount(bins, weights=y, minlength=ECE_BINS)
    occupied = counts > 0
    gaps = np.abs(sum_p[occupied] - sum_y[occupied])  # n_b * |mean p - mean y|
    return float(math.fsum(gaps) / y.size)


def wilson_interval(errors: int, size: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if size < 1 or not 0 <= errors <= size:
        raise CalibrationError("Wilson interval needs 0 <= errors <= size and size >= 1")
    z = float(norm.ppf(1.0 - (1.0 - level) / 2.0))
    share = errors / size
    denominator = 1.0 + z * z / size
    centre = (share + z * z / (2 * size)) / denominator
    half = z * math.sqrt(share * (1 - share) / size + z * z / (4 * size * size)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def reliability(
    y: NDArray[np.int64], p: NDArray[np.float64], ordinals: NDArray[np.int64], scheme: str
) -> list[dict[str, Any]]:
    """One row per bin, empty bins included with n = 0 and no means."""
    _checked(y, p)
    bins = _bins(p, ordinals, scheme)
    rows: list[dict[str, Any]] = []
    for b in range(ECE_BINS):
        member = bins == b
        n = int(member.sum())
        if n == 0:
            rows.append({"bin": b, "n": 0, "mean_probability": None, "observed_error": None})
            continue
        errors = int(y[member].sum())
        low, high = wilson_interval(errors, n)
        rows.append(
            {
                "bin": b,
                "n": n,
                "min_probability": float(p[member].min()),
                "max_probability": float(p[member].max()),
                "mean_probability": float(np.mean(p[member])),
                "observed_error": errors / n,
                "wilson_95": [low, high],
            }
        )
    return rows


def _kept(coverage: float, n: int) -> int:
    return math.ceil(round(coverage * n, 9))


def selective_table(
    y: NDArray[np.int64], p: NDArray[np.float64], ordinals: NDArray[np.int64]
) -> list[dict[str, Any]]:
    """Accuracy and risk of the lowest-probability records at each coverage (ties by ordinal)."""
    _checked(y, p)
    order = np.lexsort((ordinals, p))
    cumulative = np.cumsum(y[order])
    rows = []
    for coverage in SELECTIVE_COVERAGES:
        kept = _kept(coverage, y.size)
        risk = float(cumulative[kept - 1] / kept)
        rows.append({"coverage": coverage, "kept": kept, "accuracy": 1.0 - risk, "risk": risk})
    return rows


def metric_values(
    y: NDArray[np.int64], p: NDArray[np.float64], ordinals: NDArray[np.int64]
) -> dict[str, float]:
    return {
        "auroc": cs.auroc(y, p),
        "auprc": cs.average_precision(y, p),
        "brier": cs.brier_score(y, p),
        "log_loss": cs.log_loss(y, p),
        "ece_equal_mass": ece(y, p, ordinals, EQUAL_MASS),
        "ece_equal_width": ece(y, p, ordinals, EQUAL_WIDTH),
    }


def bootstrap_seed(name: str = BOOTSTRAP_SEED_NAME) -> int:
    return int(_sha256_text(name)[:16], 16)


def bootstrap(
    y: NDArray[np.int64],
    probabilities: Mapping[str, NDArray[np.float64]],
    ordinals: NDArray[np.int64],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed_name: str = BOOTSTRAP_SEED_NAME,
    pairs: Sequence[tuple[str, str]] = cs.PAIRS,
) -> dict[str, Any]:
    """Paired question-level bootstrap: every method sees the same resample.

    Returns 95% percentile intervals of every metric and selective risk per method, and of
    every metric difference (more complex minus simpler) for each pair.
    """
    names = list(probabilities)
    for name in names:
        _checked(y, probabilities[name])
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed(seed_name)))
    metric = {name: {m: np.empty(resamples) for m in METRIC_NAMES} for name in names}
    selective = {name: np.empty((resamples, len(SELECTIVE_COVERAGES))) for name in names}
    kept = [_kept(c, y.size) for c in SELECTIVE_COVERAGES]
    for b in range(resamples):
        index = rng.integers(0, y.size, size=y.size, dtype=np.int64)
        sample, sample_ordinals = y[index], ordinals[index]
        if sample.min() == sample.max():
            raise CalibrationError("a bootstrap resample has only one class")
        for name in names:
            p = probabilities[name][index]
            for m, value in metric_values(sample, p, sample_ordinals).items():
                metric[name][m][b] = value
            cumulative = np.cumsum(sample[np.lexsort((sample_ordinals, p))])
            selective[name][b] = [cumulative[k - 1] / k for k in kept]
    tail = (1.0 - CI_LEVEL) / 2.0

    def interval(values: NDArray[np.float64]) -> list[float]:
        low, high = np.quantile(values, [tail, 1.0 - tail], method="linear")
        return [float(low), float(high)]

    return {
        "resamples": resamples,
        "seed_name": seed_name,
        "methods": {
            name: {
                "metrics": {m: interval(metric[name][m]) for m in METRIC_NAMES},
                "selective_risk": [interval(selective[name][:, j]) for j in range(len(kept))],
            }
            for name in names
        },
        "pairs": {
            f"{a}-{b}": {m: interval(metric[a][m] - metric[b][m]) for m in METRIC_NAMES}
            for a, b in pairs
        },
    }


# --- calibrator artifact ----------------------------------------------------------------------


def _artifact_hash(body: Mapping[str, Any]) -> str:
    return _sha256_text(canonical_json({k: v for k, v in body.items() if k != "artifact_sha256"}))


def build_calibrator_artifact(
    fit: PlattFit,
    *,
    method: str,
    protocol: str,
    combiner: Mapping[str, Any],
    combiner_file_sha256: str,
    calibration_run_id: str,
    eligible_data_digest: str,
) -> dict[str, Any]:
    """The tracked Platt calibrator for one frozen combiner."""
    body: dict[str, Any] = {
        "schema_version": CALIBRATOR_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_id": protocol,
        "method": method,
        "input": SCORE_INPUT,
        "combiner_protocol_id": combiner["protocol_id"],
        "combiner_artifact_sha256": combiner["artifact_sha256"],
        "combiner_file_sha256": combiner_file_sha256,
        "training_run_id": combiner["training_run_id"],
        "calibration_run_id": calibration_run_id,
        "eligible_data_digest": eligible_data_digest,
        "slope": fit.slope,
        "intercept": fit.intercept,
        "n_fit": fit.n_correct + fit.n_incorrect,
        "n_correct": fit.n_correct,
        "n_incorrect": fit.n_incorrect,
        "n_iter": fit.n_iter,
        "class_order": [dict(entry) for entry in cb.CLASS_ORDER],
        "positive_class": dict(cb.POSITIVE_CLASS),
        "solver_configuration": solver_configuration(),
        "package_versions": cb.installed_package_versions(),
    }
    body["artifact_sha256"] = _artifact_hash(body)
    return validate_calibrator_artifact(body, expected_protocol_id=protocol, combiner=combiner)


def validate_calibrator_artifact(
    data: Mapping[str, Any],
    *,
    expected_protocol_id: str | None = None,
    combiner: Mapping[str, Any] | None = None,
    combiner_file_sha256: str | None = None,
    frozen_combiners: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Refuse anything but an exact, self-consistent calibrator; check its combiner link.

    Without ``combiner`` the link is checked against ``frozen_combiners`` (default: the D39
    hashes in :data:`FROZEN_COMBINERS`; only tests pass synthetic hashes).
    """
    if not isinstance(data, Mapping) or set(data) != CALIBRATOR_KEYS:
        raise CalibrationError("calibrator keys differ from the frozen schema")
    artifact = dict(data)
    if artifact["schema_version"] != CALIBRATOR_SCHEMA_VERSION:
        raise CalibrationError("unsupported calibrator schema version")
    if artifact["protocol_version"] != PROTOCOL_VERSION or artifact["input"] != SCORE_INPUT:
        raise CalibrationError("calibrator is for a different protocol or input")
    for key in (
        "protocol_id",
        "combiner_protocol_id",
        "combiner_artifact_sha256",
        "combiner_file_sha256",
        "training_run_id",
        "calibration_run_id",
        "eligible_data_digest",
        "artifact_sha256",
    ):
        if not _is_hex64(artifact[key]):
            raise CalibrationError(f"{key} must be a lowercase SHA-256 hex digest")
    if expected_protocol_id is not None and artifact["protocol_id"] != expected_protocol_id:
        raise CalibrationError("calibrator protocol ID differs from the frozen protocol")
    method = artifact["method"]
    if method not in CALIBRATED_METHODS:
        raise CalibrationError(f"method {method!r} has no calibrator")
    if artifact["combiner_protocol_id"] != cs.FROZEN_PROTOCOL_ID:
        raise CalibrationError("calibrator is for a combiner from a different protocol")
    frozen = FROZEN_COMBINERS if frozen_combiners is None else frozen_combiners
    content_hash, file_hash = frozen[method]
    if combiner is None and (
        artifact["combiner_artifact_sha256"],
        artifact["combiner_file_sha256"],
    ) != (content_hash, file_hash):
        raise CalibrationError("calibrator is not linked to the D39 combiner")
    if combiner is not None:
        if (
            artifact["combiner_artifact_sha256"] != combiner["artifact_sha256"]
            or artifact["combiner_protocol_id"] != combiner["protocol_id"]
            or artifact["training_run_id"] != combiner["training_run_id"]
            or method != combiner["method"]
        ):
            raise CalibrationError("calibrator does not match its combiner")
        if combiner_file_sha256 is not None and (
            artifact["combiner_file_sha256"] != combiner_file_sha256
        ):
            raise CalibrationError("calibrator combiner_file_sha256 does not match the file")
    slope, intercept = artifact["slope"], artifact["intercept"]
    if type(slope) is not float or type(intercept) is not float:
        raise CalibrationError("slope and intercept must be floats")
    if not (math.isfinite(slope) and math.isfinite(intercept)) or slope < MIN_SLOPE:
        raise CalibrationError("slope must be finite and at least the minimum; intercept finite")
    counts = (artifact["n_fit"], artifact["n_correct"], artifact["n_incorrect"], artifact["n_iter"])
    if not all(type(v) is int and v >= 0 for v in counts):
        raise CalibrationError("counts must be non-negative integers")
    if counts[0] != counts[1] + counts[2] or min(counts[1], counts[2]) < MIN_CLASS_COUNT:
        raise CalibrationError("calibrator counts are inconsistent")
    if artifact["class_order"] != [dict(entry) for entry in cb.CLASS_ORDER]:
        raise CalibrationError("class order differs from correct = 0, incorrect = 1")
    if artifact["positive_class"] != dict(cb.POSITIVE_CLASS):
        raise CalibrationError("the positive class must be incorrect = 1")
    if artifact["solver_configuration"] != solver_configuration():
        raise CalibrationError("solver configuration differs from the frozen Platt fit")
    if artifact["package_versions"] != dict(cb.REQUIRED_PACKAGE_VERSIONS):
        raise CalibrationError("package versions differ from the pinned analysis packages")
    if artifact["artifact_sha256"] != _artifact_hash(artifact):
        raise CalibrationError("calibrator hash does not match its content")
    return artifact


def calibrator_artifact_bytes(
    artifact: Mapping[str, Any], *, frozen_combiners: Mapping[str, tuple[str, str]] | None = None
) -> bytes:
    """Canonical UTF-8 JSON with a trailing newline, after full validation."""
    checked = validate_calibrator_artifact(artifact, frozen_combiners=frozen_combiners)
    return (canonical_json(checked) + "\n").encode("utf-8")


def load_calibrator_artifact(
    data: bytes,
    *,
    expected_protocol_id: str | None = None,
    combiner: Mapping[str, Any] | None = None,
    combiner_file_sha256: str | None = None,
    frozen_combiners: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Exact canonical bytes only: a CRLF checkout or a hand edit is refused."""
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CalibrationError("calibrator is not UTF-8 JSON") from exc
    artifact = validate_calibrator_artifact(
        parsed,
        expected_protocol_id=expected_protocol_id,
        combiner=combiner,
        combiner_file_sha256=combiner_file_sha256,
        frozen_combiners=frozen_combiners,
    )
    if (canonical_json(artifact) + "\n").encode("utf-8") != data:
        raise CalibrationError("calibrator bytes are not canonical")
    return artifact


# --- protocol ---------------------------------------------------------------------------------


def protocol_definition() -> dict[str, Any]:
    """Every frozen choice. Its hash is the protocol ID; changing any value changes it."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "experiment_contract_version": pt.EXPERIMENT_CONTRACT_VERSION,
        "calibration_input": {
            "partition": pt.CALIBRATION,
            "partition_version": pt.PARTITION_VERSION,
            "correctness_policy_version": POLICY_VERSION,
            **CALIBRATION_EXPECTATION.to_dict(),
            "run": "the single completed, unlimited calibration run with this identity",
            "pilot_prefix": "none",
        },
        "combiners": {
            "protocol_id": cs.FROZEN_PROTOCOL_ID,
            "training_run_id": cs.TRAINING_EXPECTATION.run_id,
            "directory": COMBINER_DIRECTORY,
            "artifacts": {m: list(hashes) for m, hashes in FROZEN_COMBINERS.items()},
            "calibrated_methods": list(CALIBRATED_METHODS),
            "deployment_method": DEPLOYMENT_METHOD,
            "deployment_method_source": "D39; calibration results cannot replace it",
            "not_calibrated": cb.DIAGNOSTIC,
        },
        "eligibility": {
            "fit_and_binary_metrics": "complete analyses labelled correct or incorrect",
            "excluded": ["ambiguous", "cant_tell"],
            "counted": ["cant_tell by stage and reason", "ambiguous", "truncated primary"],
        },
        "class_order": [dict(e) for e in cb.CLASS_ORDER],
        "positive_class": dict(cb.POSITIVE_CLASS),
        "platt": {
            "input": SCORE_INPUT,
            "input_definition": "intercept + sum_i coef_i * (x_i - mean_i) / scale_i, float64",
            "model": "P(incorrect) = sigmoid(slope * z + intercept)",
            "solver_configuration": solver_configuration(),
            "monotone": "slope >= min_slope > 0; ranking metrics equal those of z",
        },
        "crossfit": {
            "algorithm": CROSSFIT_ALGORITHM,
            "seed": CROSSFIT_SEED,
            "level": CROSSFIT_LEVEL,
            "folds": CROSSFIT_FOLDS,
            "stratify_by": "binary_target",
            "key": "calibration run ID and question ID",
            "same_folds_for_all_methods": True,
            "use": "every reported calibration-partition metric",
        },
        "final_calibrator": {
            "fit_rows": "all determinate calibration records",
            "in_sample_metrics": "not reported as evidence",
        },
        "metrics": {
            "per_method": list(METRIC_NAMES),
            "auprc": "average precision with incorrect positive, reported with prevalence",
            "log_loss_clip": "float64_eps",
            "ece_bins": ECE_BINS,
            "ece_primary": "equal_mass: rank by (probability, ordinal); rank i in bin "
            "floor(i * bins / n)",
            "ece_secondary": "equal_width: bin floor(bins * p), p = 1 in the last bin",
            "ece_definition": "sum_b (n_b / n) |mean p_b - error rate_b|; empty bins add 0",
            "reliability": "same bins and counts as ECE, Wilson 95% interval per bin",
            "selective_coverages": list(SELECTIVE_COVERAGES),
            "selective_order": "probability ascending, then ordinal; kept = ceil(c * n)",
            "selective_values": ["accuracy", "risk"],
            "diagnostic": "minimum selected-token probability: AUROC and AUPRC of "
            "1 - value only, uncalibrated",
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed_name": BOOTSTRAP_SEED_NAME,
            "generator": "numpy.random.PCG64",
            "seed_rule": "int(first 16 hex digits of SHA-256(seed_name), 16)",
            "draw": "per replicate: integers(0, n, size=n), records in ordinal order",
            "paired": True,
            "interval": "percentile",
            "level": CI_LEVEL,
            "quantile_method": "linear",
            "probabilities": "cross-fitted probabilities held fixed (no refit)",
        },
        "comparisons": {
            "pairs": [list(pair) for pair in cs.PAIRS],
            "delta": "more complex minus simpler",
            "status": "descriptive only; cannot change the deployment method",
        },
        "state_policy": sp.policy_definition(),
        "package_versions": dict(cb.REQUIRED_PACKAGE_VERSIONS),
    }


def protocol_id() -> str:
    return _sha256_text(canonical_json(protocol_definition()))


# Frozen by D40. Any change to the protocol changes this value and fails check_protocol().
FROZEN_PROTOCOL_ID: Final = "88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9"


def check_protocol() -> str:
    current = protocol_id()
    if current != FROZEN_PROTOCOL_ID:
        raise CalibrationError("the protocol differs from the frozen triviaqa_calibration_v1")
    return current


# --- whole protocol ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CalibrationResult:
    protocol_id: str
    data: CalibrationData
    folds: NDArray[np.int64]
    logits: Mapping[str, NDArray[np.float64]]  # complete records, data.complete order
    crossfits: Mapping[str, CrossFit]
    final_fits: Mapping[str, PlattFit]
    metrics: Mapping[str, Mapping[str, Any]]
    diagnostic: Mapping[str, Any]
    intervals: Mapping[str, Any]
    selection: sp.PolicySelection
    calibrators: Mapping[str, Mapping[str, Any]]
    policy: Mapping[str, Any]
    states: tuple[str, ...]  # every record, data.records order

    def _complete_index(self) -> dict[int, int]:
        return {int(position): j for j, position in enumerate(self.data.complete)}

    def state_table(self) -> list[dict[str, Any]]:
        """Per state: counts by label and the error of its determinate records."""
        rows = []
        labels = [r.label or "cant_tell" for r in self.data.records]
        n_determinate = int(self.data.determinate.size)
        for state in sp.STATES:
            members = [i for i, s in enumerate(self.states) if s == state]
            counts = Counter(labels[i] for i in members)
            determinate = counts[CORRECT] + counts[INCORRECT]
            row: dict[str, Any] = {
                "risk_state": state,
                "ui_label": sp.UI_LABELS[state],
                "records": len(members),
                "correct": counts[CORRECT],
                "incorrect": counts[INCORRECT],
                "ambiguous": counts[AMBIGUOUS],
                "cant_tell": counts["cant_tell"],
                "determinate": determinate,
                "share_of_determinate": determinate / n_determinate,
                "truncated_primary": sum(
                    1 for i in members if self.data.records[i].primary_is_truncated
                ),
            }
            if determinate:
                errors = counts[INCORRECT]
                low, high = _clopper_pearson_two_sided(errors, determinate)
                row |= {
                    "observed_error": errors / determinate,
                    "clopper_pearson_95": [low, high],
                    "one_sided_upper_alpha_0_025": sp.clopper_pearson_upper(errors, determinate),
                    "one_sided_lower_alpha_0_025": sp.clopper_pearson_lower(errors, determinate),
                }
            rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
        """Aggregates only: no question IDs, questions, aliases or answers."""
        y = self.data.targets
        records = self.data.records
        cant_tell = [r for r in records if r.analysis_status != "complete"]
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "protocol_id": self.protocol_id,
            "calibration_run_id": self.data.run_id,
            "eligible_data_digest": self.data.eligible_digest,
            "label_counts": self.data.label_counts(),
            "determinate": {
                "n": int(y.size),
                "correct": int((y == 0).sum()),
                "incorrect": int(y.sum()),
                "prevalence_incorrect": float(np.mean(y)),
            },
            "cant_tell_by_stage": dict(
                sorted(Counter(str(r.failed_stage) for r in cant_tell).items())
            ),
            "cant_tell_by_reason": dict(
                sorted(Counter(str(r.failure_reason_code) for r in cant_tell).items())
            ),
            "truncated_primary_by_label": dict(
                sorted(Counter(str(r.label) for r in records if r.primary_is_truncated).items())
            ),
            "crossfit_fold_sizes": [
                {
                    "fold": f,
                    "correct": int(((self.folds == f) & (y == 0)).sum()),
                    "incorrect": int(((self.folds == f) & (y == 1)).sum()),
                }
                for f in range(CROSSFIT_FOLDS)
            ],
            "methods": {
                method: {
                    "calibrator": {
                        "slope": self.final_fits[method].slope,
                        "intercept": self.final_fits[method].intercept,
                        "n_iter": self.final_fits[method].n_iter,
                        "artifact_sha256": self.calibrators[method]["artifact_sha256"],
                    },
                    "crossfit_calibrators": [
                        {"fold": f, "slope": fit.slope, "intercept": fit.intercept}
                        for f, fit, _ in self.crossfits[method].folds
                    ],
                    "crossfit": dict(self.metrics[method]),
                    "intervals": self.intervals["methods"][method],
                }
                for method in CALIBRATED_METHODS
            },
            "comparisons": self.intervals["pairs"],
            "point_differences": {
                f"{a}-{b}": {
                    m: self.metrics[a]["values"][m] - self.metrics[b]["values"][m]
                    for m in METRIC_NAMES
                }
                for a, b in cs.PAIRS
            },
            "diagnostic_uncalibrated": dict(self.diagnostic),
            "state_policy": {
                "method": DEPLOYMENT_METHOD,
                "artifact_sha256": self.policy["artifact_sha256"],
                "consistent_trace": self.selection.consistent.trace(),
                "high_risk_trace": self.selection.high_risk.trace(),
                "consistent": dict(self.policy["consistent"]),
                "high_risk": dict(self.policy["high_risk"]),
                "states": self.state_table(),
            },
            "bootstrap": {
                "resamples": self.intervals["resamples"],
                "seed_name": self.intervals["seed_name"],
            },
        }

    def score_rows(self) -> list[dict[str, Any]]:
        """Per-record rows with question IDs. Ignored outputs only."""
        complete = self._complete_index()
        determinate = {int(position): j for j, position in enumerate(self.data.determinate)}
        rows = []
        for i, record in enumerate(self.data.records):
            j, d = complete.get(i), determinate.get(i)
            rows.append(
                {
                    "ordinal": record.ordinal,
                    "question_id": record.question_id,
                    "analysis_status": record.analysis_status,
                    "correctness_label": record.label,
                    "binary_target": record.target,
                    "crossfit_fold": None if d is None else int(self.folds[d]),
                    "dominant_cluster_share": record.dominant_cluster_share,
                    "primary_is_truncated": record.primary_is_truncated,
                    "z": {
                        m: None if j is None else float(self.logits[m][j])
                        for m in CALIBRATED_METHODS
                    },
                    "crossfit_probability": {
                        m: None if d is None else float(self.crossfits[m].probability[d])
                        for m in CALIBRATED_METHODS
                    },
                    "final_probability": {
                        m: (
                            None
                            if j is None
                            else float(self.final_fits[m].probability(self.logits[m][j : j + 1])[0])
                        )
                        for m in CALIBRATED_METHODS
                    },
                    "risk_state": self.states[i],
                }
            )
        return rows


def _clopper_pearson_two_sided(errors: int, size: int) -> tuple[float, float]:
    tail = (1.0 - CI_LEVEL) / 2.0
    return sp.clopper_pearson_lower(errors, size, tail), sp.clopper_pearson_upper(
        errors, size, tail
    )


def run_calibration(
    data: CalibrationData,
    combiners: Mapping[str, Mapping[str, Any]],
    combiner_file_sha256: Mapping[str, str],
    *,
    protocol: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
    progress: Callable[[str], None] | None = None,
) -> CalibrationResult:
    """The whole protocol on already-checked calibration data and combiners."""

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    y, ordinals = data.targets, data.ordinals
    complete_logits = method_logits(data, combiners, data.complete)
    position = {int(p): j for j, p in enumerate(data.complete)}
    rows = np.array([position[int(p)] for p in data.determinate], dtype=np.intp)
    determinate_logits = {m: complete_logits[m][rows] for m in CALIBRATED_METHODS}
    folds = crossfit_folds(data.question_ids, y, data.run_id)
    crossfits, final_fits, metrics, calibrators = {}, {}, {}, {}
    for method in CALIBRATED_METHODS:
        say(f"cross-fitting and final Platt fit: {method}")
        z = determinate_logits[method]
        try:
            crossfits[method] = crossfit(z, y, folds, ordinals)
            final = fit_platt(z, y)
        except CalibrationError as error:
            raise CalibrationError(f"{method}: {error}") from error
        p = crossfits[method].probability
        metrics[method] = {
            "values": metric_values(y, p, ordinals),
            "prevalence_incorrect": float(np.mean(y)),
            "raw_score_auroc": cs.auroc(y, z),
            "reliability_equal_mass": reliability(y, p, ordinals, EQUAL_MASS),
            "reliability_equal_width": reliability(y, p, ordinals, EQUAL_WIDTH),
            "selective": selective_table(y, p, ordinals),
        }
        final_fits[method] = final
        calibrators[method] = build_calibrator_artifact(
            final_fits[method],
            method=method,
            protocol=protocol,
            combiner=combiners[method],
            combiner_file_sha256=combiner_file_sha256[method],
            calibration_run_id=data.run_id,
            eligible_data_digest=data.eligible_digest,
        )
    diagnostic_score = 1.0 - data.matrix(data.determinate, (cb.DIAGNOSTIC_INPUT,))[:, 0]
    diagnostic = {
        "score": "1 - minimum_selected_probability_diagnostic (uncalibrated)",
        "auroc": cs.auroc(y, diagnostic_score),
        "auprc": cs.average_precision(y, diagnostic_score),
    }
    say(f"paired bootstrap: {resamples} resamples")
    intervals = bootstrap(
        y, {m: crossfits[m].probability for m in CALIBRATED_METHODS}, ordinals, resamples=resamples
    )
    say("state thresholds (token-only)")
    shares = np.array([data.records[i].dominant_cluster_share for i in data.determinate])
    selection = sp.select_thresholds(
        determinate_logits[DEPLOYMENT_METHOD], y, shares == sp.AGREEMENT_SHARE
    )
    token_calibrator = calibrators[DEPLOYMENT_METHOD]
    policy = sp.build_policy_artifact(
        selection,
        calibrator=token_calibrator,
        # validated against its combiner when it was built just above
        calibrator_file_sha256=hashlib.sha256(
            (canonical_json(token_calibrator) + "\n").encode("utf-8")
        ).hexdigest(),
    )
    token = complete_logits[DEPLOYMENT_METHOD]
    states = tuple(
        sp.assign_state(
            record.analysis_status,
            None if i not in position else float(token[position[i]]),
            record.dominant_cluster_share,
            consistent_threshold=selection.consistent.threshold,
            high_risk_threshold=selection.high_risk.threshold,
        )
        for i, record in enumerate(data.records)
    )
    return CalibrationResult(
        protocol_id=protocol,
        data=data,
        folds=folds,
        logits=complete_logits,
        crossfits=crossfits,
        final_fits=final_fits,
        metrics=metrics,
        diagnostic=diagnostic,
        intervals=intervals,
        selection=selection,
        calibrators=calibrators,
        policy=policy,
        states=states,
    )
