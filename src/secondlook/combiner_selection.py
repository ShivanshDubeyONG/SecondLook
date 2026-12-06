"""Training-only nested cross-validated selection among four frozen combiners (D38).

Protocol ``triviaqa_combiner_selection_v1`` (``docs/COMBINER_PROTOCOL.md``). The only input
is the completed TriviaQA **training** partition's evaluation records. Calibration, final
test, reserve and source test are refused; Platt scaling and state thresholds are not part
of this module.

Ambiguous and can't-tell records are excluded from folds, scaling, fitting and metrics.
Incorrect is the positive class. Every out-of-fold prediction comes from a model whose
scaler, ``C`` and (for S1) feature were chosen and fitted without that record. The selected
method is decided only by :func:`select_method`; no report wording or iteration order can
choose it.

Out-of-fold probabilities are uncalibrated development values, not calibrated correctness
probabilities, and nothing here measures truth.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from secondlook import combiner as cb
from secondlook.correctness import AMBIGUOUS, CORRECT, INCORRECT, POLICY_VERSION
from secondlook.datasets import partitions as pt
from secondlook.datasets.triviaqa import canonical_json, question_ids_sha256

if TYPE_CHECKING:
    from secondlook.partition_evaluation import PartitionEvaluation

__all__ = [
    "ALL_INPUTS",
    "BOOTSTRAP_RESAMPLES",
    "FROZEN_PROTOCOL_ID",
    "PAIRS",
    "TRAINING_EXPECTATION",
    "CandidateScore",
    "Comparison",
    "EligibleRecord",
    "InnerSelection",
    "MethodOOF",
    "OuterFold",
    "SelectionError",
    "SelectionResult",
    "TrainingData",
    "TrainingExpectation",
    "assign_folds",
    "auroc",
    "average_precision",
    "bootstrap_seed",
    "brier_score",
    "check_protocol",
    "check_training_run",
    "choose_candidate",
    "eligible_training_data",
    "inner_select",
    "log_loss",
    "nested_oof",
    "paired_bootstrap",
    "protocol_definition",
    "protocol_id",
    "require_training_partition",
    "run_selection",
    "select_method",
    "selective_accuracy",
    "training_manifest_entry",
    "useful_improvement",
]

RESULT_SCHEMA_VERSION: Final = "secondlook.combiner_selection_result.v1"
FOLD_ALGORITHM: Final = "sha256_label_stratified_folds_v1"
FOLD_SEED: Final = "secondlook-combiner-selection-v1"
OUTER_FOLDS: Final = 5
INNER_FOLDS: Final = 5
INNER_CRITERION: Final = "mean_inner_fold_log_loss"
TIE_TOLERANCE: Final = 1e-12
BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED_NAME: Final = "secondlook-combiner-bootstrap-v1"
CI_LEVEL: Final = 0.95
MIN_AUROC_GAIN: Final = 0.005
SELECTIVE_COVERAGES: Final = (0.2, 0.4, 0.6, 0.8, 1.0)
SELECTION_RULE_VERSION: Final = "most_complex_method_improving_on_every_simpler_method_v1"
SAMPLE_COUNT: Final = 5

ALL_INPUTS: Final = (*cb.CANDIDATE_INPUTS, cb.DIAGNOSTIC_INPUT)
_INTEGER_INPUTS: Final = frozenset({"answer_token_count", "cluster_count"})
# (more complex, simpler) for every pair of the four methods.
PAIRS: Final = tuple(
    (cb.METHODS[j], cb.METHODS[i]) for j in range(len(cb.METHODS) - 1, 0, -1) for i in range(j)
)
_LOG_LOSS_EPS: Final = float(np.finfo(np.float64).eps)


class SelectionError(ValueError):
    """An integrity, protocol or selection failure. Nothing is fitted or written after one."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- training input ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrainingExpectation:
    """What the training ledger must hold. Values come from tracked files, not the data."""

    run_id: str
    record_count: int
    ordered_question_ids_sha256: str
    membership_sha256: str
    label_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "record_count": self.record_count,
            "ordered_question_ids_sha256": self.ordered_question_ids_sha256,
            "membership_sha256": self.membership_sha256,
            "label_counts": dict(self.label_counts),
        }


# From docs/TRAINING_RUN_RESULTS.md and data/manifests/triviaqa_partitions_v1.json (D37).
TRAINING_EXPECTATION: Final = TrainingExpectation(
    run_id="e0f05a53a636f0d4901189cbfa3aae746975b68d662e494768c459513e4be195",
    record_count=8000,
    ordered_question_ids_sha256="8134914ab126e3a2148c4b7d5018f7e1add00892732201e598c386e9dd44460d",
    membership_sha256="63efd3e08bcd3df3e9815d4a18b9d16fd2e937f4b9cee1201212b23d55aafdef",
    label_counts={CORRECT: 2193, AMBIGUOUS: 229, INCORRECT: 5578, "cant_tell": 0},
)


def require_training_partition(partition: object) -> str:
    """Only the training partition may be used for selection; refused before any IO."""
    if partition != pt.TRAINING:
        raise SelectionError(f"partition {partition!r} may not be used for combiner selection")
    return pt.TRAINING


def training_manifest_entry(
    manifest: Mapping[str, Any], expectation: TrainingExpectation
) -> dict[str, Any]:
    """Read only the training entry of the tracked partition manifest and check it."""
    if manifest.get("partition_config", {}).get("partition_version") != pt.PARTITION_VERSION:
        raise SelectionError("the partition manifest is not triviaqa_partitions_v1")
    entry = manifest["partitions"][require_training_partition(pt.TRAINING)]
    found = (entry["count"], entry["ordered_question_ids_sha256"], entry["membership_sha256"])
    wanted = (
        expectation.record_count,
        expectation.ordered_question_ids_sha256,
        expectation.membership_sha256,
    )
    if found != wanted:
        raise SelectionError("the manifest's training entry differs from the expected identity")
    return dict(entry)


def check_training_run(
    config: Mapping[str, Any] | None,
    status: Mapping[str, Any] | None,
    expectation: TrainingExpectation,
) -> None:
    """The ledger run must be the completed, full, training-partition run."""
    if config is None or status is None:
        raise SelectionError("the expected training run is not in the ledger")
    partition = config.get("partition", {})
    require_training_partition(partition.get("partition"))
    if not status.get("completed") or status.get("expected_count") != expectation.record_count:
        raise SelectionError("the training run is not complete")
    if config.get("record_limit") is not None:
        raise SelectionError("a limited (smoke) run cannot be used for selection")
    if config.get("correctness_policy_version") != POLICY_VERSION:
        raise SelectionError("the training run used a different correctness policy")
    if (
        partition.get("ordered_question_ids_sha256"),
        partition.get("membership_sha256"),
    ) != (expectation.ordered_question_ids_sha256, expectation.membership_sha256):
        raise SelectionError("the training run's partition identity differs")


@dataclass(frozen=True, slots=True)
class EligibleRecord:
    """One determinate training record. Holds a question ID: ignored outputs only."""

    ordinal: int
    question_id: str
    target: int
    values: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class TrainingData:
    run_id: str
    records: tuple[EligibleRecord, ...]
    label_counts: Mapping[str, int]
    eligible_digest: str
    matrix: NDArray[np.float64]
    targets: NDArray[np.int64]
    ordinals: NDArray[np.int64]

    @classmethod
    def from_records(
        cls, run_id: str, records: Sequence[EligibleRecord], label_counts: Mapping[str, int]
    ) -> TrainingData:
        rows = tuple(sorted(records, key=lambda r: r.ordinal))
        if len({r.ordinal for r in rows}) != len(rows) or len({r.question_id for r in rows}) != len(
            rows
        ):
            raise SelectionError("eligible records repeat an ordinal or question ID")
        for record in rows:
            if record.target not in (0, 1) or type(record.target) is not int:
                raise SelectionError("eligible targets must be 0 or 1")
            if len(record.values) != len(ALL_INPUTS) or not all(
                type(v) is float and math.isfinite(v) for v in record.values
            ):
                raise SelectionError("eligible values must be finite floats for every input")
        digest = _sha256_text(
            canonical_json(
                {
                    "protocol_version": cb.PROTOCOL_VERSION,
                    "run_id": run_id,
                    "inputs": list(ALL_INPUTS),
                    "records": [[r.ordinal, r.question_id, r.target, list(r.values)] for r in rows],
                }
            )
        )
        return cls(
            run_id=run_id,
            records=rows,
            label_counts=dict(label_counts),
            eligible_digest=digest,
            matrix=np.array([r.values for r in rows], dtype=np.float64).reshape(
                len(rows), len(ALL_INPUTS)
            ),
            targets=np.array([r.target for r in rows], dtype=np.int64),
            ordinals=np.array([r.ordinal for r in rows], dtype=np.int64),
        )

    @property
    def question_ids(self) -> tuple[str, ...]:
        return tuple(r.question_id for r in self.records)

    def columns(self, features: Sequence[str]) -> NDArray[np.intp]:
        return np.array([ALL_INPUTS.index(name) for name in features], dtype=np.intp)


def _number(fields: Mapping[str, Any], name: str) -> float:
    value = fields.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SelectionError(f"{name} is missing or not a number")
    number = float(value)
    if not math.isfinite(number):
        raise SelectionError(f"{name} is not finite")
    if name in _INTEGER_INPUTS and not number.is_integer():
        raise SelectionError(f"{name} must be an integer")
    return number


def _input_values(fields: Mapping[str, Any]) -> tuple[float, ...]:
    values = {name: _number(fields, name) for name in ALL_INPUTS}
    share = _number(fields, "dominant_cluster_share")
    if values["semantic_disagreement"] != 1.0 - share:
        raise SelectionError("semantic_disagreement is not 1 - dominant_cluster_share")
    if values["negative_logprob_p10"] != -_number(fields, "logprob_p10"):
        raise SelectionError("negative_logprob_p10 is not -logprob_p10")
    if values["answer_token_count"] < 1:
        raise SelectionError("answer_token_count must be at least 1")
    if not 1 <= values["cluster_count"] <= SAMPLE_COUNT or not 0.0 < share <= 1.0:
        raise SelectionError("cluster values are outside the five-sample range")
    return tuple(values[name] for name in ALL_INPUTS)


def eligible_training_data(
    evaluations: Sequence[PartitionEvaluation], expectation: TrainingExpectation
) -> TrainingData:
    """Check the whole training ledger and keep only determinate records."""
    if len(evaluations) != expectation.record_count:
        raise SelectionError("the ledger does not hold the expected number of records")
    ordered = sorted(evaluations, key=lambda e: e.ordinal)
    if [e.ordinal for e in ordered] != list(range(expectation.record_count)):
        raise SelectionError("ledger ordinals are not 0..n-1")
    ids = [e.question_id for e in ordered]
    if len(set(ids)) != len(ids):
        raise SelectionError("the ledger repeats a question ID")
    if (question_ids_sha256(ids), question_ids_sha256(sorted(ids))) != (
        expectation.ordered_question_ids_sha256,
        expectation.membership_sha256,
    ):
        raise SelectionError("ledger question IDs differ from the training partition")
    counts: Counter[str] = Counter()
    records = []
    for e in ordered:
        require_training_partition(e.partition)
        if e.evaluation_run_id != expectation.run_id:
            raise SelectionError("a ledger record belongs to a different run")
        if e.correctness_policy_version != POLICY_VERSION:
            raise SelectionError("a ledger record used a different correctness policy")
        if e.analysis_status != "complete":
            counts["cant_tell"] += 1
            continue
        label = e.correctness_label
        if label not in (CORRECT, INCORRECT, AMBIGUOUS):
            raise SelectionError("a complete record has no tri-state label")
        counts[label] += 1
        expected_target = {CORRECT: 0, INCORRECT: 1}.get(label)
        if e.binary_target != expected_target or type(e.binary_target) is not type(expected_target):
            raise SelectionError("binary target does not follow the label")
        if e.binary_target is None:
            continue  # ambiguous: no binary target, excluded from everything below
        records.append(
            EligibleRecord(e.ordinal, e.question_id, e.binary_target, _input_values(e.field_map))
        )
    found = {name: counts.get(name, 0) for name in expectation.label_counts}
    if found != dict(expectation.label_counts) or set(counts) - set(found):
        raise SelectionError(f"label counts {dict(counts)} differ from the expected counts")
    return TrainingData.from_records(expectation.run_id, records, found)


# --- folds ------------------------------------------------------------------------------------


def _fold_key(run_id: str, question_id: str, level: str, outer_fold: int | None) -> str:
    return _sha256_text(
        canonical_json(
            {
                "algorithm_version": FOLD_ALGORITHM,
                "seed": FOLD_SEED,
                "run_id": run_id,
                "level": level,
                "outer_fold": outer_fold,
                "question_id": question_id,
            }
        )
    )


def assign_folds(
    question_ids: Sequence[str],
    targets: Sequence[int] | NDArray[np.int64],
    *,
    run_id: str,
    k: int,
    level: str,
    outer_fold: int | None = None,
) -> NDArray[np.int64]:
    """Label-stratified folds: within each class, rank by hashed key; fold = rank mod k."""
    if (level == "outer") != (outer_fold is None) or level not in ("outer", "inner"):
        raise SelectionError("outer folds take no outer index; inner folds need one")
    labels = [int(t) for t in targets]
    if len(labels) != len(question_ids) or len(set(question_ids)) != len(question_ids):
        raise SelectionError("fold inputs must be unique IDs with one target each")
    folds = np.full(len(labels), -1, dtype=np.int64)
    for label in (0, 1):
        members = [i for i, t in enumerate(labels) if t == label]
        if len(members) < k:
            raise SelectionError(f"class {label} has fewer than {k} records")
        ranked = sorted(
            members,
            key=lambda i: (_fold_key(run_id, question_ids[i], level, outer_fold), question_ids[i]),
        )
        for rank, i in enumerate(ranked):
            folds[i] = rank % k
    if set(labels) != {0, 1}:
        raise SelectionError("fold assignment needs both classes")
    return folds


# --- metrics ----------------------------------------------------------------------------------


def _checked(y: NDArray[np.int64], risk: NDArray[np.float64]) -> None:
    if y.shape != risk.shape or y.ndim != 1 or not np.all(np.isfinite(risk)):
        raise SelectionError("metric inputs must be matching finite vectors")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise SelectionError("metrics need both classes")


def auroc(y: NDArray[np.int64], risk: NDArray[np.float64]) -> float:
    """P(risk_incorrect > risk_correct) + 0.5 P(tie), from average ranks."""
    _checked(y, risk)
    ranks = rankdata(risk, method="average")
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int(y.size - n_pos)
    return float((math.fsum(ranks[positive]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: NDArray[np.int64], risk: NDArray[np.float64]) -> float:
    """Step-wise average precision with incorrect as positive (scikit-learn's definition)."""
    _checked(y, risk)
    return float(average_precision_score(y, risk, pos_label=1))


def log_loss(y: NDArray[np.int64], risk: NDArray[np.float64]) -> float:
    """Mean binary log loss (nats), probabilities clipped to [eps, 1 - eps] as scikit-learn."""
    _checked(y, risk)
    p = np.clip(risk, _LOG_LOSS_EPS, 1.0 - _LOG_LOSS_EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))


def brier_score(y: NDArray[np.int64], risk: NDArray[np.float64]) -> float:
    _checked(y, risk)
    return float(np.mean((risk - y) ** 2))


def selective_accuracy(
    y: NDArray[np.int64],
    risk: NDArray[np.float64],
    ordinals: NDArray[np.int64],
    coverages: Sequence[float] = SELECTIVE_COVERAGES,
) -> list[dict[str, float | int]]:
    """Accuracy of the lowest-risk records at each coverage. Descriptive; no threshold."""
    _checked(y, risk)
    order = np.lexsort((ordinals, risk))
    rows: list[dict[str, float | int]] = []
    for coverage in coverages:
        kept = math.ceil(round(coverage * y.size, 9))
        rows.append(
            {
                "coverage": coverage,
                "kept": kept,
                "accuracy": float(1.0 - np.mean(y[order[:kept]])),
            }
        )
    return rows


def method_metrics(
    y: NDArray[np.int64], risk: NDArray[np.float64], ordinals: NDArray[np.int64]
) -> dict[str, Any]:
    return {
        "n": int(y.size),
        "n_incorrect": int(y.sum()),
        "prevalence_incorrect": float(np.mean(y)),
        "auroc": auroc(y, risk),
        "auprc": average_precision(y, risk),
        "log_loss": log_loss(y, risk),
        "brier": brier_score(y, risk),
        "selective_accuracy": selective_accuracy(y, risk, ordinals),
    }


# --- inner selection --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateScore:
    features: tuple[str, ...]
    c: float
    fold_log_losses: tuple[float, ...]
    mean_log_loss: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "c": self.c,
            "fold_log_losses": list(self.fold_log_losses),
            "mean_log_loss": self.mean_log_loss,
        }


@dataclass(frozen=True, slots=True)
class InnerSelection:
    chosen: CandidateScore
    scores: tuple[CandidateScore, ...]


def _candidate_rank(features: tuple[str, ...]) -> int:
    for allowed in cb.METHOD_INPUTS.values():
        if features in allowed:
            return allowed.index(features)
    raise SelectionError(f"{features} is not a candidate feature set")


def choose_candidate(scores: Sequence[CandidateScore]) -> CandidateScore:
    """Lowest mean log loss; within TIE_TOLERANCE, the smaller C, then the earlier input."""
    if not scores:
        raise SelectionError("no candidates were scored")
    best = min(s.mean_log_loss for s in scores)
    tied = [s for s in scores if s.mean_log_loss <= best + TIE_TOLERANCE]
    return min(tied, key=lambda s: (s.c, _candidate_rank(s.features)))


FitFunction = Callable[[Any, Any, Sequence[str], float], cb.FittedCombiner]


def inner_select(
    data: TrainingData,
    rows: NDArray[np.int64],
    candidates: Sequence[tuple[str, ...]],
    folds: NDArray[np.int64],
    k: int,
    fit: FitFunction = cb.fit_combiner,
) -> InnerSelection:
    """Score every (candidate, C) by mean fold log loss using only ``rows``."""
    if folds.shape != rows.shape:
        raise SelectionError("inner folds must cover exactly the given rows")
    y = data.targets[rows]
    scores = []
    for features in candidates:
        values = data.matrix[np.ix_(rows, data.columns(features))]
        for c in cb.C_GRID:
            losses = []
            for fold in range(k):
                train, test = folds != fold, folds == fold
                model = fit(values[train], y[train], features, c)
                losses.append(log_loss(y[test], model.predict_risk(values[test])))
            scores.append(CandidateScore(features, c, tuple(losses), math.fsum(losses) / k))
    return InnerSelection(choose_candidate(scores), tuple(scores))


# --- nested out-of-fold predictions -----------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OuterFold:
    outer_fold: int
    train_ordinals: frozenset[int]
    test_ordinals: tuple[int, ...]
    selection: InnerSelection
    parameters: Mapping[str, Any]
    n_iter: int
    auroc: float


@dataclass(frozen=True, eq=False)
class MethodOOF:
    method: str
    risk: NDArray[np.float64]
    folds: tuple[OuterFold, ...]


def outer_folds(data: TrainingData) -> NDArray[np.int64]:
    return assign_folds(
        data.question_ids, data.targets, run_id=data.run_id, k=OUTER_FOLDS, level="outer"
    )


def nested_oof(
    data: TrainingData,
    method: str,
    outer: NDArray[np.int64],
    fit: FitFunction = cb.fit_combiner,
) -> MethodOOF:
    """One prediction per record from a model that never saw it (scaling and C included)."""
    candidates = cb.METHOD_INPUTS[method]
    risk = np.full(data.targets.size, np.nan)
    details = []
    ids = np.asarray(data.question_ids, dtype=object)
    for fold in range(OUTER_FOLDS):
        train = np.flatnonzero(outer != fold)
        test = np.flatnonzero(outer == fold)
        inner = assign_folds(
            list(ids[train]),
            data.targets[train],
            run_id=data.run_id,
            k=INNER_FOLDS,
            level="inner",
            outer_fold=fold,
        )
        selection = inner_select(data, train, candidates, inner, INNER_FOLDS, fit)
        features, c = selection.chosen.features, selection.chosen.c
        columns = data.columns(features)
        model = fit(data.matrix[np.ix_(train, columns)], data.targets[train], features, c)
        train_ordinals = frozenset(int(v) for v in data.ordinals[train])
        test_ordinals = tuple(int(v) for v in data.ordinals[test])
        if train_ordinals & set(test_ordinals) or not np.all(np.isnan(risk[test])):
            raise SelectionError("an out-of-fold record was used for fitting or predicted twice")
        risk[test] = model.predict_risk(data.matrix[np.ix_(test, columns)])
        details.append(
            OuterFold(
                outer_fold=fold,
                train_ordinals=train_ordinals,
                test_ordinals=test_ordinals,
                selection=selection,
                parameters=model.parameters(),
                n_iter=model.n_iter,
                auroc=auroc(data.targets[test], risk[test]),
            )
        )
    if not np.all(np.isfinite(risk)):
        raise SelectionError("some records received no out-of-fold prediction")
    return MethodOOF(method, risk, tuple(details))


# --- paired bootstrap, improvement rule and selection ------------------------------------------


@dataclass(frozen=True, slots=True)
class Comparison:
    """``complex`` minus ``simple``; positive delta AUROC and negative delta log loss favour it."""

    complex: str
    simple: str
    delta_auroc: float
    delta_auroc_ci: tuple[float, float]
    delta_log_loss: float
    delta_log_loss_ci: tuple[float, float]
    improves: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "complex": self.complex,
            "simple": self.simple,
            "delta_auroc": self.delta_auroc,
            "delta_auroc_ci": list(self.delta_auroc_ci),
            "delta_log_loss": self.delta_log_loss,
            "delta_log_loss_ci": list(self.delta_log_loss_ci),
            "useful_improvement": self.improves,
        }


def bootstrap_seed() -> int:
    return int(_sha256_text(BOOTSTRAP_SEED_NAME)[:16], 16)


def useful_improvement(delta_auroc: float, auroc_ci_lower: float, delta_log_loss: float) -> bool:
    """D38: delta AUROC >= 0.005, its 95% CI lower bound > 0, and log loss not worse."""
    values = (delta_auroc, auroc_ci_lower, delta_log_loss)
    if not all(isinstance(v, float) and math.isfinite(v) for v in values):
        raise SelectionError("improvement inputs must be finite floats")
    return delta_auroc >= MIN_AUROC_GAIN and auroc_ci_lower > 0.0 and delta_log_loss <= 0.0


def paired_bootstrap(
    y: NDArray[np.int64],
    risks: Mapping[str, NDArray[np.float64]],
    pairs: Sequence[tuple[str, str]] = PAIRS,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[tuple[str, str], Comparison]:
    """Resample questions with replacement; every method sees the same resample."""
    names = sorted({name for pair in pairs for name in pair})
    for name in names:
        _checked(y, risks[name])
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed()))
    replicate_auroc = {name: np.empty(resamples) for name in names}
    replicate_loss = {name: np.empty(resamples) for name in names}
    for b in range(resamples):
        index = rng.integers(0, y.size, size=y.size, dtype=np.int64)
        sample = y[index]
        if sample.min() == sample.max():
            raise SelectionError("a bootstrap resample has only one class")
        for name in names:
            replicate_auroc[name][b] = auroc(sample, risks[name][index])
            replicate_loss[name][b] = log_loss(sample, risks[name][index])
    tail = (1.0 - CI_LEVEL) / 2.0

    def interval(values: NDArray[np.float64]) -> tuple[float, float]:
        low, high = np.quantile(values, [tail, 1.0 - tail], method="linear")
        return float(low), float(high)

    result = {}
    for complex_, simple in pairs:
        delta_auroc = auroc(y, risks[complex_]) - auroc(y, risks[simple])
        delta_loss = log_loss(y, risks[complex_]) - log_loss(y, risks[simple])
        auroc_ci = interval(replicate_auroc[complex_] - replicate_auroc[simple])
        result[(complex_, simple)] = Comparison(
            complex=complex_,
            simple=simple,
            delta_auroc=delta_auroc,
            delta_auroc_ci=auroc_ci,
            delta_log_loss=delta_loss,
            delta_log_loss_ci=interval(replicate_loss[complex_] - replicate_loss[simple]),
            improves=useful_improvement(delta_auroc, auroc_ci[0], delta_loss),
        )
    return result


def select_method(improves: Mapping[tuple[str, str], bool]) -> str:
    """Rule ``most_complex_method_improving_on_every_simpler_method_v1``.

    A method is *justified* when it meets the useful-improvement rule against every method
    simpler than itself in the order S1 < semantic-only < token-only < combined; S1 is
    justified by definition. The selection is the most complex justified method. A more
    complex method therefore never replaces a simpler one it has not usefully improved on,
    and combined is selected only if it improves on S1, semantic-only and token-only.
    """
    if set(improves) != set(PAIRS) or not all(type(v) is bool for v in improves.values()):
        raise SelectionError("an improvement decision is needed for every method pair")
    justified = [
        method
        for position, method in enumerate(cb.METHODS)
        if all(improves[(method, simpler)] for simpler in cb.METHODS[:position])
    ]
    return justified[-1]


# --- whole protocol ---------------------------------------------------------------------------


def protocol_definition() -> dict[str, Any]:
    """Every frozen choice. Its hash is the protocol ID; changing any value changes it."""
    return {
        "protocol_version": cb.PROTOCOL_VERSION,
        "experiment_contract_version": pt.EXPERIMENT_CONTRACT_VERSION,
        "training_input": {
            "partition": pt.TRAINING,
            "partition_version": pt.PARTITION_VERSION,
            "correctness_policy_version": POLICY_VERSION,
            **TRAINING_EXPECTATION.to_dict(),
        },
        "eligibility": {
            "analysis_status": "complete",
            "binary_targets": [0, 1],
            "excluded_from_folds_scaling_fitting_and_metrics": ["ambiguous", "cant_tell"],
            "sample_count": SAMPLE_COUNT,
        },
        "class_order": [dict(e) for e in cb.CLASS_ORDER],
        "positive_class": dict(cb.POSITIVE_CLASS),
        "inputs": {
            "candidates": list(cb.CANDIDATE_INPUTS),
            "token": list(cb.TOKEN_INPUTS),
            "semantic": list(cb.SEMANTIC_INPUTS),
            "diagnostic_only": cb.DIAGNOSTIC_INPUT,
            "never_model_inputs": sorted(cb.EXCLUDED_INPUTS),
        },
        "methods": {
            "complexity_order": list(cb.METHODS),
            "diagnostic": cb.DIAGNOSTIC,
            "feature_sets": {
                name: [list(t) for t in sets] for name, sets in cb.METHOD_INPUTS.items()
            },
        },
        "preprocessing": {
            "transforms": "none",
            "scaling": "StandardScaler fitted on each fit's own training rows only",
            "missing_or_non_finite": "abort before fitting; no imputation",
        },
        "model": {
            "c_grid": list(cb.C_GRID),
            "solver_options": dict(cb.SOLVER_OPTIONS),
            "penalty_parameter": "left at scikit-learn's deprecated sentinel; l1_ratio=0 is L2",
            "scaler_options": dict(cb.SCALER_OPTIONS),
            "blas_threads": cb.BLAS_THREADS,
            "warnings": "error",
            "dtype": "float64",
        },
        "folds": {
            "algorithm": FOLD_ALGORITHM,
            "seed": FOLD_SEED,
            "outer": OUTER_FOLDS,
            "inner": INNER_FOLDS,
            "stratify_by": "binary_target",
        },
        "inner_selection": {
            "criterion": INNER_CRITERION,
            "tie_tolerance": TIE_TOLERANCE,
            "tie_break": ["smaller_c", "earlier_candidate_input"],
        },
        "metrics": {
            "primary": "auroc_incorrect_positive_average_rank_ties",
            "secondary": ["auprc_average_precision_with_prevalence", "log_loss", "brier"],
            "descriptive": "selective_accuracy",
            "selective_coverages": list(SELECTIVE_COVERAGES),
            "selective_order": "risk_ascending_then_ordinal",
            "log_loss_clip": "float64_eps",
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
        },
        "comparisons": [list(pair) for pair in PAIRS],
        "decision": {
            "min_delta_auroc": MIN_AUROC_GAIN,
            "auroc_ci_lower_strictly_above": 0.0,
            "max_delta_log_loss": 0.0,
            "rule": SELECTION_RULE_VERSION,
        },
        "final_models": {
            "methods": list(cb.METHODS),
            "choice_of_c_and_s1_feature": "5-fold CV on all eligible records, outer folds",
            "fit_rows": "all eligible records",
            "deployment_candidate": "the selected method only",
        },
        "package_versions": dict(cb.REQUIRED_PACKAGE_VERSIONS),
    }


def protocol_id() -> str:
    return _sha256_text(canonical_json(protocol_definition()))


# Frozen by D38. Any change to the protocol changes this value and fails check_protocol().
FROZEN_PROTOCOL_ID: Final = "b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4"


def check_protocol() -> str:
    current = protocol_id()
    if current != FROZEN_PROTOCOL_ID:
        raise SelectionError("the protocol differs from the frozen triviaqa_combiner_selection_v1")
    return current


@dataclass(frozen=True, eq=False)
class SelectionResult:
    protocol_id: str
    data: TrainingData
    outer: NDArray[np.int64]
    oof: Mapping[str, MethodOOF]
    metrics: Mapping[str, Mapping[str, Any]]
    comparisons: Mapping[tuple[str, str], Comparison]
    selected_method: str
    final_selections: Mapping[str, InnerSelection]
    artifacts: Mapping[str, Mapping[str, Any]]

    def summary(self) -> dict[str, Any]:
        """Aggregates only: no question IDs, questions, aliases or answers."""
        y = self.data.targets
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "protocol_version": cb.PROTOCOL_VERSION,
            "protocol_id": self.protocol_id,
            "training_run_id": self.data.run_id,
            "eligible_data_digest": self.data.eligible_digest,
            "label_counts": dict(self.data.label_counts),
            "eligible": {
                "n": int(y.size),
                "correct": int((y == 0).sum()),
                "incorrect": int(y.sum()),
            },
            "outer_fold_sizes": [
                {
                    "fold": f,
                    "correct": int(((self.outer == f) & (y == 0)).sum()),
                    "incorrect": int(((self.outer == f) & (y == 1)).sum()),
                }
                for f in range(OUTER_FOLDS)
            ],
            "methods": {
                name: {
                    "out_of_fold": dict(self.metrics[name]),
                    "outer_folds": [
                        {
                            "fold": d.outer_fold,
                            "chosen_features": list(d.selection.chosen.features),
                            "chosen_c": d.selection.chosen.c,
                            "inner_mean_log_loss": d.selection.chosen.mean_log_loss,
                            "auroc": d.auroc,
                            "standardized_coefficients": list(d.parameters["coefficients"]),
                            "n_iter": d.n_iter,
                        }
                        for d in oof.folds
                    ],
                }
                for name, oof in self.oof.items()
            },
            "comparisons": [self.comparisons[pair].to_dict() for pair in PAIRS],
            "decision": {
                "rule": SELECTION_RULE_VERSION,
                "improves": {f"{a}>{b}": self.comparisons[(a, b)].improves for a, b in PAIRS},
                "selected_method": self.selected_method,
                "combined_adds_useful_value": self.selected_method == cb.COMBINED,
            },
            "final_models": {
                name: {
                    "chosen_features": list(self.final_selections[name].chosen.features),
                    "chosen_c": self.final_selections[name].chosen.c,
                    "artifact_sha256": self.artifacts[name]["artifact_sha256"],
                }
                for name in cb.METHODS
            },
        }

    def oof_rows(self) -> list[dict[str, Any]]:
        """Per-record rows with question IDs. Ignored outputs only."""
        return [
            {
                "ordinal": record.ordinal,
                "question_id": record.question_id,
                "binary_target": record.target,
                "outer_fold": int(self.outer[i]),
                "risk": {name: float(self.oof[name].risk[i]) for name in self.oof},
            }
            for i, record in enumerate(self.data.records)
        ]


def run_selection(
    data: TrainingData,
    *,
    protocol: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
    fit: FitFunction = cb.fit_combiner,
    progress: Callable[[str], None] | None = None,
) -> SelectionResult:
    """The whole protocol on already-checked training data."""

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    outer = outer_folds(data)
    oof: dict[str, MethodOOF] = {}
    for method in (*cb.METHODS, cb.DIAGNOSTIC):
        say(f"nested cross-validation: {method}")
        oof[method] = nested_oof(data, method, outer, fit)
    metrics = {
        name: method_metrics(data.targets, result.risk, data.ordinals)
        for name, result in oof.items()
    }
    say(f"paired bootstrap: {resamples} resamples")
    comparisons = paired_bootstrap(
        data.targets, {m: oof[m].risk for m in cb.METHODS}, PAIRS, resamples
    )
    selected = select_method({pair: c.improves for pair, c in comparisons.items()})
    everything = np.arange(data.targets.size)
    final_selections: dict[str, InnerSelection] = {}
    artifacts: dict[str, Mapping[str, Any]] = {}
    for method in cb.METHODS:
        say(f"final fit: {method}")
        selection = inner_select(
            data, everything, cb.METHOD_INPUTS[method], outer, OUTER_FOLDS, fit
        )
        features = selection.chosen.features
        model = fit(
            data.matrix[:, data.columns(features)], data.targets, features, selection.chosen.c
        )
        final_selections[method] = selection
        artifacts[method] = cb.build_artifact(
            model,
            method=method,
            protocol_id=protocol,
            training_run_id=data.run_id,
            eligible_data_digest=data.eligible_digest,
        )
    return SelectionResult(
        protocol_id=protocol,
        data=data,
        outer=outer,
        oof=oof,
        metrics=metrics,
        comparisons=comparisons,
        selected_method=selected,
        final_selections=final_selections,
        artifacts=artifacts,
    )
