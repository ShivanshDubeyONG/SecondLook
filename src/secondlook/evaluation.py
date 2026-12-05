"""Pilot evaluation: exact-alias labels, flattened features and diagnostics (``DECISIONS.md`` D32).

Labelling is a separate stage after analysis. The runner first obtains a
stored analysis (reusing one already saved under the same ``analysis_id``),
then takes only the generated primary answer and matches it against the
record's usable aliases with the strict D29 matcher. The label never feeds
back into generation, sampling, NLI, clustering or the stored analysis.
``cant_tell`` analyses get no label.

All numbers here describe the development pilot only. They are not
evaluation evidence: nothing is calibrated, no threshold is chosen, and the
single-feature AUROCs are diagnostics with declared directions, computed on
data that will never be used for calibration or final testing.

Nothing in this module imports torch, transformers or DuckDB at import time.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from secondlook.matching import MATCHING_RULE_VERSION, match_answer_aliases, normalize_answer

if TYPE_CHECKING:
    from secondlook.analysis import AnalysisConfig, AnalysisResult
    from secondlook.fingerprint import ExecutionFingerprint
    from secondlook.storage import StoredAnalysis

__all__ = [
    "AUROC_FEATURES",
    "EVALUATOR_VERSION",
    "EvaluationError",
    "EvaluationRecord",
    "PilotRecord",
    "RunStats",
    "audit_queue",
    "build_evaluation_record",
    "evaluation_run_id",
    "flatten_analysis",
    "load_pilot_records",
    "run_records",
    "summarize",
    "tie_aware_auroc",
]

EVALUATOR_VERSION: Final = "triviaqa_pilot_evaluator_v1"
EVALUATION_RUN_SCHEMA_VERSION: Final = "secondlook.evaluation_run.v1"
EVALUATION_RECORD_SCHEMA_VERSION: Final = "secondlook.evaluation_record.v1"
SUMMARY_SCHEMA_VERSION: Final = "secondlook.pilot_summary.v1"
AUDIT_QUEUE_VERSION: Final = "pilot_audit_queue_v1"

CORRECT: Final = "correct"
INCORRECT: Final = "incorrect"

# Declared before any pilot result was seen: +1 means a larger value is expected to go
# with an incorrect answer, -1 a smaller value. AUROCs use score = direction * value.
AUROC_FEATURES: Final[Mapping[str, int]] = {
    "mean_nll": 1,
    "logprob_p10": -1,
    "mean_token_entropy": 1,
    "answer_token_count": 1,
    "minimum_selected_probability_diagnostic": -1,
    "sample_semantic_entropy": 1,
    "dominant_cluster_share": -1,
    "cluster_count": 1,
    "truncated_sample_count": 1,
    "primary_matches_largest_cluster": -1,
}
FEATURE_FIELDS: Final = (
    "mean_nll",
    "logprob_p10",
    "mean_token_entropy",
    "answer_token_count",
    "minimum_selected_probability_diagnostic",
    "primary_is_truncated",
    "sample_semantic_entropy",
    "dominant_cluster_share",
    "cluster_count",
    "truncated_sample_count",
    "primary_matches_largest_cluster",
)
TIMING_FIELDS: Final = (
    "primary_generation_seconds",
    "sampling_seconds",
    "nli_seconds",
    "clustering_seconds",
    "total_seconds",
)


class EvaluationError(Exception):
    """Inputs, stored results or evaluation records are inconsistent. Fails closed."""


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise EvaluationError(
            f"value is not canonical-JSON safe: {type(error).__name__}"
        ) from error


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- pilot records ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PilotRecord:
    """The parts of one pilot line the evaluation needs. Never written to tracked files."""

    ordinal: int
    question_id: str
    question: str
    usable_aliases: tuple[str, ...]
    source_split: str

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise EvaluationError("ordinal must be a non-negative integer")
        for name in ("question_id", "question"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise EvaluationError(f"{name} must be a non-blank string")
        if not self.usable_aliases or not all(isinstance(a, str) for a in self.usable_aliases):
            raise EvaluationError("a pilot record needs at least one usable alias")
        if self.source_split != "train":
            raise EvaluationError("pilot records must come from the source train split")


def load_pilot_records(jsonl_path: Path, limit: int | None = None) -> tuple[PilotRecord, ...]:
    """Read pilot lines in order; ranks must run 0, 1, 2, ... and IDs must be unique."""
    records: list[PilotRecord] = []
    with jsonl_path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle):
            if limit is not None and line_number >= limit:
                break
            data = json.loads(line)
            example = data["example"]
            record = PilotRecord(
                ordinal=data["pilot_rank"],
                question_id=example["question_id"],
                question=example["question"],
                usable_aliases=tuple(example["usable_aliases"]),
                source_split=example["source_split"],
            )
            if record.ordinal != line_number:
                raise EvaluationError("pilot ranks are not consecutive from 0")
            records.append(record)
    if len({r.question_id for r in records}) != len(records):
        raise EvaluationError("pilot question IDs are not unique")
    return tuple(records)


def evaluation_run_id(
    *,
    pilot_identity: Mapping[str, Any],
    analysis_config: Mapping[str, Any],
    execution_fingerprint: Mapping[str, Any],
    record_limit: int | None,
) -> str:
    """SHA-256 of the canonical JSON of everything that defines this evaluation run.

    Timings, timestamps and outputs are excluded, so resuming yields the same ID.
    """
    return sha256_text(
        canonical_json(
            {
                "evaluation_run_schema_version": EVALUATION_RUN_SCHEMA_VERSION,
                "evaluator_version": EVALUATOR_VERSION,
                "matching_rule_version": MATCHING_RULE_VERSION,
                "pilot": dict(pilot_identity),
                "analysis_config": dict(analysis_config),
                "execution_fingerprint": dict(execution_fingerprint),
                "record_limit": record_limit,
            }
        )
    )


# --- labelling and flattening -------------------------------------------------------------


def _largest_match(clustering: Mapping[str, Any]) -> bool:
    sizes = [c["size"] for c in clustering["clusters"]]
    largest = {c["cluster_index"] for c in clustering["clusters"] if c["size"] == max(sizes)}
    matched = set(clustering["primary_relationship"]["fully_matching_cluster_indices"])
    return bool(largest & matched)


def flatten_analysis(result: Mapping[str, Any]) -> dict[str, Any]:
    """Features and timings from a serialized analysis; ``None`` where a stage did not run."""
    flat: dict[str, Any] = dict.fromkeys(FEATURE_FIELDS)
    primary = result.get("primary")
    if primary is not None:
        token = primary["basic_token_features"]
        for name in (
            "mean_nll",
            "logprob_p10",
            "mean_token_entropy",
            "answer_token_count",
            "minimum_selected_probability_diagnostic",
        ):
            flat[name] = token[name]
        flat["primary_is_truncated"] = bool(token["is_truncated"])
    samples = result.get("samples")
    if samples is not None:
        flat["truncated_sample_count"] = sum(1 for s in samples["samples"] if s["is_truncated"])
    clustering = result.get("clustering")
    if clustering is not None:
        features = clustering["features"]
        flat["sample_semantic_entropy"] = features["sample_semantic_entropy"]
        flat["dominant_cluster_share"] = features["dominant_cluster_share"]
        flat["cluster_count"] = features["cluster_count"]
        flat["primary_matches_largest_cluster"] = _largest_match(clustering)
    timings = result["timings"]
    for name in TIMING_FIELDS:
        flat[name] = timings[name]
    return flat


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """One pilot question's evaluation. Contains dataset text; stored only in ignored files."""

    evaluation_run_id: str
    ordinal: int
    question_id: str
    analysis_id: str
    analysis_status: str
    failed_stage: str | None
    failure_reason_code: str | None
    primary_answer_text: str | None
    correctness_label: str | None
    matched_alias_index: int | None
    usable_alias_count: int
    features: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if self.analysis_status not in ("complete", "cant_tell"):
            raise EvaluationError(f"unknown analysis status {self.analysis_status!r}")
        complete = self.analysis_status == "complete"
        if complete != (self.correctness_label is not None):
            raise EvaluationError("exactly the complete analyses carry a correctness label")
        if complete == (self.failure_reason_code is not None) or complete == (
            self.failed_stage is not None
        ):
            raise EvaluationError("only cant_tell analyses carry a failure reason and stage")
        if self.correctness_label not in (None, CORRECT, INCORRECT):
            raise EvaluationError("unknown correctness label")
        if (self.correctness_label == CORRECT) != (self.matched_alias_index is not None):
            raise EvaluationError("a matched alias index exists exactly for correct answers")
        if complete and self.primary_answer_text is None:
            raise EvaluationError("a complete analysis has a primary answer")
        if [name for name, _ in self.features] != [*FEATURE_FIELDS, *TIMING_FIELDS]:
            raise EvaluationError("feature fields are not in the fixed order")
        canonical_json(self.to_dict())

    @property
    def feature_map(self) -> dict[str, Any]:
        return dict(self.features)

    @property
    def is_incorrect(self) -> bool | None:
        return None if self.correctness_label is None else self.correctness_label == INCORRECT

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_schema_version": EVALUATION_RECORD_SCHEMA_VERSION,
            "evaluation_run_id": self.evaluation_run_id,
            "ordinal": self.ordinal,
            "question_id": self.question_id,
            "analysis_id": self.analysis_id,
            "analysis_status": self.analysis_status,
            "failed_stage": self.failed_stage,
            "failure_reason_code": self.failure_reason_code,
            "primary_answer_text": self.primary_answer_text,
            "correctness_label": self.correctness_label,
            "matched_alias_index": self.matched_alias_index,
            "usable_alias_count": self.usable_alias_count,
            "features": dict(self.features),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationRecord:
        if data.get("record_schema_version") != EVALUATION_RECORD_SCHEMA_VERSION:
            raise EvaluationError("unsupported evaluation record schema version")
        features = data["features"]
        return cls(
            evaluation_run_id=data["evaluation_run_id"],
            ordinal=data["ordinal"],
            question_id=data["question_id"],
            analysis_id=data["analysis_id"],
            analysis_status=data["analysis_status"],
            failed_stage=data["failed_stage"],
            failure_reason_code=data["failure_reason_code"],
            primary_answer_text=data["primary_answer_text"],
            correctness_label=data["correctness_label"],
            matched_alias_index=data["matched_alias_index"],
            usable_alias_count=data["usable_alias_count"],
            features=tuple((name, features[name]) for name in (*FEATURE_FIELDS, *TIMING_FIELDS)),
        )


def build_evaluation_record(
    run_id: str, record: PilotRecord, result: Mapping[str, Any]
) -> EvaluationRecord:
    """Label one stored analysis. Only the primary answer text is matched."""
    if result.get("question") != record.question:
        raise EvaluationError("stored analysis is for a different question")
    status = result.get("status")
    analysis_id = result.get("analysis_id")
    if not isinstance(analysis_id, str):
        raise EvaluationError("stored analysis has no analysis_id")
    flat = flatten_analysis(result)
    features = tuple((name, flat[name]) for name in (*FEATURE_FIELDS, *TIMING_FIELDS))
    common: dict[str, Any] = {
        "evaluation_run_id": run_id,
        "ordinal": record.ordinal,
        "question_id": record.question_id,
        "analysis_id": analysis_id,
        "usable_alias_count": len(record.usable_aliases),
        "features": features,
    }
    if status == "complete":
        answer = result["primary"]["answer_text"]
        match = match_answer_aliases(answer, record.usable_aliases)
        return EvaluationRecord(
            **common,
            analysis_status="complete",
            failed_stage=None,
            failure_reason_code=None,
            primary_answer_text=answer,
            correctness_label=match.label,
            matched_alias_index=match.matched_alias_index,
        )
    if status == "cant_tell":
        primary = result.get("primary")
        return EvaluationRecord(
            **common,
            analysis_status="cant_tell",
            failed_stage=result["failed_stage"],
            failure_reason_code=result["reason_code"],
            primary_answer_text=None if primary is None else primary["answer_text"],
            correctness_label=None,
            matched_alias_index=None,
        )
    raise EvaluationError(f"unknown analysis status {status!r}")


# --- runner -------------------------------------------------------------------------------


class Analyzer(Protocol):
    @property
    def config(self) -> AnalysisConfig: ...

    @property
    def fingerprint(self) -> ExecutionFingerprint: ...

    def analyze(self, question: str) -> AnalysisResult: ...


class AnalysisResults(Protocol):
    def get(self, analysis_id: str) -> StoredAnalysis | None: ...

    def save(self, result: AnalysisResult) -> StoredAnalysis: ...


class EvaluationLedger(Protocol):
    def get_record(self, run_id: str, ordinal: int) -> EvaluationRecord | None: ...

    def save_record(self, record: EvaluationRecord) -> None: ...


@dataclass
class RunStats:
    already_evaluated: int = 0
    analyses_run: int = 0
    analyses_reused: int = 0
    evaluated: int = 0
    correct: int = 0
    incorrect: int = 0
    cant_tell: int = 0
    wall_seconds: float = 0.0


def run_records(
    records: Sequence[PilotRecord],
    analyzer: Analyzer,
    analysis_store: AnalysisResults,
    ledger: EvaluationLedger,
    run_id: str,
    *,
    progress: Callable[[str], None] = print,
    every: int = 25,
    after_record: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    stats: RunStats | None = None,
) -> RunStats:
    """Analyze, store, label and checkpoint each record in order; skip finished ones.

    Exactly one analysis result is held at a time. A record whose analysis is already
    stored is labelled from the stored JSON without rerunning the models.
    """
    from secondlook.analysis import compute_analysis_id

    stats = stats if stats is not None else RunStats()
    start = clock()
    for position, record in enumerate(records, 1):
        existing = ledger.get_record(run_id, record.ordinal)
        if existing is not None:
            if existing.question_id != record.question_id:
                raise EvaluationError("ledger ordinal belongs to a different question")
            stats.already_evaluated += 1
            continue
        analysis_id = compute_analysis_id(analyzer.config, record.question, analyzer.fingerprint)
        stored = analysis_store.get(analysis_id)
        if stored is None:
            result = analyzer.analyze(record.question)
            if result.analysis_id != analysis_id:
                raise EvaluationError("analyzer returned a different analysis_id")
            stored = analysis_store.save(result)
            del result
            stats.analyses_run += 1
        else:
            stats.analyses_reused += 1
        data = stored.result
        if data.get("analysis_id") != analysis_id:
            raise EvaluationError("stored analysis has a different analysis_id")
        evaluation = build_evaluation_record(run_id, record, data)
        del data, stored
        ledger.save_record(evaluation)
        stats.evaluated += 1
        if evaluation.correctness_label == CORRECT:
            stats.correct += 1
        elif evaluation.correctness_label == INCORRECT:
            stats.incorrect += 1
        else:
            stats.cant_tell += 1
        if after_record is not None:
            after_record()
        stats.wall_seconds = clock() - start
        if position % every == 0 or position == len(records):
            done = stats.evaluated
            rate = stats.wall_seconds / done if done else 0.0
            progress(
                f"[{position}/{len(records)}] new={done} skipped={stats.already_evaluated} "
                f"correct={stats.correct} incorrect={stats.incorrect} cant_tell={stats.cant_tell} "
                f"elapsed={stats.wall_seconds:.1f}s per_new={rate:.2f}s"
            )
    stats.wall_seconds = clock() - start
    return stats


# --- statistics ---------------------------------------------------------------------------


def tie_aware_auroc(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg), from average ranks."""
    if len(scores) != len(positives):
        raise EvaluationError("scores and labels differ in length")
    n_pos = sum(1 for p in positives if p)
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    if any(not math.isfinite(s) for s in scores):
        raise EvaluationError("AUROC scores must be finite")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    rank_sum = math.fsum(r for r, p in zip(ranks, positives, strict=True) if p)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def describe(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def quantile(q: float) -> float:
        position = q * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (position - low) * (ordered[high] - ordered[low])

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p10": quantile(0.10),
        "median": float(statistics.median(ordered)),
        "mean": math.fsum(ordered) / len(ordered),
        "p90": quantile(0.90),
        "max": ordered[-1],
    }


def _numeric(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def summarize(records: Sequence[EvaluationRecord]) -> dict[str, Any]:
    """Aggregate statistics only: no IDs, questions, aliases or answers."""
    complete = [r for r in records if r.analysis_status == "complete"]
    correct = [r for r in complete if r.correctness_label == CORRECT]
    incorrect = [r for r in complete if r.correctness_label == INCORRECT]
    cant_tell = [r for r in records if r.analysis_status == "cant_tell"]

    def feature_values(rows: Iterable[EvaluationRecord], name: str) -> list[float]:
        return [v for r in rows if (v := _numeric(r.feature_map[name])) is not None]

    features = {
        name: {
            "all_complete": describe(feature_values(complete, name)),
            "correct": describe(feature_values(correct, name)),
            "incorrect": describe(feature_values(incorrect, name)),
        }
        for name in FEATURE_FIELDS
    }
    aurocs = {}
    for name, direction in AUROC_FEATURES.items():
        pairs = [
            (direction * value, r.correctness_label == INCORRECT)
            for r in complete
            if (value := _numeric(r.feature_map[name])) is not None
        ]
        aurocs[name] = {
            "direction": "higher_is_riskier" if direction > 0 else "lower_is_riskier",
            "n": len(pairs),
            "auroc_incorrect_positive": tie_aware_auroc(
                [s for s, _ in pairs], [p for _, p in pairs]
            ),
        }
    timings = {name: describe(feature_values(records, name)) for name in TIMING_FIELDS}
    accuracy = len(correct) / len(complete) if complete else None
    return {
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "counts": {
            "records": len(records),
            "complete": len(complete),
            "cant_tell": len(cant_tell),
            "correct": len(correct),
            "incorrect": len(incorrect),
        },
        "exact_match_accuracy_of_complete": accuracy,
        "error_rate_of_complete": None if accuracy is None else 1 - accuracy,
        "wilson_95_interval_accuracy": _wilson(len(correct), len(complete)),
        "cant_tell_by_reason": dict(
            sorted(Counter(str(r.failure_reason_code) for r in cant_tell).items())
        ),
        "cant_tell_by_stage": dict(sorted(Counter(str(r.failed_stage) for r in cant_tell).items())),
        "cluster_count_distribution": _distribution(complete, "cluster_count"),
        "dominant_cluster_share_distribution": _distribution(complete, "dominant_cluster_share"),
        "truncated_sample_count_distribution": _distribution(complete, "truncated_sample_count"),
        "primary_truncated_count": sum(
            1 for r in records if r.feature_map["primary_is_truncated"] is True
        ),
        "primary_matches_largest_cluster_count": sum(
            1 for r in complete if r.feature_map["primary_matches_largest_cluster"] is True
        ),
        "accuracy_by_cluster_count": _accuracy_by(complete, "cluster_count"),
        "accuracy_by_dominant_cluster_share": _accuracy_by(complete, "dominant_cluster_share"),
        "feature_summaries": features,
        "single_feature_auroc_diagnostics": aurocs,
        "timing_seconds": timings,
    }


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [centre - half, centre + half]


def _key(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _distribution(rows: Sequence[EvaluationRecord], name: str) -> dict[str, int]:
    counter = Counter(_key(r.feature_map[name]) for r in rows)
    return dict(sorted(counter.items()))


def _accuracy_by(rows: Sequence[EvaluationRecord], name: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[EvaluationRecord]] = {}
    for row in rows:
        groups.setdefault(_key(row.feature_map[name]), []).append(row)
    return {
        key: {
            "n": len(group),
            "correct": sum(1 for r in group if r.correctness_label == CORRECT),
            "accuracy": sum(1 for r in group if r.correctness_label == CORRECT) / len(group),
        }
        for key, group in sorted(groups.items())
    }


# --- audit queue --------------------------------------------------------------------------


def _alias_overlap(answer: str, aliases: Sequence[str]) -> bool:
    """True if a normalized alias and the normalized answer share a contiguous token run."""
    answer_tokens = normalize_answer(answer).normalized_text.split()
    if not answer_tokens:
        return False
    for alias in aliases:
        alias_tokens = normalize_answer(alias).normalized_text.split()
        short, long = sorted((answer_tokens, alias_tokens), key=len)
        if short and any(
            long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1)
        ):
            return True
    return False


def audit_queue(
    records: Sequence[EvaluationRecord],
    pilot: Mapping[str, PilotRecord],
    run_id: str,
    random_per_label: int = 10,
) -> list[dict[str, Any]]:
    """Deterministic manual-audit queue (EXPERIMENT_CONTRACT §9). Contains dataset text.

    Strata: every ``cant_tell``; incorrect answers whose samples all agree and match the
    primary (confident consistent mistakes); incorrect answers that share a contiguous
    normalized token run with an alias (possible exact-match false negatives); correct
    answers with dominant cluster share at most 0.4; and a fixed hash-ranked check of
    ``random_per_label`` further correct and incorrect answers.
    """
    entries: dict[int, list[str]] = {}

    def add(record: EvaluationRecord, stratum: str) -> None:
        entries.setdefault(record.ordinal, []).append(stratum)

    for r in records:
        f = r.feature_map
        if r.analysis_status == "cant_tell":
            add(r, "cant_tell")
            continue
        if r.correctness_label == INCORRECT:
            if f["dominant_cluster_share"] == 1.0 and f["primary_matches_largest_cluster"]:
                add(r, "incorrect_full_agreement")
            assert r.primary_answer_text is not None
            if _alias_overlap(r.primary_answer_text, pilot[r.question_id].usable_aliases):
                add(r, "incorrect_alias_token_overlap")
        elif f["dominant_cluster_share"] is not None and f["dominant_cluster_share"] <= 0.4:
            add(r, "correct_low_agreement")
    for label in (CORRECT, INCORRECT):
        pool = sorted(
            (r for r in records if r.correctness_label == label and r.ordinal not in entries),
            key=lambda r: sha256_text(f"{AUDIT_QUEUE_VERSION}|{run_id}|{r.question_id}"),
        )
        for r in pool[:random_per_label]:
            add(r, f"hash_ranked_{label}")
    by_ordinal = {r.ordinal: r for r in records}
    queue = []
    for ordinal in sorted(entries):
        r = by_ordinal[ordinal]
        pilot_record = pilot[r.question_id]
        queue.append(
            {
                "audit_queue_version": AUDIT_QUEUE_VERSION,
                "strata": entries[ordinal],
                "ordinal": ordinal,
                "question_id": r.question_id,
                "question": pilot_record.question,
                "primary_answer_text": r.primary_answer_text,
                "usable_aliases": list(pilot_record.usable_aliases),
                "correctness_label": r.correctness_label,
                "analysis_status": r.analysis_status,
                "failure_reason_code": r.failure_reason_code,
                "dominant_cluster_share": r.feature_map["dominant_cluster_share"],
                "cluster_count": r.feature_map["cluster_count"],
                "manual_label": None,
            }
        )
    return queue


def audit_counts(queue: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata: Counter[str] = Counter(s for entry in queue for s in entry["strata"])
    return {"entries": len(queue), "by_stratum": dict(sorted(strata.items()))}
