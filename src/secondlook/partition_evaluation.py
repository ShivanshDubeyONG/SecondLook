"""Resumable evaluation of a frozen experiment partition (``docs/DECISIONS.md`` D37, D40).

For every record of an allowed ``triviaqa_partitions_v1`` partition, in partition order:
derive the expected analysis ID, skip the record if its evaluation is already committed,
otherwise reuse a stored analysis with that ID or run the analyzer once and store it, apply
the tri-state correctness policy ``exact_with_forward_containment_ambiguity_v1`` (D35) to
the primary answer only, and commit one evaluation record. Progress is counted only after
that commit.

Exactly three partitions can be loaded, each under a fixed rule (:data:`PARTITION_RULES`):
training, which must begin with the exact verified pilot (D37); calibration (D40), which has
no pilot prefix and is loaded only when the caller names the calibration runner; and the
final test (D42), loaded only when the caller names the final-test runner **and** passes a
final-test authorization issued by :func:`secondlook.final_test.authorize`, which checks the
frozen plan, protocol, combiners, calibrators, state policy, package versions, manifest
entry, output paths, lock and network guard. The rules are immutable; no argument can add a
partition. Reserve and source test are refused before any file is opened. These guards
prevent accidental use; they are not a security boundary. Labels never feed back into the
analysis.
``ambiguous`` and ``cant_tell`` records get no binary target.

The live analyzer is unchanged; reusing a stored analysis is this runner's decision, not
an analyzer cache. Everything here describes development data. Nothing is fitted,
calibrated or thresholded.

This module imports no torch, transformers or DuckDB at import time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol

from secondlook.correctness import (
    AMBIGUITY_REASON,
    AMBIGUOUS,
    CORRECT,
    INCORRECT,
    LABELS,
    POLICY_VERSION,
    assess_answer_correctness,
    binary_target,
)
from secondlook.datasets import partitions as pt
from secondlook.datasets import triviaqa as tq
from secondlook.evaluation import AUROC_FEATURES, tie_aware_auroc
from secondlook.matching import MATCHING_RULE_VERSION

if TYPE_CHECKING:
    from secondlook.analysis import AnalysisConfig, AnalysisResult
    from secondlook.fingerprint import ExecutionFingerprint
    from secondlook.storage import StoredAnalysis

__all__ = [
    "ALLOWED_PARTITIONS",
    "CALIBRATION_RUNNER",
    "FINAL_TEST_RUNNER",
    "PARTITION_RULES",
    "REFUSED_PARTITIONS",
    "RUNNER_VERSION",
    "PartitionEvaluation",
    "PartitionEvaluationError",
    "PartitionInput",
    "PartitionRule",
    "PartitionRunStats",
    "RunLock",
    "audit_queue",
    "build_partition_evaluation",
    "compare_pilot_record",
    "flatten_partition_analysis",
    "frozen_config_mismatches",
    "load_partition_input",
    "partition_identity",
    "protected_file_metadata",
    "run_config",
    "run_id_for",
    "run_partition",
    "summarize_partition",
]

RUNNER_VERSION: Final = "triviaqa_partition_evaluator_v1"
RUN_SCHEMA_VERSION: Final = "secondlook.partition_evaluation_run.v1"
RECORD_SCHEMA_VERSION: Final = "secondlook.partition_evaluation_record.v1"
SUMMARY_SCHEMA_VERSION: Final = "secondlook.partition_evaluation_summary.v1"
AUDIT_QUEUE_VERSION: Final = "partition_audit_queue_v1"
LOCK_SCHEMA_VERSION: Final = "secondlook.runner_lock.v1"


@dataclass(frozen=True, slots=True)
class PartitionRule:
    """How one partition may be loaded. Fixed here; callers cannot add or change a rule."""

    partition: str
    requires_pilot_prefix: bool
    required_runner: str | None
    requires_authorization: bool = False


# The only caller allowed to load calibration records (``experiments/run_triviaqa_calibration.py``).
# A guard against accidental use from another script, not a security boundary.
CALIBRATION_RUNNER: Final = "run_triviaqa_calibration"
# The only caller allowed to load final-test records (``experiments/run_triviaqa_final_test.py``),
# and only with a final-test authorization (D42).
FINAL_TEST_RUNNER: Final = "run_triviaqa_final_test"
PARTITION_RULES: Final[Mapping[str, PartitionRule]] = MappingProxyType(
    {
        # D37: unchanged; the training identity and run ID depend on this rule.
        pt.TRAINING: PartitionRule(pt.TRAINING, requires_pilot_prefix=True, required_runner=None),
        # D40: calibration inference, no pilot prefix, calibration runner only.
        pt.CALIBRATION: PartitionRule(
            pt.CALIBRATION, requires_pilot_prefix=False, required_runner=CALIBRATION_RUNNER
        ),
        # D42: final test, no pilot prefix, final-test runner and authorization only.
        pt.FINAL_TEST: PartitionRule(
            pt.FINAL_TEST,
            requires_pilot_prefix=False,
            required_runner=FINAL_TEST_RUNNER,
            requires_authorization=True,
        ),
    }
)
ALLOWED_PARTITIONS: Final = tuple(PARTITION_RULES)
# Refused explicitly, by every caller.
REFUSED_PARTITIONS: Final = (pt.RESERVE, "source_test")
# The record origin every record of a partition without a pilot prefix must have.
_EXPECTED_ORIGIN: Final[Mapping[str, str]] = MappingProxyType(
    {pt.CALIBRATION: pt.ORIGIN_RANKED, pt.FINAL_TEST: pt.ORIGIN_SOURCE_ORDER}
)
COMPLETE: Final = "complete"
CANT_TELL: Final = "cant_tell"

TOKEN_FEATURES: Final = (
    "mean_nll",
    "logprob_p10",
    "negative_logprob_p10",
    "mean_token_entropy",
    "answer_token_count",
    "minimum_selected_probability_diagnostic",
    "max_vocab_tail_probability_mass",
)
SEMANTIC_FEATURES: Final = (
    "sample_semantic_entropy",
    "dominant_cluster_share",
    "semantic_disagreement",
    "cluster_count",
)
RELATIONSHIP_FIELDS: Final = (
    "primary_relationship",
    "primary_equivalent_sample_count",
    "primary_matches_largest_cluster",
)
TRUNCATION_FIELDS: Final = ("primary_is_truncated", "truncated_sample_count")
TIMING_FIELDS: Final = (
    "primary_generation_seconds",
    "sampling_seconds",
    "nli_seconds",
    "clustering_seconds",
    "total_seconds",
)
FIELDS: Final = (
    *TOKEN_FEATURES,
    *SEMANTIC_FEATURES,
    *RELATIONSHIP_FIELDS,
    *TRUNCATION_FIELDS,
    *TIMING_FIELDS,
)
NUMERIC_SUMMARY_FIELDS: Final = (
    *TOKEN_FEATURES,
    *SEMANTIC_FEATURES,
    "primary_equivalent_sample_count",
    "truncated_sample_count",
)
RELATIONSHIPS: Final = (
    "in_largest_cluster",
    "in_smaller_cluster",
    "partial_equivalence_only",
    "no_equivalent_sample",
)


class PartitionEvaluationError(Exception):
    """An input, configuration, stored result, lock or invariant check failed. Fails closed."""


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise PartitionEvaluationError(
            f"value is not canonical-JSON safe: {type(error).__name__}"
        ) from error


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- inputs ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PartitionInput:
    """One partition record as the runner needs it. Holds dataset text; never tracked."""

    partition: str
    ordinal: int
    question_id: str
    question: str
    usable_aliases: tuple[str, ...]
    answer_type: str | None
    origin: str
    pilot_rank: int | None

    def __post_init__(self) -> None:
        if self.partition not in ALLOWED_PARTITIONS:
            raise PartitionEvaluationError(f"partition {self.partition!r} may not be evaluated")
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise PartitionEvaluationError("ordinal must be a non-negative integer")
        for name in ("question_id", "question"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise PartitionEvaluationError(f"{name} must be a non-blank string")
        if not self.usable_aliases or not all(isinstance(a, str) for a in self.usable_aliases):
            raise PartitionEvaluationError("a record needs at least one usable alias")


@dataclass(frozen=True, slots=True)
class LoadedPartition:
    manifest: dict[str, Any]
    identity: dict[str, Any]
    records: tuple[PartitionInput, ...]
    pilot_prefix_count: int


def _read_jsonl(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in pt.jsonl_lines(data)]


def _rule(partition: object, runner: str | None, authorization: object = None) -> PartitionRule:
    """The fixed rule for ``partition``; refused before any file is opened."""
    if partition in REFUSED_PARTITIONS:
        raise PartitionEvaluationError(
            f"partition {partition!r} may not be evaluated; reserve and source test are refused"
        )
    if not isinstance(partition, str) or partition not in PARTITION_RULES:
        raise PartitionEvaluationError(
            f"partition {partition!r} may not be evaluated; only {list(ALLOWED_PARTITIONS)}"
        )
    rule = PARTITION_RULES[partition]
    if rule.required_runner is not None and runner != rule.required_runner:
        raise PartitionEvaluationError(
            f"partition {partition!r} may be evaluated only by {rule.required_runner}"
        )
    if rule.requires_authorization:
        from secondlook import final_test

        try:
            final_test.check_authorization(authorization)
        except final_test.FinalTestError as error:
            raise PartitionEvaluationError(
                f"partition {partition!r} needs a valid final-test authorization: {error}"
            ) from error
    return rule


def protected_file_metadata(
    root: Path, manifest: Mapping[str, Any], partition: str
) -> dict[str, Any]:
    """Size and ``mtime_ns`` of a partition JSONL file, compared with the manifest size.

    Never opens or reads the file: this is how a partition that is not yet authorized is
    checked (D40). NTFS last-access times are not used.
    """
    entry = manifest["partitions"][partition]["local_output"]
    path = root / entry["relative_path"]
    if not path.is_file():
        return {"partition": partition, "present": False}
    status = path.stat()
    return {
        "partition": partition,
        "present": True,
        "size_bytes": status.st_size,
        "size_matches_manifest": status.st_size == entry["size_bytes"],
        "mtime_ns": status.st_mtime_ns,
    }


def load_partition_input(
    root: Path,
    partition: str,
    *,
    limit: int | None = None,
    manifest_relative: Path | None = None,
    opened: list[str] | None = None,
    runner: str | None = None,
    authorization: object = None,
) -> LoadedPartition:
    """Verified records of one allowed partition, in partition order.

    Refuses reserve, source test and any unknown partition, refuses calibration unless
    ``runner`` is :data:`CALIBRATION_RUNNER`, and refuses the final test unless ``runner`` is
    :data:`FINAL_TEST_RUNNER` and ``authorization`` is a valid final-test authorization, all
    before opening a file.
    Checks: the tracked partition manifest records the frozen experiment configuration; the
    JSONL size, hash, canonical form, count, order and digests match it; for training, the
    first records equal the verified pilot exactly; for calibration, no record comes from
    the pilot and the manifest's overlap audit passed; for the final test, every record is in
    source order and the overlap audit passed. ``opened`` collects the relative
    paths read, for audits.
    """
    rule = _rule(partition, runner, authorization)
    log = opened if opened is not None else []

    def read(relative: str | os.PathLike[str]) -> bytes:
        log.append(Path(relative).as_posix())
        return (root / relative).read_bytes()

    relative = manifest_relative or Path(pt.DEFAULT_PARTITION_MANIFEST)
    manifest: dict[str, Any] = json.loads(read(relative).decode("utf-8"))
    if manifest.get("experiment_config") != pt.frozen_experiment_config():
        raise PartitionEvaluationError(
            "partition manifest does not record the frozen experiment configuration"
        )
    if manifest.get("partition_config", {}).get("partition_version") != pt.PARTITION_VERSION:
        raise PartitionEvaluationError("partition manifest has an unexpected partition version")
    if manifest.get("protected_content_tracked") is not False:
        raise PartitionEvaluationError("partition manifest is not aggregate-only")
    entry = manifest["partitions"][partition]
    data = read(entry["local_output"]["relative_path"])
    try:
        pt.check_jsonl(data, partition, entry)
    except pt.PartitionError as error:
        raise PartitionEvaluationError(f"{partition} JSONL check failed: {error}") from error
    lines = _read_jsonl(data)
    del data
    if rule.requires_pilot_prefix:
        prefix = _check_pilot_prefix(manifest, lines, read)
    else:
        prefix = _check_no_pilot(manifest, lines, _EXPECTED_ORIGIN[partition])

    records = tuple(
        PartitionInput(
            partition=partition,
            ordinal=line["partition_ordinal"],
            question_id=line["example"]["question_id"],
            question=line["example"]["question"],
            usable_aliases=tuple(line["example"]["usable_aliases"]),
            answer_type=line["example"].get("answer_type"),
            origin=line["origin"],
            pilot_rank=line["pilot_rank"],
        )
        for line in lines
    )
    if [r.ordinal for r in records] != list(range(len(records))):
        raise PartitionEvaluationError("partition ordinals are not 0..n-1")
    identity = partition_identity(manifest, partition)
    if identity.get("pilot_prefix_count", 0) != prefix:
        raise PartitionEvaluationError("the pilot prefix differs from the manifest")
    if limit is not None:
        if not 0 < limit <= len(records):
            raise PartitionEvaluationError(f"limit must be between 1 and {len(records)}")
        records = records[:limit]
    return LoadedPartition(manifest, identity, records, prefix)


def partition_identity(manifest: Mapping[str, Any], partition: str) -> dict[str, Any]:
    """The run-identity fields of one partition, from the tracked manifest alone.

    For training the content is exactly that of D37 (the training run ID depends on it);
    calibration has no pilot fields. Reads no file.
    """
    rule = PARTITION_RULES[partition]
    entry = manifest["partitions"][partition]
    pilot_info = manifest["pilot"]
    pilot_identity = (
        {
            "pilot_prefix_count": pilot_info["pilot_count"],
            "pilot_ordered_question_ids_sha256": pilot_info["pilot_ordered_question_ids_sha256"],
            "pilot_membership_sha256": pilot_info["pilot_membership_sha256"],
        }
        if rule.requires_pilot_prefix
        else {}
    )
    return {
        "partition": partition,
        "partition_version": manifest["partition_config"]["partition_version"],
        "partition_algorithm": manifest["partition_config"]["algorithm_version"],
        "partition_seed": manifest["partition_config"]["seed"],
        "dataset_name": manifest["dataset_name"],
        "source_revision": manifest["source_revision"],
        "configuration": manifest["configuration"],
        "source_split": entry["source_split"],
        "expected_count": entry["count"],
        "ordered_question_ids_sha256": entry["ordered_question_ids_sha256"],
        "membership_sha256": entry["membership_sha256"],
        "jsonl_sha256": entry["local_output"]["sha256"],
        **pilot_identity,
        "adapter_version": manifest["adapter_version"],
    }


def _check_pilot_prefix(
    manifest: Mapping[str, Any],
    lines: Sequence[Mapping[str, Any]],
    read: Callable[[str | os.PathLike[str]], bytes],
) -> int:
    """Training (D37): the partition begins with the exact verified pilot."""
    pilot_info = manifest["pilot"]
    pilot_manifest = json.loads(read(Path(tq.DEFAULT_PILOT_MANIFEST)).decode("utf-8"))
    local = pilot_manifest["local_output"]
    pilot_data = read(local["relative_path"])
    if (
        len(pilot_data) != local["size_bytes"]
        or hashlib.sha256(pilot_data).hexdigest() != local["sha256"]
        or pilot_manifest["ordered_question_ids_sha256"]
        != pilot_info["pilot_ordered_question_ids_sha256"]
    ):
        raise PartitionEvaluationError("pilot files do not match the partition manifest")
    pilot_lines = _read_jsonl(pilot_data)
    prefix = len(pilot_lines)
    if prefix != pilot_info["pilot_count"] or [x["example"] for x in lines[:prefix]] != [
        x["example"] for x in pilot_lines
    ]:
        raise PartitionEvaluationError("the partition does not begin with the exact pilot")
    del pilot_lines, pilot_data
    return prefix


def _check_no_pilot(
    manifest: Mapping[str, Any],
    lines: Sequence[Mapping[str, Any]],
    origin: str = pt.ORIGIN_RANKED,
) -> int:
    """Calibration (D40) and final test (D42): every record has the partition's own origin
    (``ranked`` or ``source_order``), none from the pilot, and the overlap audit passed."""
    checks = manifest.get("overlap_audit", {}).get("checks")
    if not isinstance(checks, Mapping) or not checks or not all(v is True for v in checks.values()):
        raise PartitionEvaluationError("the partition manifest's overlap audit did not pass")
    if any(line["origin"] != origin or line["pilot_rank"] is not None for line in lines):
        raise PartitionEvaluationError("a record without a pilot prefix comes from the pilot")
    return 0


# --- frozen configuration -------------------------------------------------------------------


def live_experiment_values(config: AnalysisConfig) -> dict[str, Any]:
    """The live values that the frozen ``secondlook_experiment_v1`` fields describe."""
    from secondlook import token_stats
    from secondlook.fingerprint import ANALYSIS_PIPELINE_VERSION

    primary, sampling, nli = config.primary, config.sampling, config.nli
    decoding = primary.decoding_parameters()
    greedy = decoding["do_sample"] is False and decoding["num_beams"] == 1
    statistic_fields = set(token_stats.TokenStatistic.__dataclass_fields__)
    return {
        "analysis_pipeline_version": ANALYSIS_PIPELINE_VERSION,
        "primary_generation": {
            "model_id": primary.model_name,
            "revision": primary.revision,
            "dtype": primary.dtype,
            "prompt_version": primary.prompt.prompt_version,
            "decoding": "greedy" if greedy else "not greedy",
            "max_new_tokens": primary.max_new_tokens,
            "num_alternatives": primary.num_alternatives,
        },
        "sampling": {
            "num_samples": sampling.num_samples,
            "seed": sampling.seed,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "repetition_penalty": sampling.repetition_penalty,
            "max_new_tokens": sampling.max_new_tokens,
        },
        "token_statistics": {
            "probability_source": (
                "raw logits" if decoding["logits_for_statistics"] == "raw" else "processed"
            ),
            "entropy": (
                "full model vocabulary, natural log"
                if {"entropy", "vocab_tail_probability_mass"} <= statistic_fields
                else "unknown"
            ),
            "numerical_diagnostic": (
                "vocab_tail_probability_mass"
                if "vocab_tail_probability_mass" in statistic_fields
                else "missing"
            ),
            "next_token_alternatives": primary.num_alternatives,
        },
        "nli": {
            "model_id": nli.model_id,
            "revision": nli.revision,
            "dtype": nli.dtype,
            "equivalence_rule_version": config.equivalence_rule_version,
            "clustering_algorithm_version": config.clustering_algorithm_version,
        },
        "correctness": {
            "policy_version": POLICY_VERSION,
            "matching_rule_version": MATCHING_RULE_VERSION,
            "positive_class": "incorrect" if binary_target(INCORRECT) == 1 else "correct",
            "ambiguous": (
                "excluded from binary training targets, calibration and metrics"
                if binary_target(AMBIGUOUS) is None
                else "has a binary target"
            ),
        },
    }


def frozen_config_mismatches(frozen: Mapping[str, Any], live: Mapping[str, Any]) -> list[str]:
    """Dotted names of every frozen value that differs from the live value."""
    mismatches = []
    for section, value in live.items():
        if isinstance(value, Mapping):
            frozen_section = frozen.get(section)
            if not isinstance(frozen_section, Mapping):
                mismatches.append(section)
                continue
            for key, live_value in value.items():
                frozen_value = frozen_section.get(key, KeyError)
                if type(frozen_value) is not type(live_value) or frozen_value != live_value:
                    mismatches.append(f"{section}.{key}")
        elif frozen.get(section) != value:
            mismatches.append(section)
    return mismatches


# --- run identity ---------------------------------------------------------------------------


def run_config(
    *,
    partition_identity: Mapping[str, Any],
    analysis_config: Mapping[str, Any],
    execution_fingerprint: Mapping[str, Any],
    experiment_config: Mapping[str, Any],
    record_limit: int | None,
    final_test_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything that defines a run. No timings, timestamps, progress or local paths.

    ``final_test_binding`` (final test only, D42) adds the frozen plan, protocol and artifact
    hashes to the identity; without it the configuration, and so the training (D37) and
    calibration (D41) run IDs, are exactly as before.
    """
    binding = {} if final_test_binding is None else {"final_test_binding": dict(final_test_binding)}
    return {
        "run_schema_version": RUN_SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "experiment_contract_version": experiment_config["experiment_contract_version"],
        "experiment_config": dict(experiment_config),
        "partition": dict(partition_identity),
        "analysis_config": dict(analysis_config),
        "execution_fingerprint": dict(execution_fingerprint),
        "correctness_policy_version": POLICY_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "record_limit": record_limit,
        **binding,
    }


def run_id_for(config: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of :func:`run_config`."""
    return sha256_text(canonical_json(dict(config)))


# --- flattening and evaluation records ------------------------------------------------------


def _relationship(clustering: Mapping[str, Any]) -> tuple[str, int, bool]:
    relation = clustering["primary_relationship"]
    equivalent = len(relation["equivalent_sample_ids"])
    matching = set(relation["fully_matching_cluster_indices"])
    sizes = {c["cluster_index"]: c["size"] for c in clustering["clusters"]}
    largest = {i for i, s in sizes.items() if s == max(sizes.values())}
    if matching & largest:
        return "in_largest_cluster", equivalent, True
    if matching:
        return "in_smaller_cluster", equivalent, False
    if equivalent:
        return "partial_equivalence_only", equivalent, False
    return "no_equivalent_sample", equivalent, False


def flatten_partition_analysis(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fixed-order fields from a serialized analysis; ``None`` where a stage did not run."""
    flat: dict[str, Any] = dict.fromkeys(FIELDS)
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
        flat["negative_logprob_p10"] = -token["logprob_p10"]
        flat["max_vocab_tail_probability_mass"] = max(
            t["statistic"]["vocab_tail_probability_mass"] for t in primary["tokens"]
        )
        flat["primary_is_truncated"] = bool(token["is_truncated"])
    samples = result.get("samples")
    if samples is not None:
        flat["truncated_sample_count"] = sum(1 for s in samples["samples"] if s["is_truncated"])
    clustering = result.get("clustering")
    if clustering is not None:
        features = clustering["features"]
        flat["sample_semantic_entropy"] = features["sample_semantic_entropy"]
        flat["dominant_cluster_share"] = features["dominant_cluster_share"]
        flat["semantic_disagreement"] = 1.0 - features["dominant_cluster_share"]
        flat["cluster_count"] = features["cluster_count"]
        (
            flat["primary_relationship"],
            flat["primary_equivalent_sample_count"],
            flat["primary_matches_largest_cluster"],
        ) = _relationship(clustering)
    timings = result["timings"]
    for name in TIMING_FIELDS:
        flat[name] = timings[name]
    return flat


@dataclass(frozen=True, slots=True)
class PartitionEvaluation:
    """One partition record's tri-state evaluation. Holds dataset text; ignored files only."""

    evaluation_run_id: str
    partition: str
    ordinal: int
    question_id: str
    analysis_id: str
    analysis_status: str
    failed_stage: str | None
    failure_reason_code: str | None
    correctness_policy_version: str
    correctness_label: str | None
    binary_target: int | None
    ambiguity_reason: str | None
    assessment_json: str | None
    fields: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if self.partition not in ALLOWED_PARTITIONS:
            raise PartitionEvaluationError(f"partition {self.partition!r} may not be evaluated")
        if self.analysis_status not in (COMPLETE, CANT_TELL):
            raise PartitionEvaluationError(f"unknown analysis status {self.analysis_status!r}")
        if self.correctness_policy_version != POLICY_VERSION:
            raise PartitionEvaluationError("unknown correctness policy version")
        complete = self.analysis_status == COMPLETE
        if complete != (self.correctness_label is not None) or complete != (
            self.assessment_json is not None
        ):
            raise PartitionEvaluationError(
                "exactly the complete analyses carry a tri-state label and assessment"
            )
        if complete == (self.failed_stage is not None) or complete == (
            self.failure_reason_code is not None
        ):
            raise PartitionEvaluationError("only cant_tell analyses carry a failure stage/reason")
        if self.correctness_label is not None and self.correctness_label not in LABELS:
            raise PartitionEvaluationError(f"unknown label {self.correctness_label!r}")
        expected_target = (
            None if self.correctness_label is None else binary_target(self.correctness_label)
        )
        if type(self.binary_target) is not type(expected_target) or (
            self.binary_target != expected_target
        ):
            raise PartitionEvaluationError("binary target does not follow the label")
        if (self.ambiguity_reason is not None) != (self.correctness_label == AMBIGUOUS) or (
            self.ambiguity_reason not in (None, AMBIGUITY_REASON)
        ):
            raise PartitionEvaluationError("ambiguity reason does not follow the label")
        if self.assessment_json is not None:
            assessment = json.loads(self.assessment_json)
            if (
                canonical_json(assessment) != self.assessment_json
                or assessment["label"] != self.correctness_label
                or assessment["ambiguity_reason"] != self.ambiguity_reason
                or assessment["policy"]["policy_version"] != self.correctness_policy_version
            ):
                raise PartitionEvaluationError("assessment JSON disagrees with the record")
        if [name for name, _ in self.fields] != list(FIELDS):
            raise PartitionEvaluationError("fields are not in the fixed order")
        canonical_json(self.to_dict())

    @property
    def field_map(self) -> dict[str, Any]:
        return dict(self.fields)

    @property
    def assessment(self) -> dict[str, Any] | None:
        return None if self.assessment_json is None else json.loads(self.assessment_json)

    @property
    def primary_answer_text(self) -> str | None:
        assessment = self.assessment
        return None if assessment is None else str(assessment["prediction_original"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "evaluation_run_id": self.evaluation_run_id,
            "partition": self.partition,
            "ordinal": self.ordinal,
            "question_id": self.question_id,
            "analysis_id": self.analysis_id,
            "analysis_status": self.analysis_status,
            "failed_stage": self.failed_stage,
            "failure_reason_code": self.failure_reason_code,
            "correctness_policy_version": self.correctness_policy_version,
            "correctness_label": self.correctness_label,
            "binary_target": self.binary_target,
            "ambiguity_reason": self.ambiguity_reason,
            "assessment": self.assessment,
            "fields": dict(self.fields),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PartitionEvaluation:
        if data.get("record_schema_version") != RECORD_SCHEMA_VERSION:
            raise PartitionEvaluationError("unsupported evaluation record schema version")
        values = data["fields"]
        if set(values) != set(FIELDS):
            raise PartitionEvaluationError("evaluation fields are missing or unexpected")
        assessment = data["assessment"]
        return cls(
            evaluation_run_id=data["evaluation_run_id"],
            partition=data["partition"],
            ordinal=data["ordinal"],
            question_id=data["question_id"],
            analysis_id=data["analysis_id"],
            analysis_status=data["analysis_status"],
            failed_stage=data["failed_stage"],
            failure_reason_code=data["failure_reason_code"],
            correctness_policy_version=data["correctness_policy_version"],
            correctness_label=data["correctness_label"],
            binary_target=data["binary_target"],
            ambiguity_reason=data["ambiguity_reason"],
            assessment_json=None if assessment is None else canonical_json(assessment),
            fields=tuple((name, values[name]) for name in FIELDS),
        )


def build_partition_evaluation(
    run_id: str, record: PartitionInput, result: Mapping[str, Any]
) -> PartitionEvaluation:
    """Assess one stored analysis. Only the primary answer text is assessed."""
    if result.get("question") != record.question:
        raise PartitionEvaluationError("stored analysis is for a different question")
    analysis_id = result.get("analysis_id")
    if not isinstance(analysis_id, str):
        raise PartitionEvaluationError("stored analysis has no analysis_id")
    flat = flatten_partition_analysis(result)
    common: dict[str, Any] = {
        "evaluation_run_id": run_id,
        "partition": record.partition,
        "ordinal": record.ordinal,
        "question_id": record.question_id,
        "analysis_id": analysis_id,
        "correctness_policy_version": POLICY_VERSION,
        "fields": tuple((name, flat[name]) for name in FIELDS),
    }
    status = result.get("status")
    if status == COMPLETE:
        assessment = assess_answer_correctness(
            result["primary"]["answer_text"], list(record.usable_aliases)
        )
        return PartitionEvaluation(
            **common,
            analysis_status=COMPLETE,
            failed_stage=None,
            failure_reason_code=None,
            correctness_label=assessment.label,
            binary_target=binary_target(assessment.label),
            ambiguity_reason=assessment.ambiguity_reason,
            assessment_json=canonical_json(assessment.to_dict()),
        )
    if status == CANT_TELL:
        return PartitionEvaluation(
            **common,
            analysis_status=CANT_TELL,
            failed_stage=result["failed_stage"],
            failure_reason_code=result["reason_code"],
            correctness_label=None,
            binary_target=None,
            ambiguity_reason=None,
            assessment_json=None,
        )
    raise PartitionEvaluationError(f"unknown analysis status {status!r}")


# --- runner ---------------------------------------------------------------------------------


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
    def get_record(self, run_id: str, ordinal: int) -> PartitionEvaluation | None: ...

    def save_record(self, record: PartitionEvaluation) -> None: ...


@dataclass
class PartitionRunStats:
    """Counters for one session. Label counts include previously committed records."""

    skipped: int = 0
    analyses_run: int = 0
    analyses_reused: int = 0
    evaluated: int = 0
    complete: int = 0
    cant_tell: int = 0
    correct: int = 0
    ambiguous: int = 0
    incorrect: int = 0
    wall_seconds: float = 0.0

    def count(self, evaluation: PartitionEvaluation) -> None:
        if evaluation.analysis_status == CANT_TELL:
            self.cant_tell += 1
            return
        self.complete += 1
        label = evaluation.correctness_label
        if label == CORRECT:
            self.correct += 1
        elif label == AMBIGUOUS:
            self.ambiguous += 1
        else:
            self.incorrect += 1


RecordCheck = Callable[[PartitionInput, Mapping[str, Any], PartitionEvaluation], None]


def run_partition(
    records: Sequence[PartitionInput],
    analyzer: Analyzer,
    analysis_store: AnalysisResults,
    ledger: EvaluationLedger,
    run_id: str,
    *,
    progress: Callable[[str], None] = print,
    every: int = 100,
    before_record: Callable[[PartitionInput], None] | None = None,
    check_record: RecordCheck | None = None,
    after_commit: Callable[[], None] | None = None,
    resources: Callable[[], str] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    stats: PartitionRunStats | None = None,
) -> PartitionRunStats:
    """Evaluate ``records`` in order, exactly once each, holding one analysis at a time.

    ``before_record`` runs before a record that still needs work (the pilot-prefix gate);
    ``check_record`` runs after the analysis is stored and the evaluation built, before the
    evaluation is committed; ``after_commit`` runs after each commit.
    """
    from secondlook.analysis import compute_analysis_id

    stats = stats if stats is not None else PartitionRunStats()
    start = clock()
    recent: deque[float] = deque(maxlen=every + 1)
    recent.append(start)
    total = len(records)
    for position, record in enumerate(records, 1):
        expected = compute_analysis_id(analyzer.config, record.question, analyzer.fingerprint)
        existing = ledger.get_record(run_id, record.ordinal)
        if existing is not None:
            if existing.question_id != record.question_id or existing.analysis_id != expected:
                raise PartitionEvaluationError(
                    f"committed evaluation at ordinal {record.ordinal} does not match the input"
                )
            stats.skipped += 1
            stats.count(existing)
            continue
        if before_record is not None:
            before_record(record)
        stored = analysis_store.get(expected)
        if stored is None:
            result = analyzer.analyze(record.question)
            if result.analysis_id != expected:
                raise PartitionEvaluationError("analyzer returned a different analysis_id")
            stored = analysis_store.save(result)
            del result
            stats.analyses_run += 1
        else:
            stats.analyses_reused += 1
        data = stored.result
        del stored
        if data.get("analysis_id") != expected:
            raise PartitionEvaluationError("stored analysis has a different analysis_id")
        evaluation = build_partition_evaluation(run_id, record, data)
        if check_record is not None:
            check_record(record, data, evaluation)
        del data
        ledger.save_record(evaluation)
        stats.evaluated += 1
        stats.count(evaluation)
        if after_commit is not None:
            after_commit()
        now = clock()
        recent.append(now)
        stats.wall_seconds = now - start
        if stats.evaluated % every == 0 or position == total:
            progress(_progress_line(position, total, stats, recent, resources))
    stats.wall_seconds = clock() - start
    return stats


def _progress_line(
    position: int,
    total: int,
    stats: PartitionRunStats,
    recent: deque[float],
    resources: Callable[[], str] | None,
) -> str:
    overall = stats.evaluated / stats.wall_seconds * 60 if stats.wall_seconds > 0 else 0.0
    span = recent[-1] - recent[0]
    recent_rate = (len(recent) - 1) / span * 60 if span > 0 else 0.0
    remaining = total - position
    eta = remaining / recent_rate if recent_rate > 0 else float("nan")
    extra = f" {resources()}" if resources is not None else ""
    return (
        f"[{position}/{total}] remaining={remaining} new={stats.evaluated} "
        f"skipped={stats.skipped} complete={stats.complete} cant_tell={stats.cant_tell} "
        f"correct={stats.correct} ambiguous={stats.ambiguous} incorrect={stats.incorrect} "
        f"recent={recent_rate:.1f}/min overall={overall:.1f}/min eta={eta:.1f}min{extra}"
    )


# --- pilot-prefix reproducibility -----------------------------------------------------------


def first_difference(a: Any, b: Any, path: str = "") -> str | None:
    """Dotted path of the first difference (type-strict); never the values themselves."""
    if type(a) is not type(b):
        return path or "<root>"
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key}".lstrip(".")
            found = first_difference(a[key], b[key], f"{path}.{key}")
            if found is not None:
                return found.lstrip(".")
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}[len]".lstrip(".")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            found = first_difference(x, y, f"{path}[{i}]")
            if found is not None:
                return found.lstrip(".")
        return None
    return None if a == b else (path or "<root>").lstrip(".")


def compare_pilot_record(
    new_result: Mapping[str, Any],
    old_result: Mapping[str, Any] | None,
    evaluation: PartitionEvaluation,
    policy_record: Mapping[str, Any] | None,
) -> list[str]:
    """Scientific differences between a new training analysis and the pilot's.

    Timing fields are removed from both (``storage.TIMING_FIELDS``); every other field,
    including token IDs, sample texts, NLI probabilities and clusters, must be exactly
    equal. The tri-state output must equal the stored correctness-policy artifact.
    Returns field paths only, never content.
    """
    from secondlook.storage import comparison_payload

    problems: list[str] = []
    if old_result is None:
        return ["pilot analysis with the expected analysis_id is missing"]
    if new_result.get("analysis_id") != old_result.get("analysis_id"):
        problems.append("analysis_id")
    difference = first_difference(
        comparison_payload(dict(new_result)), comparison_payload(dict(old_result))
    )
    if difference is not None:
        problems.append(f"analysis.{difference}")
    if evaluation.analysis_status == CANT_TELL:
        if policy_record is not None:
            problems.append("policy artifact has a record for a cant_tell analysis")
        return problems
    if policy_record is None:
        return [*problems, "policy artifact record is missing"]
    checks = {
        "question_id": policy_record.get("question_id") == evaluation.question_id,
        "policy_label": policy_record.get("policy_label") == evaluation.correctness_label,
        "binary_target": policy_record.get("binary_target") == evaluation.binary_target,
        "assessment": policy_record.get("assessment") == evaluation.assessment,
    }
    problems += [f"policy.{name}" for name, ok in checks.items() if not ok]
    return problems


# --- statistics -----------------------------------------------------------------------------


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
        "p99": quantile(0.99),
        "max": ordered[-1],
    }


def _key(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _numeric(value: Any) -> float | None:
    return None if value is None else float(value)


def summarize_partition(
    evaluations: Sequence[PartitionEvaluation], answer_types: Mapping[str, str | None]
) -> dict[str, Any]:
    """Aggregate statistics only: no IDs, questions, aliases or answers."""
    complete = [e for e in evaluations if e.analysis_status == COMPLETE]
    cant_tell = [e for e in evaluations if e.analysis_status == CANT_TELL]
    groups = {
        "all_determinate": [e for e in complete if e.binary_target is not None],
        "correct": [e for e in complete if e.correctness_label == CORRECT],
        "incorrect": [e for e in complete if e.correctness_label == INCORRECT],
        "ambiguous": [e for e in complete if e.correctness_label == AMBIGUOUS],
    }
    determinate = groups["all_determinate"]

    def values(rows: Iterable[PartitionEvaluation], name: str) -> list[float]:
        return [v for e in rows if (v := _numeric(e.field_map[name])) is not None]

    def distribution(rows: Iterable[PartitionEvaluation], name: str) -> dict[str, int]:
        return dict(sorted(Counter(_key(e.field_map[name]) for e in rows).items()))

    def by_label(name: str) -> dict[str, dict[str, int]]:
        return {
            label: distribution(groups[label], name)
            for label in ("correct", "ambiguous", "incorrect")
        } | {"cant_tell": distribution(cant_tell, name)}

    aurocs = {}
    for name, direction in AUROC_FEATURES.items():
        pairs = [
            (direction * v, e.binary_target == 1)
            for e in determinate
            if (v := _numeric(e.field_map[name])) is not None
        ]
        aurocs[name] = {
            "direction": "higher_is_riskier" if direction > 0 else "lower_is_riskier",
            "n_correct": sum(1 for _, p in pairs if not p),
            "n_incorrect": sum(1 for _, p in pairs if p),
            "n_excluded_ambiguous": len(groups["ambiguous"]),
            "n_excluded_cant_tell": len(cant_tell),
            "auroc_incorrect_positive": tie_aware_auroc(
                [s for s, _ in pairs], [p for _, p in pairs]
            ),
        }
    answer_type_counts: dict[str, Counter[str]] = {}
    for e in evaluations:
        label = e.correctness_label or CANT_TELL
        answer_type = str(answer_types.get(e.question_id))
        answer_type_counts.setdefault(answer_type, Counter())[label] += 1
    n_correct, n_incorrect = len(groups["correct"]), len(groups["incorrect"])
    ordered = sorted(evaluations, key=lambda e: e.ordinal)
    totals = [v for e in ordered if (v := _numeric(e.field_map["total_seconds"])) is not None]
    return {
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "correctness_policy_version": POLICY_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "counts": {
            "records": len(evaluations),
            "complete": len(complete),
            "cant_tell": len(cant_tell),
            "correct": n_correct,
            "ambiguous": len(groups["ambiguous"]),
            "incorrect": n_incorrect,
            "determinate": len(determinate),
        },
        "ambiguity_rate_of_complete": (
            len(groups["ambiguous"]) / len(complete) if complete else None
        ),
        "determinate_exact_accuracy": (
            n_correct / (n_correct + n_incorrect) if n_correct + n_incorrect else None
        ),
        "cant_tell_by_reason": dict(
            sorted(Counter(str(e.failure_reason_code) for e in cant_tell).items())
        ),
        "cant_tell_by_stage": dict(sorted(Counter(str(e.failed_stage) for e in cant_tell).items())),
        "primary_truncated_by_label": by_label("primary_is_truncated"),
        "truncated_sample_count_by_label": by_label("truncated_sample_count"),
        "cluster_count_by_label": by_label("cluster_count"),
        "dominant_cluster_share_by_label": by_label("dominant_cluster_share"),
        "primary_relationship_by_label": by_label("primary_relationship"),
        "answer_type_by_label": {
            k: dict(sorted(v.items())) for k, v in sorted(answer_type_counts.items())
        },
        "feature_summaries": {
            name: {group: describe(values(rows, name)) for group, rows in groups.items()}
            for name in NUMERIC_SUMMARY_FIELDS
        },
        "single_feature_auroc_determinate": aurocs,
        "timing_seconds": {name: describe(values(evaluations, name)) for name in TIMING_FIELDS},
        "warm_up_total_seconds": {
            "first_100_median": float(statistics.median(totals[:100])) if totals else None,
            "remaining_median": (
                float(statistics.median(totals[100:])) if len(totals) > 100 else None
            ),
        },
    }


# --- audit queue ----------------------------------------------------------------------------

AUDIT_STRATA: Final[Mapping[str, Callable[[PartitionEvaluation], bool]]] = {
    "ambiguous": lambda e: e.correctness_label == AMBIGUOUS,
    "cant_tell": lambda e: e.analysis_status == CANT_TELL,
    "correct_low_agreement": lambda e: (
        e.correctness_label == CORRECT
        and e.field_map["dominant_cluster_share"] is not None
        and e.field_map["dominant_cluster_share"] <= 0.4
    ),
    "incorrect_full_agreement": lambda e: (
        e.correctness_label == INCORRECT
        and e.field_map["dominant_cluster_share"] == 1.0
        and e.field_map["primary_matches_largest_cluster"] is True
    ),
    "truncated": lambda e: (
        e.field_map["primary_is_truncated"] is True
        or (e.field_map["truncated_sample_count"] or 0) > 0
    ),
    "high_semantic_disagreement": lambda e: (e.field_map["cluster_count"] or 0) >= 4,
}


def audit_queue(
    evaluations: Sequence[PartitionEvaluation],
    inputs: Mapping[str, PartitionInput],
    run_id: str,
    per_stratum: int = 20,
) -> list[dict[str, Any]]:
    """Deterministic bounded audit sample: at most ``per_stratum`` hash-ranked per stratum.

    Contains dataset text; written only to ignored files. Strata may overlap.
    """
    entries: dict[int, list[str]] = {}
    for stratum, member in AUDIT_STRATA.items():
        pool = sorted(
            (e for e in evaluations if member(e)),
            key=lambda e: sha256_text(f"{AUDIT_QUEUE_VERSION}|{run_id}|{stratum}|{e.question_id}"),
        )
        for e in pool[:per_stratum]:
            entries.setdefault(e.ordinal, []).append(stratum)
    by_ordinal = {e.ordinal: e for e in evaluations}
    queue = []
    for ordinal in sorted(entries):
        e = by_ordinal[ordinal]
        record = inputs[e.question_id]
        f = e.field_map
        queue.append(
            {
                "audit_queue_version": AUDIT_QUEUE_VERSION,
                "strata": entries[ordinal],
                "ordinal": ordinal,
                "question_id": e.question_id,
                "question": record.question,
                "usable_aliases": list(record.usable_aliases),
                "primary_answer_text": e.primary_answer_text,
                "analysis_status": e.analysis_status,
                "failure_reason_code": e.failure_reason_code,
                "correctness_label": e.correctness_label,
                "dominant_cluster_share": f["dominant_cluster_share"],
                "cluster_count": f["cluster_count"],
                "mean_nll": f["mean_nll"],
                "primary_is_truncated": f["primary_is_truncated"],
                "truncated_sample_count": f["truncated_sample_count"],
                "manual_label": None,
            }
        )
    return queue


def audit_counts(queue: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata: Counter[str] = Counter(s for entry in queue for s in entry["strata"])
    return {"entries": len(queue), "by_stratum": dict(sorted(strata.items()))}


# --- single-runner lock ---------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    import psutil  # type: ignore[import-untyped]

    return bool(psutil.pid_exists(pid))


@dataclass
class RunLock:
    """An exclusive lock file with process metadata. Never kills or signals a process.

    An existing lock whose process is alive is always refused. A lock whose process no
    longer exists is stale: it is refused too unless ``clear_stale`` is given, and then
    only if it was written on this host.
    """

    path: Path
    pid_alive: Callable[[int], bool] = field(default=_pid_alive)
    held: bool = False

    def acquire(self, metadata: Mapping[str, Any], *, clear_stale: bool = False) -> None:
        import platform

        content = canonical_json(
            {
                "lock_schema_version": LOCK_SCHEMA_VERSION,
                "pid": os.getpid(),
                "host": platform.node(),
                "created_at": datetime.now(UTC).isoformat(),
                **dict(metadata),
            }
        ).encode("utf-8")
        if self.path.exists():
            existing = self.read()
            pid = existing.get("pid")
            if not isinstance(pid, int) or self.pid_alive(pid):
                raise PartitionEvaluationError(
                    f"lock held by live process {pid}; another runner is active"
                )
            if not clear_stale:
                raise PartitionEvaluationError(
                    f"stale lock from process {pid} (not running); inspect the stores, then "
                    "rerun with --clear-stale-lock"
                )
            if existing.get("host") != platform.node():
                raise PartitionEvaluationError("stale lock was written on another host")
            self.path.unlink()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise PartitionEvaluationError("another runner acquired the lock") from error
        try:
            os.write(handle, content)
            os.fsync(handle)
        finally:
            os.close(handle)
        self.held = True

    def read(self) -> dict[str, Any]:
        try:
            value: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value

    def release(self) -> None:
        if self.held:
            if self.read().get("pid") == os.getpid():
                self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self) -> RunLock:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
