"""Frozen v1 experiment configuration and TriviaQA partitions (``docs/DECISIONS.md`` D36).

Partitions ``triviaqa_partitions_v1`` (algorithm ``sha256_ranked_triviaqa_partitions_v1``,
seed ``secondlook-triviaqa-partitions-v1``), built only from verified local files:

- **training/development:** the existing 500-record pilot first, in pilot order, then the
  first 7,500 non-pilot source-train records in ranking order (8,000 in total);
- **calibration:** the next 4,000 records in the same ranking;
- **reserve:** every remaining usable source-train record (count and digests only; its
  content is never written);
- **final test:** every usable source-validation record, in source order, never ranked,
  subsampled or inspected through a model;
- **source test:** excluded, because it has no answer aliases. It is never read here.

The ranking is the SHA-256 of the canonical JSON object of the algorithm version, seed,
dataset revision, configuration, source split and question ID, ascending, then question
ID. Question text, aliases, answer type, row position, ``hash()`` and random generators
never affect it.

This module imports no torch, transformers or model code. Full records hold TriviaQA
text of uncertain copyright status (D30) and are written only to git-ignored files; the
tracked manifest holds counts, digests, hashes and provenance only.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any, Final

from secondlook.datasets import triviaqa as tq
from secondlook.matching import MATCHING_RULE_VERSION

__all__ = [
    "CALIBRATION",
    "EXPERIMENT_CONTRACT_VERSION",
    "FINAL_TEST",
    "PARTITION_ALGORITHM",
    "PARTITION_SEED",
    "PARTITION_VERSION",
    "RESERVE",
    "TRAINING",
    "ExperimentPartitions",
    "PartitionConfig",
    "PartitionError",
    "PartitionOutputs",
    "PartitionRecord",
    "PartitionSummary",
    "build_partitions",
    "construct_partitions",
    "frozen_experiment_config",
    "question_key",
    "verify_partitions",
    "write_partition_outputs",
]

PARTITION_VERSION: Final = "triviaqa_partitions_v1"
PARTITION_ALGORITHM: Final = "sha256_ranked_triviaqa_partitions_v1"
PARTITION_SEED: Final = "secondlook-triviaqa-partitions-v1"
PARTITION_RECORD_SCHEMA_VERSION: Final = "secondlook.triviaqa_partition_record.v1"
PARTITION_MANIFEST_SCHEMA_VERSION: Final = "secondlook.triviaqa_partition_manifest.v1"
QUESTION_KEY_VERSION: Final = "nfkc_casefold_whitespace_v1"
EXPERIMENT_CONTRACT_VERSION: Final = "secondlook_experiment_v1"

TRAINING: Final = "training"
CALIBRATION: Final = "calibration"
FINAL_TEST: Final = "final_test"
RESERVE: Final = "reserve"
WRITTEN_PARTITIONS: Final = (TRAINING, CALIBRATION, FINAL_TEST)
ALL_PARTITIONS: Final = (TRAINING, CALIBRATION, RESERVE, FINAL_TEST)

ORIGIN_PILOT: Final = "pilot"
ORIGIN_RANKED: Final = "ranked"
ORIGIN_SOURCE_ORDER: Final = "source_order"

DEFAULT_PARTITION_MANIFEST: Final = PurePosixPath("data/manifests/triviaqa_partitions_v1.json")
PARTITION_DIRECTORY: Final = "partitions_v1"

PINNED_REVISION: Final = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
PILOT_ORDERED_SHA256: Final = "6553cf7f893a614fea9556e77e7b4a976588e2443481f44129896f0c3f859b43"
PILOT_MEMBERSHIP_SHA256: Final = "32a66bebc5c9103e416be407202d8c8e5b021bd1f12771a22f131838c352f4df"


class PartitionError(Exception):
    """A partition input, invariant or output check failed. Nothing is written."""


def question_key(text: str) -> str:
    """Conservative question key ``nfkc_casefold_whitespace_v1`` (D30).

    NFKC, casefold and whitespace collapse only: punctuation and articles are kept. The
    D29 answer normalizer is never used for questions.
    """
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _normalized_bytes(data: bytes) -> bytes:
    # A checkout with core.autocrlf may turn a tracked file's LF into CRLF.
    return data.replace(b"\r\n", b"\n")


def jsonl_lines(data: bytes) -> list[str]:
    """Split JSONL on ``\\n`` only.

    Canonical JSON keeps non-ASCII text unescaped, so a question may contain U+2028,
    U+0085 or other characters that ``str.splitlines`` treats as line breaks.
    """
    text = data.decode("utf-8")
    if not text:
        return []
    if not text.endswith("\n"):
        raise PartitionError("JSONL must end with a newline")
    return text[:-1].split("\n")


def tracked_file_sha256(path: Path) -> str:
    """SHA-256 of a tracked text file with CRLF folded to LF."""
    return hashlib.sha256(_normalized_bytes(path.read_bytes())).hexdigest()


# --- frozen experiment configuration ----------------------------------------------------------


def frozen_experiment_config() -> dict[str, Any]:
    """``secondlook_experiment_v1``: the configuration frozen for training/calibration runs.

    Values are written out here, not imported, so that this module loads no model code. A
    test checks every value against the live defaults of the analysis components.
    """
    return {
        "experiment_contract_version": EXPERIMENT_CONTRACT_VERSION,
        "analysis_pipeline_version": "analysis_pipeline_v1",
        "primary_generation": {
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "dtype": "bfloat16",
            "prompt_version": "concise_short_answer_v1",
            "decoding": "greedy",
            "max_new_tokens": 32,
            "num_alternatives": 5,
        },
        "sampling": {
            "num_samples": 5,
            "seed": 0,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "repetition_penalty": 1.1,
            "max_new_tokens": 32,
        },
        "token_statistics": {
            "probability_source": "raw logits",
            "entropy": "full model vocabulary, natural log",
            "numerical_diagnostic": "vocab_tail_probability_mass",
            "next_token_alternatives": 5,
        },
        "nli": {
            "model_id": "cross-encoder/nli-deberta-v3-small",
            "revision": "fa2804872c3b4bd748f38c0185cc85775361e735",
            "dtype": "float32",
            "equivalence_rule_version": "bidirectional_argmax_entailment_v1",
            "clustering_algorithm_version": "ordered_complete_link_first_fit_v1",
        },
        "correctness": {
            "policy_version": "exact_with_forward_containment_ambiguity_v1",
            "matching_rule_version": MATCHING_RULE_VERSION,
            "positive_class": "incorrect",
            "ambiguous": "excluded from binary training targets, calibration and metrics",
        },
        "features": {
            "candidate_inputs": [
                "mean_nll",
                "negative_logprob_p10",
                "mean_token_entropy",
                "answer_token_count",
                "sample_semantic_entropy",
                "dominant_cluster_share_or_semantic_disagreement",
                "cluster_count",
            ],
            "constraint": (
                "dominant_cluster_share and its inverse semantic_disagreement "
                "(1 - dominant_cluster_share) are never both used in one linear model"
            ),
            "diagnostic_or_baseline_only": ["minimum_selected_probability"],
            "operational_flags": ["primary_is_truncated", "truncated_sample_count"],
            "numerical_diagnostics": ["vocab_tail_probability_mass"],
            "deferred": {
                "entity_surprisal": (
                    "deferred from secondlook_experiment_v1: no validated reference-free "
                    "entity-span extractor exists; using reference aliases to find spans "
                    "would leak label information; an unvalidated NER model would change "
                    "the model and resource contract"
                )
            },
            "final_subset_selected": False,
        },
        "not_frozen_here": [
            "final feature subset",
            "combiner regularization strength",
            "calibration fit",
            "state thresholds",
        ],
        "final_test_rule": (
            "final-test inference and evaluation only after the combiner, calibrator and "
            "thresholds are frozen"
        ),
    }


# --- configuration and records ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PartitionConfig:
    """Partition identity, sizes and the expected pilot. Defaults are the v1 values."""

    partition_version: str = PARTITION_VERSION
    algorithm_version: str = PARTITION_ALGORITHM
    seed: str = PARTITION_SEED
    training_count: int = 8_000
    calibration_count: int = 4_000
    expected_revision: str | None = PINNED_REVISION
    expected_final_test_count: int | None = 11_313
    expected_reserve_count: int | None = 75_622
    pilot: tq.PilotSelectionConfig = field(default_factory=tq.PilotSelectionConfig)
    expected_pilot_ordered_sha256: str | None = PILOT_ORDERED_SHA256
    expected_pilot_membership_sha256: str | None = PILOT_MEMBERSHIP_SHA256

    def __post_init__(self) -> None:
        if self.partition_version != PARTITION_VERSION:
            raise PartitionError(f"unknown partition version {self.partition_version!r}")
        if self.algorithm_version != PARTITION_ALGORITHM:
            raise PartitionError(f"unknown partition algorithm {self.algorithm_version!r}")
        if not isinstance(self.seed, str) or not self.seed or self.seed != self.seed.strip():
            raise PartitionError("seed must be a non-blank string without outer whitespace")
        for name in ("training_count", "calibration_count"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise PartitionError(f"{name} must be a positive integer")
        if self.training_count <= self.pilot.requested_count:
            raise PartitionError("training must be larger than the pilot it contains")
        if not isinstance(self.pilot, tq.PilotSelectionConfig):
            raise PartitionError("pilot must be a PilotSelectionConfig")

    @property
    def training_additions(self) -> int:
        return self.training_count - self.pilot.requested_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition_version": self.partition_version,
            "algorithm_version": self.algorithm_version,
            "seed": self.seed,
            "training_count": self.training_count,
            "training_pilot_count": self.pilot.requested_count,
            "training_ranked_additions": self.training_additions,
            "calibration_count": self.calibration_count,
            "pilot_selection": self.pilot.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PartitionRecord:
    """One record of a written partition. Holds TriviaQA text; ignored files only."""

    partition: str
    partition_ordinal: int
    origin: str
    ranking_digest: str | None
    pilot_rank: int | None
    example: tq.TriviaQAExample

    def __post_init__(self) -> None:
        if self.partition not in WRITTEN_PARTITIONS:
            raise PartitionError(f"unknown written partition {self.partition!r}")
        if type(self.partition_ordinal) is not int or self.partition_ordinal < 0:
            raise PartitionError("partition_ordinal must be a non-negative integer")
        expected_split = "validation" if self.partition == FINAL_TEST else "train"
        if self.example.source_split != expected_split:
            raise PartitionError(f"{self.partition} records must come from source {expected_split}")
        valid = {
            (TRAINING, ORIGIN_PILOT): (False, True),
            (TRAINING, ORIGIN_RANKED): (True, False),
            (CALIBRATION, ORIGIN_RANKED): (True, False),
            (FINAL_TEST, ORIGIN_SOURCE_ORDER): (False, False),
        }.get((self.partition, self.origin))
        if valid is None or valid != (self.ranking_digest is not None, self.pilot_rank is not None):
            raise PartitionError("record origin, ranking digest and pilot rank are inconsistent")

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_schema_version": PARTITION_RECORD_SCHEMA_VERSION,
            "partition_version": PARTITION_VERSION,
            "partition": self.partition,
            "partition_ordinal": self.partition_ordinal,
            "origin": self.origin,
            "ranking_digest": self.ranking_digest,
            "pilot_rank": self.pilot_rank,
            "adapter_version": tq.ADAPTER_VERSION,
            "example": self.example.to_dict(),
        }


def _alias_totals(examples: Iterable[tq.TriviaQAExample]) -> dict[str, Any]:
    examples = list(examples)
    dropped: Counter[str] = Counter(d.reason for e in examples for d in e.dropped_aliases)
    return {
        "valid_alias_count": sum(len(e.usable_aliases) for e in examples),
        "dropped_alias_count": sum(dropped.values()),
        "dropped_aliases_by_reason": {r: dropped.get(r, 0) for r in sorted(tq.DropReason.ALL)},
        "records_with_dropped_aliases": sum(1 for e in examples if e.dropped_aliases),
    }


@dataclass(frozen=True, slots=True)
class PartitionSummary:
    """Aggregate identity of one partition: no IDs, questions or aliases."""

    name: str
    source_split: str
    count: int
    ordered_question_ids_sha256: str
    membership_sha256: str
    selection: str
    alias_sanitation: tuple[tuple[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_split": self.source_split,
            "count": self.count,
            "ordered_question_ids_sha256": self.ordered_question_ids_sha256,
            "membership_sha256": self.membership_sha256,
            "selection": self.selection,
            "alias_sanitation": dict(self.alias_sanitation),
        }


SELECTION_RULES: Final[Mapping[str, str]] = {
    TRAINING: "the pilot records in pilot order, then the first ranked non-pilot "
    "source-train records in ranking order",
    CALIBRATION: "the next ranked non-pilot source-train records after the training additions",
    RESERVE: "every remaining usable source-train record, in ranking order; content not written",
    FINAL_TEST: "every usable source-validation record in source order; not ranked or sampled",
}


def _summary(name: str, split: str, examples: Sequence[tq.TriviaQAExample]) -> PartitionSummary:
    ids = [e.question_id for e in examples]
    return PartitionSummary(
        name=name,
        source_split=split,
        count=len(ids),
        ordered_question_ids_sha256=tq.question_ids_sha256(ids),
        membership_sha256=tq.question_ids_sha256(sorted(ids)),
        selection=SELECTION_RULES[name],
        alias_sanitation=tuple(_alias_totals(examples).items()),
    )


@dataclass(frozen=True, slots=True)
class ExperimentPartitions:
    config: PartitionConfig
    train_report: tq.TriviaQALoadReport
    validation_report: tq.TriviaQALoadReport
    records: tuple[tuple[str, tuple[PartitionRecord, ...]], ...]
    reserve_question_ids: tuple[str, ...]
    summaries: tuple[tuple[str, PartitionSummary], ...]
    overlap_audit: tuple[tuple[str, Any], ...]

    def partition(self, name: str) -> tuple[PartitionRecord, ...]:
        return dict(self.records)[name]

    def summary(self, name: str) -> PartitionSummary:
        return dict(self.summaries)[name]


# --- construction -------------------------------------------------------------------------------


def _overlap_audit(examples: Mapping[str, Sequence[tq.TriviaQAExample]]) -> dict[str, Any]:
    keys: dict[str, Callable[[tq.TriviaQAExample], str]] = {
        "question_id": lambda e: e.question_id,
        "exact_question": lambda e: e.question,
        "normalized_question": lambda e: question_key(e.question),
    }
    audit: dict[str, Any] = {"question_key_version": QUESTION_KEY_VERSION}
    for kind, key in keys.items():
        sets = {name: [key(e) for e in rows] for name, rows in examples.items()}
        audit[f"within_partition_duplicate_{kind}"] = {
            name: len(values) - len(set(values)) for name, values in sets.items()
        }
        audit[f"cross_partition_{kind}_overlap"] = {
            f"{a}|{b}": len(set(sets[a]) & set(sets[b])) for a, b in combinations(sets, 2)
        }
    return audit


def construct_partitions(
    train: tq.TriviaQASplit,
    validation: tq.TriviaQASplit,
    pilot_question_ids: Sequence[str],
    config: PartitionConfig | None = None,
) -> ExperimentPartitions:
    """Build and validate all partitions in memory. Raises ``PartitionError`` on any failure."""
    config = config or PartitionConfig()
    tsrc, vsrc = train.report.source, validation.report.source
    if tsrc.split != "train" or vsrc.split != "validation":
        raise PartitionError("expected the source train and source validation splits")
    if (tsrc.revision, tsrc.configuration) != (vsrc.revision, vsrc.configuration):
        raise PartitionError("train and validation come from different revisions")
    if config.expected_revision is not None and tsrc.revision != config.expected_revision:
        raise PartitionError("source revision differs from the pinned revision")
    by_id = {e.question_id: e for e in train.examples}
    pilot = list(pilot_question_ids)
    if (
        len(pilot) != config.pilot.requested_count
        or len(set(pilot)) != len(pilot)
        or any(qid not in by_id for qid in pilot)
    ):
        raise PartitionError("pilot IDs must be unique usable source-train records of pilot size")
    pilot_set = set(pilot)
    ranked = sorted(
        (
            tq.ranking_digest(
                algorithm_version=config.algorithm_version,
                seed=config.seed,
                dataset_revision=tsrc.revision,
                configuration=tsrc.configuration,
                source_split="train",
                question_id=e.question_id,
            ),
            e.question_id,
        )
        for e in train.examples
        if e.question_id not in pilot_set
    )
    additions, calibration_count = config.training_additions, config.calibration_count
    if len(ranked) < additions + calibration_count:
        raise PartitionError(
            f"only {len(ranked)} non-pilot records; {additions + calibration_count} needed"
        )
    training = [
        PartitionRecord(TRAINING, i, ORIGIN_PILOT, None, i, by_id[qid])
        for i, qid in enumerate(pilot)
    ]
    training += [
        PartitionRecord(TRAINING, len(pilot) + i, ORIGIN_RANKED, digest, None, by_id[qid])
        for i, (digest, qid) in enumerate(ranked[:additions])
    ]
    calibration = [
        PartitionRecord(CALIBRATION, i, ORIGIN_RANKED, digest, None, by_id[qid])
        for i, (digest, qid) in enumerate(ranked[additions : additions + calibration_count])
    ]
    reserve_ids = tuple(qid for _, qid in ranked[additions + calibration_count :])
    final_test = [
        PartitionRecord(FINAL_TEST, i, ORIGIN_SOURCE_ORDER, None, None, e)
        for i, e in enumerate(validation.examples)
    ]
    examples = {
        TRAINING: [r.example for r in training],
        CALIBRATION: [r.example for r in calibration],
        RESERVE: [by_id[qid] for qid in reserve_ids],
        FINAL_TEST: [r.example for r in final_test],
    }
    audit = _overlap_audit(examples)
    train_ids = {e.question_id for e in train.examples}
    union = set().union(
        *({e.question_id for e in examples[n]} for n in (TRAINING, CALIBRATION, RESERVE))
    )
    checks = {
        "training_count_exact": len(training) == config.training_count,
        "calibration_count_exact": len(calibration) == calibration_count,
        "final_test_count_expected": config.expected_final_test_count is None
        or len(final_test) == config.expected_final_test_count,
        "reserve_count_expected": config.expected_reserve_count is None
        or len(reserve_ids) == config.expected_reserve_count,
        "training_begins_with_pilot_in_order": [
            r.example.question_id for r in training[: len(pilot)]
        ]
        == pilot,
        "pilot_only_in_training": all(
            not pilot_set & {e.question_id for e in examples[n]}
            for n in (CALIBRATION, RESERVE, FINAL_TEST)
        ),
        "train_partitions_union_equals_usable_source_train": union == train_ids
        and sum(len(examples[n]) for n in (TRAINING, CALIBRATION, RESERVE)) == len(train_ids),
        "final_test_equals_usable_source_validation": [e.question_id for e in examples[FINAL_TEST]]
        == [e.question_id for e in validation.examples],
        "training_calibration_reserve_from_source_train": all(
            e.source_split == "train" for n in (TRAINING, CALIBRATION, RESERVE) for e in examples[n]
        ),
        "final_test_from_source_validation": all(
            e.source_split == "validation" for e in examples[FINAL_TEST]
        ),
        "no_source_test_records": not any(
            e.source_split == "test" for rows in examples.values() for e in rows
        ),
        "every_record_has_a_usable_alias": all(
            e.usable_aliases for rows in examples.values() for e in rows
        ),
        "no_within_partition_duplicates": all(
            not any(audit[f"within_partition_duplicate_{k}"].values())
            for k in ("question_id", "exact_question", "normalized_question")
        ),
        "no_cross_partition_overlap": all(
            not any(audit[f"cross_partition_{k}_overlap"].values())
            for k in ("question_id", "exact_question", "normalized_question")
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise PartitionError("partition checks failed: " + ", ".join(failed))
    audit["checks"] = checks
    splits = {TRAINING: "train", CALIBRATION: "train", RESERVE: "train", FINAL_TEST: "validation"}
    return ExperimentPartitions(
        config=config,
        train_report=train.report,
        validation_report=validation.report,
        records=(
            (TRAINING, tuple(training)),
            (CALIBRATION, tuple(calibration)),
            (FINAL_TEST, tuple(final_test)),
        ),
        reserve_question_ids=reserve_ids,
        summaries=tuple((n, _summary(n, splits[n], examples[n])) for n in ALL_PARTITIONS),
        overlap_audit=tuple(audit.items()),
    )


# --- pilot input --------------------------------------------------------------------------------


def load_verified_pilot_ids(
    project_root: Path, train: tq.TriviaQASplit, config: PartitionConfig
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Pilot IDs in pilot order, after checking manifest, JSONL, content and recomputation."""
    manifest_path = project_root / tq.DEFAULT_PILOT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    local = manifest["local_output"]
    data = (project_root / local["relative_path"]).read_bytes()
    if len(data) != local["size_bytes"] or hashlib.sha256(data).hexdigest() != local["sha256"]:
        raise PartitionError("pilot JSONL does not match the pilot manifest")
    lines = [json.loads(line) for line in jsonl_lines(data)]
    ids = tuple(line["example"]["question_id"] for line in lines)
    by_id = {e.question_id: e for e in train.examples}
    if any(line["example"] != by_id[line["example"]["question_id"]].to_dict() for line in lines):
        raise PartitionError("pilot JSONL content differs from the verified source train records")
    recomputed = tq.select_pilot(train, config.pilot).selection
    ordered, membership = tq.question_ids_sha256(ids), tq.question_ids_sha256(sorted(ids))
    if (
        ids != recomputed.selected_question_ids
        or manifest["source_split"] != "train"
        or len(ids) != config.pilot.requested_count
        or manifest["selected_count"] != len(ids)
        or (manifest["ordered_question_ids_sha256"], manifest["membership_sha256"])
        != (ordered, membership)
        or (config.expected_pilot_ordered_sha256 not in (None, ordered))
        or (config.expected_pilot_membership_sha256 not in (None, membership))
    ):
        raise PartitionError(
            "pilot identity differs from its manifest, recomputation or expectation"
        )
    info = {
        "pilot_manifest_sha256": tracked_file_sha256(manifest_path),
        "pilot_count": len(ids),
        "pilot_ordered_question_ids_sha256": ordered,
        "pilot_membership_sha256": membership,
        "pilot_selection_algorithm_version": manifest["selection_algorithm_version"],
        "pilot_selection_seed": manifest["selection_seed"],
    }
    return ids, info


# --- outputs --------------------------------------------------------------------------------------


def partition_relative_path(revision: str, name: str) -> str:
    return str(tq.PROCESSED_ROOT / revision / PARTITION_DIRECTORY / f"{name}.jsonl")


def partition_jsonl_bytes(records: Sequence[PartitionRecord]) -> bytes:
    return "".join(tq.canonical_json(r.to_dict()) + "\n" for r in records).encode("utf-8")


def manifest_dict(
    partitions: ExperimentPartitions,
    outputs: Mapping[str, bytes],
    source_manifest_sha256: str,
    pilot_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Tracked aggregate manifest: no question ID, question, alias, answer value or path."""
    tsrc = partitions.train_report.source
    revision = tsrc.revision
    per_partition: dict[str, Any] = {}
    for name in ALL_PARTITIONS:
        entry = partitions.summary(name).to_dict()
        if name in outputs:
            entry["local_output"] = {
                "relative_path": partition_relative_path(revision, name),
                "size_bytes": len(outputs[name]),
                "sha256": hashlib.sha256(outputs[name]).hexdigest(),
                "git_ignored": True,
            }
        else:
            entry["local_output"] = None
        per_partition[name] = entry

    def report(r: tq.TriviaQALoadReport) -> dict[str, Any]:
        data = r.to_dict()
        data.pop("source")
        return data

    return {
        "partition_manifest_schema_version": PARTITION_MANIFEST_SCHEMA_VERSION,
        "experiment_contract_version": EXPERIMENT_CONTRACT_VERSION,
        "experiment_config": frozen_experiment_config(),
        "partition_config": partitions.config.to_dict(),
        "adapter_version": tq.ADAPTER_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "dataset_name": tsrc.dataset_name,
        "source_repository": tsrc.repository,
        "source_revision": revision,
        "configuration": tsrc.configuration,
        "source_manifest_sha256": source_manifest_sha256,
        "source_manifest_hash_rule": "SHA-256 of the tracked file with CRLF folded to LF",
        "source_files": {
            r.source.split: {"sha256": r.source.sha256, "size_bytes": r.source.size_bytes}
            for r in (partitions.train_report, partitions.validation_report)
        },
        "source_load_reports": {
            "train": report(partitions.train_report),
            "validation": report(partitions.validation_report),
        },
        "pilot": dict(pilot_info),
        "counts": {name: partitions.summary(name).count for name in ALL_PARTITIONS},
        "partitions": per_partition,
        "source_test": {
            "included_records": 0,
            "role": tq.SPLIT_ROLES["test"],
            "reason": "the source test split has no answer aliases (D30, D31); it is not read",
        },
        "overlap_audit": dict(partitions.overlap_audit),
        "ranking_rule": (
            "SHA-256 of canonical JSON {algorithm_version, seed, dataset_revision, "
            "configuration, source_split, question_id} (sorted keys, compact, UTF-8); "
            "ascending, then question ID; question text, aliases and row order unused"
        ),
        "digest_rules": {
            "ordered_question_ids_sha256": "SHA-256 of the canonical JSON list of IDs in "
            "partition order",
            "membership_sha256": "SHA-256 of the canonical JSON list of IDs sorted ascending",
        },
        "inference_status": {
            TRAINING: "pilot records analysed (D32); no other training inference yet",
            CALIBRATION: "no inference",
            FINAL_TEST: "no inference; not authorized until combiner, calibrator and "
            "thresholds are frozen",
        },
        "protected_content_tracked": False,
    }


@dataclass(frozen=True, slots=True)
class PartitionOutputs:
    partitions: ExperimentPartitions
    root: Path
    jsonl: tuple[tuple[str, bytes], ...]
    manifest: dict[str, Any]
    manifest_bytes: bytes
    manifest_relative: PurePosixPath

    def paths(self) -> dict[str, Path]:
        revision = self.partitions.train_report.source.revision
        paths = {
            name: self.root / partition_relative_path(revision, name) for name, _ in self.jsonl
        }
        paths["manifest"] = self.root / self.manifest_relative
        return paths


def build_partitions(
    project_root: Path,
    config: PartitionConfig | None = None,
    manifest_relative: PurePosixPath = DEFAULT_PARTITION_MANIFEST,
) -> PartitionOutputs:
    """Load verified train and validation, verify the pilot and render all outputs in memory."""
    config = config or PartitionConfig()
    root = project_root.resolve()
    source_manifest = root / tq.DEFAULT_SOURCE_MANIFEST
    train = tq.load_triviaqa_split(source_manifest, root, "train")
    validation = tq.load_triviaqa_split(source_manifest, root, "validation")
    pilot_ids, pilot_info = load_verified_pilot_ids(root, train, config)
    partitions = construct_partitions(train, validation, pilot_ids, config)
    jsonl = tuple(
        (name, partition_jsonl_bytes(partitions.partition(name))) for name in WRITTEN_PARTITIONS
    )
    manifest = manifest_dict(
        partitions, dict(jsonl), tracked_file_sha256(source_manifest), pilot_info
    )
    tq.assert_no_protected_content(manifest, [*train.examples, *validation.examples])
    return PartitionOutputs(
        partitions, root, jsonl, manifest, tq.manifest_bytes(manifest), manifest_relative
    )


def write_partition_outputs(outputs: PartitionOutputs, *, rebuild: bool = False) -> dict[str, str]:
    """Write the three ignored JSONL files and the tracked manifest atomically.

    Identical existing files are left alone. A different existing file is an error unless
    ``rebuild`` is true. Every target is checked before any file is written.
    """
    paths = outputs.paths()
    targets = [(name, paths[name], data, bytes.__eq__) for name, data in outputs.jsonl]
    targets.append(
        (
            "manifest",
            paths["manifest"],
            outputs.manifest_bytes,
            lambda a, b: _normalized_bytes(a) == b,
        )
    )
    plan: dict[str, str] = {}
    for name, path, data, same in targets:
        if path.exists():
            if same(path.read_bytes(), data):
                plan[name] = "unchanged"
            elif rebuild:
                plan[name] = "rebuilt"
            else:
                raise PartitionError(
                    f"existing {name} differs from the regenerated output; pass --rebuild"
                )
        else:
            plan[name] = "written"
    for name, path, data, _ in targets:
        if plan[name] != "unchanged":
            tq._write_atomic(path, data)
    return plan


def check_jsonl(data: bytes, name: str, summary: Mapping[str, Any]) -> None:
    """A stored partition file must be canonical, ordered and match its manifest entry."""
    if (
        hashlib.sha256(data).hexdigest() != summary["local_output"]["sha256"]
        or len(data) != (summary["local_output"]["size_bytes"])
    ):
        raise PartitionError(f"{name} JSONL hash or size differs from the manifest")
    lines = jsonl_lines(data)
    records = [json.loads(line) for line in lines]
    if any(tq.canonical_json(r) != line for r, line in zip(records, lines, strict=True)):
        raise PartitionError(f"{name} JSONL is not canonical")
    ids = [r["example"]["question_id"] for r in records]
    if (
        len(records) != summary["count"]
        or [r["partition_ordinal"] for r in records] != list(range(len(records)))
        or any(r["partition"] != name for r in records)
        or any(r["example"]["source_split"] != summary["source_split"] for r in records)
        or tq.question_ids_sha256(ids) != summary["ordered_question_ids_sha256"]
        or tq.question_ids_sha256(sorted(ids)) != summary["membership_sha256"]
    ):
        raise PartitionError(f"{name} JSONL count, order, split or digests differ")


def verify_partitions(
    project_root: Path,
    config: PartitionConfig | None = None,
    manifest_relative: PurePosixPath = DEFAULT_PARTITION_MANIFEST,
) -> dict[str, Any]:
    """Regenerate everything from the pinned sources and require identical stored outputs."""
    outputs = build_partitions(project_root, config, manifest_relative)
    paths = outputs.paths()
    stored_manifest = paths["manifest"]
    if not stored_manifest.is_file():
        raise PartitionError("partition manifest is missing")
    if _normalized_bytes(stored_manifest.read_bytes()) != outputs.manifest_bytes:
        raise PartitionError("partition manifest differs from the regenerated manifest")
    for name, expected in outputs.jsonl:
        if not paths[name].is_file():
            raise PartitionError(f"{name} JSONL is missing")
        data = paths[name].read_bytes()
        if data != expected:
            raise PartitionError(f"{name} JSONL differs from the regenerated output")
        check_jsonl(data, name, outputs.manifest["partitions"][name])
    return {
        "verified": True,
        "counts": outputs.manifest["counts"],
        "checks": outputs.manifest["overlap_audit"]["checks"],
        "outputs": {
            name: outputs.manifest["partitions"][name]["local_output"]["sha256"]
            for name in WRITTEN_PARTITIONS
        },
    }
