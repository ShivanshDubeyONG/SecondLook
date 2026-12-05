"""Deterministic semantic clustering of sampled answers (``docs/DECISIONS.md`` D24).

Clusters are built from stored directed NLI scores (``secondlook.nli``); NLI is
never rerun here.

- Equivalence rule ``bidirectional_argmax_entailment_v1`` (provisional
  baseline, not a validated decision rule): A and B are equivalent only if
  A→B and B→A both have argmax label ``entailment``. No probability threshold
  is used; both directional entailment probabilities are kept as evidence for
  later threshold-sensitivity analysis.
- Algorithm ``ordered_complete_link_first_fit_v1``: samples are processed in
  ascending ``sample_index``; each joins the first existing cluster (in
  creation order) whose every member it is equivalent to, otherwise it starts a
  new cluster. Equivalence is not transitive, so this is deterministic for a
  fixed sample order but a different order can give a different partition.
  Sample order is part of the contract.

Semantic features use the stochastic samples only. The greedy primary answer
never joins a cluster and never affects cluster sizes or features; its
relationship to the clusters is diagnostic metadata only.

Clusters show that answers agree in meaning under this rule. They say nothing
about whether those answers are correct.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from secondlook.nli import (
    LABELS,
    AnswerKind,
    DirectedPairScore,
    DirectedScoringResult,
    NLIAnswer,
    expected_pair_order,
)

__all__ = [
    "CLUSTERING_ALGORITHM_VERSION",
    "EQUIVALENCE_RULE_VERSION",
    "PRODUCTION_SAMPLE_COUNT",
    "EquivalenceEvidence",
    "PrimaryClusterRelationship",
    "SemanticCluster",
    "SemanticClusteringError",
    "SemanticClusteringResult",
    "SemanticFeatures",
    "cluster_first_fit",
    "cluster_samples",
    "is_equivalent_v1",
    "semantic_features_from_sizes",
]

EQUIVALENCE_RULE_VERSION = "bidirectional_argmax_entailment_v1"
CLUSTERING_ALGORITHM_VERSION = "ordered_complete_link_first_fit_v1"
PRODUCTION_SAMPLE_COUNT = 5
_ENTROPY_ROUNDING_TOLERANCE = 1e-12
_PROBABILITY_SUM_TOLERANCE = 1e-4


class SemanticClusteringError(ValueError):
    """Clustering input or output is inconsistent; the caller must fail closed."""


# --- records ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EquivalenceEvidence:
    """Both directions for one unordered answer pair, and the v1 decision."""

    first_answer_id: str
    second_answer_id: str
    first_to_second_entailment_probability: float
    second_to_first_entailment_probability: float
    first_to_second_label: str
    second_to_first_label: str
    is_equivalent: bool
    rule_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_answer_id": self.first_answer_id,
            "second_answer_id": self.second_answer_id,
            "first_to_second_entailment_probability": self.first_to_second_entailment_probability,
            "second_to_first_entailment_probability": self.second_to_first_entailment_probability,
            "first_to_second_label": self.first_to_second_label,
            "second_to_first_label": self.second_to_first_label,
            "is_equivalent": self.is_equivalent,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True, slots=True)
class SemanticCluster:
    cluster_index: int
    sample_answer_ids: tuple[str, ...]
    size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_index": self.cluster_index,
            "sample_answer_ids": list(self.sample_answer_ids),
            "size": self.size,
        }


@dataclass(frozen=True, slots=True)
class SemanticFeatures:
    """Sample-only semantic features (EXPERIMENT_CONTRACT.md §4 and §5)."""

    sample_semantic_entropy: float
    dominant_cluster_share: float
    cluster_count: int
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_semantic_entropy": self.sample_semantic_entropy,
            "dominant_cluster_share": self.dominant_cluster_share,
            "cluster_count": self.cluster_count,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True, slots=True)
class PrimaryClusterRelationship:
    """Diagnostic only: how the primary answer relates to the sample clusters.

    The primary is never a cluster member and does not affect sample features.
    """

    primary_answer_id: str
    evidence: tuple[EquivalenceEvidence, ...]
    equivalent_sample_ids: tuple[str, ...]
    fully_matching_cluster_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_answer_id": self.primary_answer_id,
            "evidence": [e.to_dict() for e in self.evidence],
            "equivalent_sample_ids": list(self.equivalent_sample_ids),
            "fully_matching_cluster_indices": list(self.fully_matching_cluster_indices),
        }


@dataclass(frozen=True, slots=True)
class SemanticClusteringResult:
    rule_version: str
    algorithm_version: str
    sample_answer_ids: tuple[str, ...]
    evidence: tuple[EquivalenceEvidence, ...]
    clusters: tuple[SemanticCluster, ...]
    features: SemanticFeatures
    primary_relationship: PrimaryClusterRelationship | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "rule_version": self.rule_version,
            "algorithm_version": self.algorithm_version,
            "sample_answer_ids": list(self.sample_answer_ids),
            "evidence": [e.to_dict() for e in self.evidence],
            "clusters": [c.to_dict() for c in self.clusters],
            "features": self.features.to_dict(),
            "primary_relationship": (
                None if self.primary_relationship is None else self.primary_relationship.to_dict()
            ),
        }


# --- pure helpers -----------------------------------------------------------------------


def is_equivalent_v1(first_to_second_label: str, second_to_first_label: str) -> bool:
    """``bidirectional_argmax_entailment_v1``: entailment argmax in both directions."""
    return first_to_second_label == "entailment" and second_to_first_label == "entailment"


def cluster_first_fit(
    ordered_ids: Sequence[str], equivalent: Callable[[str, str], bool]
) -> list[list[str]]:
    """``ordered_complete_link_first_fit_v1`` over IDs already in processing order."""
    clusters: list[list[str]] = []
    for answer_id in ordered_ids:
        for cluster in clusters:
            if all(equivalent(answer_id, member) for member in cluster):
                cluster.append(answer_id)
                break
        else:
            clusters.append([answer_id])
    return clusters


def semantic_features_from_sizes(sizes: Sequence[int]) -> SemanticFeatures:
    """Entropy, dominant share and count from cluster sizes n_c (N = Σ n_c).

    ``sample_semantic_entropy = -Σ p_c ln p_c`` with ``p_c = n_c / N``;
    ``dominant_cluster_share = max(n_c) / N``.
    """
    if not sizes:
        raise SemanticClusteringError("at least one cluster is required")
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in sizes):
        raise SemanticClusteringError(f"cluster sizes must be positive ints, got {list(sizes)}")
    total = sum(sizes)
    entropy = -math.fsum((n / total) * math.log(n / total) for n in sizes)
    if entropy < 0.0:
        if entropy < -_ENTROPY_ROUNDING_TOLERANCE:
            raise SemanticClusteringError(f"negative entropy {entropy!r}")
        entropy = 0.0
    entropy += 0.0  # normalise -0.0
    share = max(sizes) / total
    for name, value in (("sample_semantic_entropy", entropy), ("dominant_cluster_share", share)):
        if not math.isfinite(value):
            raise SemanticClusteringError(f"{name} is not finite ({value!r})")
    return SemanticFeatures(
        sample_semantic_entropy=entropy,
        dominant_cluster_share=share,
        cluster_count=len(sizes),
        sample_count=total,
    )


# --- validation ---------------------------------------------------------------------------


def _validate_pair(pair: DirectedPairScore) -> None:
    where = f"pair {pair.source_answer_id!r}->{pair.target_answer_id!r}"
    if pair.argmax_label not in LABELS:
        raise SemanticClusteringError(f"{where}: invalid label {pair.argmax_label!r}")
    probs = {
        "contradiction": pair.contradiction_probability,
        "entailment": pair.entailment_probability,
        "neutral": pair.neutral_probability,
    }
    for label, p in probs.items():
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
            raise SemanticClusteringError(f"{where}: {label} probability is not finite: {p!r}")
        if not 0.0 <= p <= 1.0:
            raise SemanticClusteringError(f"{where}: {label} probability {p} is outside [0, 1]")
    if abs(math.fsum(probs.values()) - 1.0) > _PROBABILITY_SUM_TOLERANCE:
        raise SemanticClusteringError(f"{where}: probabilities do not sum to 1")
    if probs[pair.argmax_label] < max(probs.values()):
        raise SemanticClusteringError(
            f"{where}: argmax label {pair.argmax_label!r} is not the most probable label"
        )


def _split_answers(
    answers: Sequence[NLIAnswer], sample_count: int
) -> tuple[NLIAnswer, list[NLIAnswer]]:
    ids = [a.answer_id for a in answers]
    if len(set(ids)) != len(ids):
        raise SemanticClusteringError(f"duplicate answer IDs: {ids}")
    primaries = [a for a in answers if a.answer_kind == AnswerKind.PRIMARY]
    samples = [a for a in answers if a.answer_kind == AnswerKind.SAMPLE]
    if len(primaries) + len(samples) != len(answers):
        raise SemanticClusteringError("answers must be primary or sample records")
    if len(primaries) != 1:
        raise SemanticClusteringError(
            f"exactly one primary answer is required, got {len(primaries)}"
        )
    if len(samples) != sample_count:
        raise SemanticClusteringError(
            f"exactly {sample_count} samples are required, got {len(samples)}"
        )
    indices = sorted(a.sample_index for a in samples if a.sample_index is not None)
    if indices != list(range(sample_count)):
        raise SemanticClusteringError(
            f"sample indices must be exactly 0..{sample_count - 1}, got "
            f"{[a.sample_index for a in samples]}"
        )
    samples.sort(key=lambda a: a.sample_index if a.sample_index is not None else -1)
    return primaries[0], samples


def _pair_lookup(result: DirectedScoringResult) -> dict[tuple[str, str], DirectedPairScore]:
    ids = [a.answer_id for a in result.answers]
    keys = [(p.source_answer_id, p.target_answer_id) for p in result.pairs]
    expected = expected_pair_order(ids)
    if any(s == t for s, t in keys):
        raise SemanticClusteringError("self-directed pair in NLI result")
    if len(set(keys)) != len(keys):
        raise SemanticClusteringError("duplicate directed pair in NLI result")
    missing = sorted(set(expected) - set(keys))
    if missing:
        raise SemanticClusteringError(f"missing directed pairs: {missing}")
    if keys != expected:
        raise SemanticClusteringError(
            "directed pairs are not in canonical source/target order or include unknown answers"
        )
    for pair in result.pairs:
        _validate_pair(pair)
    return dict(zip(keys, result.pairs, strict=True))


def _evidence(
    first: str, second: str, pairs: Mapping[tuple[str, str], DirectedPairScore]
) -> EquivalenceEvidence:
    try:
        forward, backward = pairs[(first, second)], pairs[(second, first)]
    except KeyError as exc:
        raise SemanticClusteringError(f"missing directed pair {exc.args[0]}") from exc
    return EquivalenceEvidence(
        first_answer_id=first,
        second_answer_id=second,
        first_to_second_entailment_probability=forward.entailment_probability,
        second_to_first_entailment_probability=backward.entailment_probability,
        first_to_second_label=forward.argmax_label,
        second_to_first_label=backward.argmax_label,
        is_equivalent=is_equivalent_v1(forward.argmax_label, backward.argmax_label),
        rule_version=EQUIVALENCE_RULE_VERSION,
    )


def _validate_clusters(
    sample_ids: Sequence[str],
    primary_id: str,
    clusters: Sequence[SemanticCluster],
    equivalent: Callable[[str, str], bool],
    features: SemanticFeatures,
) -> None:
    members = [m for c in clusters for m in c.sample_answer_ids]
    if primary_id in members:
        raise SemanticClusteringError("the primary answer must not be a cluster member")
    if sorted(members) != sorted(sample_ids) or len(members) != len(set(members)):
        raise SemanticClusteringError("clusters must contain every sample exactly once")
    for position, cluster in enumerate(clusters):
        if cluster.cluster_index != position or cluster.size != len(cluster.sample_answer_ids):
            raise SemanticClusteringError(f"malformed cluster {cluster}")
        if cluster.size < 1:
            raise SemanticClusteringError("empty cluster")
        ids = cluster.sample_answer_ids
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if not equivalent(a, b):
                    raise SemanticClusteringError(
                        f"cluster {position}: {a!r} and {b!r} are not equivalent"
                    )
    if features != semantic_features_from_sizes([c.size for c in clusters]):
        raise SemanticClusteringError("features do not match final cluster sizes")


# --- public entry point -------------------------------------------------------------------


def cluster_samples(result: DirectedScoringResult) -> SemanticClusteringResult:
    """Cluster the stochastic samples of a stored NLI result and compute semantic features.

    Requires exactly one primary answer and five samples with indices 0..4.
    Smaller synthetic sets can use ``cluster_first_fit`` and
    ``semantic_features_from_sizes`` directly.

    Raises:
        SemanticClusteringError: on any inconsistent input or output.
    """
    if not isinstance(result, DirectedScoringResult):
        raise SemanticClusteringError("expected a DirectedScoringResult")
    primary, samples = _split_answers(result.answers, PRODUCTION_SAMPLE_COUNT)
    pairs = _pair_lookup(result)
    sample_ids = [a.answer_id for a in samples]

    evidence = tuple(
        _evidence(a, b, pairs) for i, a in enumerate(sample_ids) for b in sample_ids[i + 1 :]
    )
    decided = {(e.first_answer_id, e.second_answer_id): e.is_equivalent for e in evidence}

    def equivalent(a: str, b: str) -> bool:
        return decided[(a, b)] if (a, b) in decided else decided[(b, a)]

    clusters = tuple(
        SemanticCluster(cluster_index=i, sample_answer_ids=tuple(ids), size=len(ids))
        for i, ids in enumerate(cluster_first_fit(sample_ids, equivalent))
    )
    features = semantic_features_from_sizes([c.size for c in clusters])
    _validate_clusters(sample_ids, primary.answer_id, clusters, equivalent, features)

    primary_evidence = tuple(_evidence(primary.answer_id, s, pairs) for s in sample_ids)
    matches = {e.second_answer_id for e in primary_evidence if e.is_equivalent}
    relationship = PrimaryClusterRelationship(
        primary_answer_id=primary.answer_id,
        evidence=primary_evidence,
        equivalent_sample_ids=tuple(s for s in sample_ids if s in matches),
        fully_matching_cluster_indices=tuple(
            c.cluster_index for c in clusters if all(m in matches for m in c.sample_answer_ids)
        ),
    )
    return SemanticClusteringResult(
        rule_version=EQUIVALENCE_RULE_VERSION,
        algorithm_version=CLUSTERING_ALGORITHM_VERSION,
        sample_answer_ids=tuple(sample_ids),
        evidence=evidence,
        clusters=clusters,
        features=features,
        primary_relationship=relationship,
    )
