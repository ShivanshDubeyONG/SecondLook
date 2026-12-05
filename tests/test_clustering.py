"""Tests for secondlook.clustering with SYNTHETIC DirectedScoringResult data.

No model is loaded, transformers is not imported and hf_cache is not touched.
The NLI probabilities below are hand-written test values; they never feed
reported results.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

import secondlook.clustering as clustering
from secondlook.clustering import (
    CLUSTERING_ALGORITHM_VERSION,
    EQUIVALENCE_RULE_VERSION,
    SemanticClusteringError,
    SemanticClusteringResult,
    cluster_first_fit,
    cluster_samples,
    is_equivalent_v1,
    semantic_features_from_sizes,
)
from secondlook.nli import (
    DirectedPairScore,
    DirectedScoringResult,
    NLIAnswer,
    NLIConfig,
    expected_pair_order,
    format_nli_text,
)

QUESTION = "Synthetic question?"
P = "primary"
S = [f"sample-{i}" for i in range(5)]
ENTAILMENT = (0.05, 0.90, 0.05)  # contradiction, entailment, neutral
NEUTRAL = (0.10, 0.20, 0.70)

Probs = tuple[float, float, float]


def both(*groups: Iterable[str]) -> set[tuple[str, str]]:
    """All directed pairs inside each group (bidirectional entailment)."""
    out: set[tuple[str, str]] = set()
    for group in groups:
        members = list(group)
        out |= {(a, b) for a in members for b in members if a != b}
    return out


def primary_to(*samples: str) -> set[tuple[str, str]]:
    """Bidirectional entailment between the primary and each given sample only."""
    return {(P, x) for x in samples} | {(x, P) for x in samples}


def answers_in(order: Iterable[str] | None = None) -> list[NLIAnswer]:
    records = {P: NLIAnswer(P, "primary text", "primary", None)}
    records |= {s: NLIAnswer(s, f"text {i}", "sample", i) for i, s in enumerate(S)}
    return [records[i] for i in (order or [P, *S])]


def pair(source: str, target: str, probs: Probs, label: str | None = None) -> DirectedPairScore:
    c, e, n = probs
    best = label or max(zip((c, e, n), ("contradiction", "entailment", "neutral"), strict=True))[1]
    return DirectedPairScore(
        source_answer_id=source,
        target_answer_id=target,
        premise=format_nli_text(QUESTION, source),
        hypothesis=format_nli_text(QUESTION, target),
        contradiction_probability=c,
        entailment_probability=e,
        neutral_probability=n,
        argmax_label=best,
    )


def build(
    entailed: set[tuple[str, str]],
    *,
    overrides: dict[tuple[str, str], DirectedPairScore] | None = None,
    answers: list[NLIAnswer] | None = None,
) -> DirectedScoringResult:
    answers = answers or answers_in()
    overrides = overrides or {}
    pairs = tuple(
        overrides.get((s, t)) or pair(s, t, ENTAILMENT if (s, t) in entailed else NEUTRAL)
        for s, t in expected_pair_order([a.answer_id for a in answers])
    )
    return DirectedScoringResult(
        question=QUESTION,
        answers=tuple(answers),
        model_id="synthetic/nli",
        revision="0" * 40,
        label_indices={"contradiction": 0, "entailment": 1, "neutral": 2},
        pairs=pairs,
        config=NLIConfig(device="cpu"),
        scoring_seconds=0.0,
    )


def tamper(result: DirectedScoringResult, **fields: Any) -> DirectedScoringResult:
    """Bypass DirectedScoringResult's own checks to simulate a malformed object."""
    for name, value in fields.items():
        object.__setattr__(result, name, value)
    return result


def membership(result: SemanticClusteringResult) -> list[list[str]]:
    return [list(c.sample_answer_ids) for c in result.clusters]


def entropy_of(sizes: list[int]) -> float:
    total = sum(sizes)
    return -sum((n / total) * math.log(n / total) for n in sizes)


# --- partitions ----------------------------------------------------------------------------


def test_all_five_equivalent() -> None:
    result = cluster_samples(build(both(S)))
    assert membership(result) == [S]
    f = result.features
    assert (f.sample_semantic_entropy, f.dominant_cluster_share) == (0.0, 1.0)
    assert (f.cluster_count, f.sample_count) == (1, 5)
    assert math.copysign(1.0, f.sample_semantic_entropy) == 1.0  # not -0.0


def test_no_samples_equivalent() -> None:
    result = cluster_samples(build(set()))
    assert membership(result) == [[s] for s in S]
    assert result.features.sample_semantic_entropy == pytest.approx(math.log(5), abs=1e-15)
    assert result.features.dominant_cluster_share == 0.2
    assert result.features.cluster_count == 5


@pytest.mark.parametrize(
    ("groups", "expected_members", "sizes"),
    [
        ([S[:4]], [S[:4], [S[4]]], [4, 1]),
        ([[S[0], S[2], S[4]], [S[1], S[3]]], [[S[0], S[2], S[4]], [S[1], S[3]]], [3, 2]),
        ([[S[0], S[3]], [S[1], S[2]]], [[S[0], S[3]], [S[1], S[2]], [S[4]]], [2, 2, 1]),
    ],
)
def test_partitions(
    groups: list[list[str]], expected_members: list[list[str]], sizes: list[int]
) -> None:
    result = cluster_samples(build(both(*groups)))
    assert membership(result) == expected_members
    assert [c.size for c in result.clusters] == sizes
    assert [c.cluster_index for c in result.clusters] == list(range(len(sizes)))
    f = result.features
    assert f.sample_semantic_entropy == pytest.approx(entropy_of(sizes), abs=1e-15)
    assert f.dominant_cluster_share == max(sizes) / 5
    assert f.cluster_count == len(sizes)


def test_non_transitive_chain_is_not_merged() -> None:
    # A~B, B~C, A!~C -> [A, B], [C]
    result = cluster_samples(build(both([S[0], S[1]], [S[1], S[2]])))
    assert membership(result) == [[S[0], S[1]], [S[2]], [S[3]], [S[4]]]
    chain = {"A": {"B"}, "B": {"A", "C"}, "C": {"B"}}
    assert cluster_first_fit(["A", "B", "C"], lambda a, b: b in chain[a]) == [["A", "B"], ["C"]]


def test_sample_order_is_part_of_the_contract() -> None:
    chain = {"A": {"B"}, "B": {"A", "C"}, "C": {"B"}}
    equivalent = lambda a, b: b in chain[a]  # noqa: E731
    assert cluster_first_fit(["A", "B", "C"], equivalent) == [["A", "B"], ["C"]]
    assert cluster_first_fit(["C", "B", "A"], equivalent) == [["C", "B"], ["A"]]


def test_first_fit_joins_earliest_matching_cluster() -> None:
    # s0 !~ s1; s2 ~ s0 and s2 ~ s1 -> s2 joins cluster 0.
    result = cluster_samples(build(both([S[0], S[2]], [S[1], S[2]])))
    assert membership(result) == [[S[0], S[2]], [S[1]], [S[3]], [S[4]]]


def test_samples_are_processed_by_sample_index_not_answer_order() -> None:
    shuffled = answers_in([S[3], P, S[1], S[0], S[4], S[2]])
    result = cluster_samples(build(both([S[0], S[1]], [S[1], S[2]]), answers=shuffled))
    assert result.sample_answer_ids == tuple(S)
    assert membership(result) == [[S[0], S[1]], [S[2]], [S[3]], [S[4]]]


# --- equivalence rule --------------------------------------------------------------------


def test_one_direction_of_entailment_is_insufficient() -> None:
    result = cluster_samples(build({(S[0], S[1])}))
    assert result.features.cluster_count == 5
    evidence = result.evidence[0]
    assert (evidence.first_answer_id, evidence.second_answer_id) == (S[0], S[1])
    assert evidence.first_to_second_label == "entailment"
    assert evidence.second_to_first_label == "neutral"
    assert evidence.is_equivalent is False


def test_argmax_labels_decide_not_a_probability_threshold() -> None:
    low_entailment_argmax = (0.3, 0.4, 0.3)  # entailment argmax at only 0.4
    high_entailment_not_argmax = (0.09, 0.45, 0.46)  # neutral argmax
    overrides = {
        (S[0], S[1]): pair(S[0], S[1], low_entailment_argmax),
        (S[1], S[0]): pair(S[1], S[0], low_entailment_argmax),
        (S[2], S[3]): pair(S[2], S[3], high_entailment_not_argmax),
        (S[3], S[2]): pair(S[3], S[2], high_entailment_not_argmax),
    }
    result = cluster_samples(build(set(), overrides=overrides))
    assert membership(result) == [[S[0], S[1]], [S[2]], [S[3]], [S[4]]]
    by_pair = {(e.first_answer_id, e.second_answer_id): e for e in result.evidence}
    assert by_pair[(S[0], S[1])].first_to_second_entailment_probability == 0.4
    assert by_pair[(S[2], S[3])].second_to_first_entailment_probability == 0.45
    assert by_pair[(S[2], S[3])].is_equivalent is False


def test_rule_helper() -> None:
    assert is_equivalent_v1("entailment", "entailment") is True
    assert is_equivalent_v1("entailment", "neutral") is False
    assert is_equivalent_v1("contradiction", "entailment") is False


def test_evidence_covers_each_unordered_sample_pair_once_in_order() -> None:
    result = cluster_samples(build(both(S[:2])))
    keys = [(e.first_answer_id, e.second_answer_id) for e in result.evidence]
    assert keys == [(a, b) for i, a in enumerate(S) for b in S[i + 1 :]]
    assert len(keys) == 10
    assert all(e.rule_version == EQUIVALENCE_RULE_VERSION for e in result.evidence)
    assert all(P not in k for k in keys)


# --- primary answer --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "primary_links",
    [set(), primary_to(*S), primary_to(S[0]), primary_to(S[1], S[3])],
)
def test_primary_never_changes_clusters_or_features(primary_links: set[tuple[str, str]]) -> None:
    samples_only = both([S[0], S[2], S[4]], [S[1], S[3]])
    baseline = cluster_samples(build(samples_only))
    result = cluster_samples(build(samples_only | primary_links))
    assert result.clusters == baseline.clusters
    assert result.features == baseline.features
    assert result.evidence == baseline.evidence
    assert all(P not in c.sample_answer_ids for c in result.clusters)


def test_primary_matches_all_members_of_one_cluster() -> None:
    result = cluster_samples(build(both([S[0], S[2], S[4]], [S[1], S[3]]) | primary_to(S[1], S[3])))
    rel = result.primary_relationship
    assert rel is not None
    assert rel.equivalent_sample_ids == (S[1], S[3])
    assert rel.fully_matching_cluster_indices == (1,)
    assert [e.second_answer_id for e in rel.evidence] == S
    assert all(e.first_answer_id == P for e in rel.evidence)


def test_primary_matches_samples_but_no_complete_cluster() -> None:
    result = cluster_samples(build(both([S[0], S[2], S[4]], [S[1], S[3]]) | primary_to(S[0])))
    rel = result.primary_relationship
    assert rel is not None
    assert rel.equivalent_sample_ids == (S[0],)
    assert rel.fully_matching_cluster_indices == ()


def test_primary_matching_nothing_gives_empty_relationship() -> None:
    rel = cluster_samples(build(both(S))).primary_relationship
    assert rel is not None
    assert (rel.equivalent_sample_ids, rel.fully_matching_cluster_indices) == ((), ())


# --- input validation ------------------------------------------------------------------------


def test_shuffled_pair_storage_is_rejected() -> None:
    result = build(both(S))
    tampered = tamper(result, pairs=tuple(reversed(result.pairs)))
    with pytest.raises(SemanticClusteringError, match="canonical"):
        cluster_samples(tampered)


def test_missing_directed_pair_rejected() -> None:
    result = build(both(S))
    with pytest.raises(SemanticClusteringError, match="missing directed pairs"):
        cluster_samples(tamper(result, pairs=result.pairs[:-1]))


def test_duplicate_directed_pair_rejected() -> None:
    result = build(both(S))
    with pytest.raises(SemanticClusteringError, match="duplicate directed pair"):
        cluster_samples(tamper(result, pairs=(*result.pairs[:-1], result.pairs[0])))


def test_self_pair_rejected() -> None:
    result = build(both(S))
    bad = (pair(S[0], S[0], ENTAILMENT), *result.pairs[1:])
    with pytest.raises(SemanticClusteringError, match="self-directed"):
        cluster_samples(tamper(result, pairs=bad))


def _with_samples(indices: list[int | None], kinds: list[str] | None = None) -> list[NLIAnswer]:
    kinds = kinds or ["primary"] + ["sample"] * len(indices)
    records = []
    for n, (kind, index) in enumerate(zip(kinds, [None, *indices], strict=True)):
        records.append(NLIAnswer(f"a{n}", "text", kind, index))
    return records


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        (_with_samples([0, 1, 2, 3, 3]), "sample indices must be exactly 0..4"),
        (_with_samples([1, 2, 3, 4, 5]), "sample indices must be exactly 0..4"),
        (_with_samples([0, 1, 2, 3]), "exactly 5 samples"),
        (_with_samples([0, 1, 2, 3, 4, 5]), "exactly 5 samples"),
        ([NLIAnswer(f"s{i}", "text", "sample", i) for i in range(5)], "exactly one primary"),
    ],
)
def test_answer_set_validation(answers: list[NLIAnswer], message: str) -> None:
    with pytest.raises(SemanticClusteringError, match=message):
        cluster_samples(build(set(), answers=answers))


def test_two_primaries_rejected() -> None:
    answers = [*answers_in(), NLIAnswer("primary-2", "x", "primary", None)]
    with pytest.raises(SemanticClusteringError, match="exactly one primary"):
        cluster_samples(build(set(), answers=answers))


def test_duplicate_answer_ids_rejected() -> None:
    result = build(set())
    with pytest.raises(SemanticClusteringError, match="duplicate answer IDs"):
        cluster_samples(tamper(result, answers=(*result.answers, result.answers[1])))


def test_non_result_input_rejected() -> None:
    with pytest.raises(SemanticClusteringError, match="DirectedScoringResult"):
        cluster_samples({"pairs": []})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("probs", "label", "message"),
    [
        ((math.nan, 0.5, 0.5), "entailment", "not finite"),
        ((0.0, math.inf, 0.0), "entailment", "not finite"),
        ((-0.1, 0.6, 0.5), "entailment", r"outside \[0, 1\]"),
        ((0.0, 1.5, -0.5), "entailment", r"outside \[0, 1\]"),
        ((0.2, 0.2, 0.2), "entailment", "do not sum to 1"),
        ((0.05, 0.9, 0.05), "ENTAILMENT", "invalid label"),
        ((0.05, 0.9, 0.05), "equivalent", "invalid label"),
        ((0.05, 0.25, 0.7), "entailment", "not the most probable"),
    ],
)
def test_invalid_pair_values_rejected(probs: Probs, label: str, message: str) -> None:
    result = build(set())
    bad = pair(S[0], S[1], probs, label=label)
    pairs = tuple(
        bad if (p.source_answer_id, p.target_answer_id) == (S[0], S[1]) else p for p in result.pairs
    )
    with pytest.raises(SemanticClusteringError, match=message):
        cluster_samples(tamper(result, pairs=pairs))


# --- output validation (malformed clusters) ------------------------------------------------------


@pytest.mark.parametrize(
    ("partition", "message"),
    [
        ([S[:4]], "every sample exactly once"),  # missing a sample
        ([S, [S[0]]], "every sample exactly once"),  # duplicate sample
        ([[P, *S]], "primary answer must not be a cluster member"),
        ([S], "are not equivalent"),  # members not equivalent
    ],
)
def test_malformed_cluster_membership_rejected(
    monkeypatch: pytest.MonkeyPatch, partition: list[list[str]], message: str
) -> None:
    monkeypatch.setattr(
        clustering, "cluster_first_fit", lambda ids, eq: [list(c) for c in partition]
    )
    with pytest.raises(SemanticClusteringError, match=message):
        cluster_samples(build(set()))


def test_features_must_match_cluster_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    real = clustering.semantic_features_from_sizes
    calls = iter([[5], None])

    def wrong_first(sizes: Any) -> Any:
        forced = next(calls)
        return real(forced if forced is not None else sizes)

    monkeypatch.setattr(clustering, "semantic_features_from_sizes", wrong_first)
    with pytest.raises(SemanticClusteringError, match="features do not match"):
        cluster_samples(build(set()))


# --- entropy and features math ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("sizes", "entropy", "share", "count"),
    [
        ([5], 0.0, 1.0, 1),
        ([4, 1], -(0.8 * math.log(0.8) + 0.2 * math.log(0.2)), 0.8, 2),
        ([3, 2], -(0.6 * math.log(0.6) + 0.4 * math.log(0.4)), 0.6, 2),
        ([2, 2, 1], -(2 * 0.4 * math.log(0.4) + 0.2 * math.log(0.2)), 0.4, 3),
        ([1, 1, 1, 1, 1], math.log(5), 0.2, 5),
        ([1], 0.0, 1.0, 1),
        ([1, 1], math.log(2), 0.5, 2),
        ([3], 0.0, 1.0, 1),
    ],
)
def test_feature_values(sizes: list[int], entropy: float, share: float, count: int) -> None:
    f = semantic_features_from_sizes(sizes)
    assert f.sample_semantic_entropy == pytest.approx(entropy, abs=1e-15)
    assert f.dominant_cluster_share == share
    assert f.cluster_count == count
    assert f.sample_count == sum(sizes)
    assert f.sample_semantic_entropy >= 0.0


def test_feature_values_ignore_size_order() -> None:
    assert semantic_features_from_sizes([1, 4]) == semantic_features_from_sizes([4, 1])


@pytest.mark.parametrize("sizes", [[], [0], [2, -1], [True, 2], [2.0]])
def test_invalid_sizes_rejected(sizes: list[Any]) -> None:
    with pytest.raises(SemanticClusteringError):
        semantic_features_from_sizes(sizes)


def test_tiny_negative_entropy_is_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(math, "fsum", lambda values: 1e-16)
    assert semantic_features_from_sizes([2, 3]).sample_semantic_entropy == 0.0


def test_clearly_negative_entropy_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(math, "fsum", lambda values: 1e-3)
    with pytest.raises(SemanticClusteringError, match="negative entropy"):
        semantic_features_from_sizes([2, 3])


def test_non_finite_entropy_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(math, "fsum", lambda values: -math.inf)
    with pytest.raises(SemanticClusteringError, match="not finite"):
        semantic_features_from_sizes([2, 3])


# --- serialization ----------------------------------------------------------------------------


def _assert_plain_json(value: Any) -> None:
    if isinstance(value, dict):
        assert all(isinstance(k, str) for k in value)
        for v in value.values():
            _assert_plain_json(v)
    elif isinstance(value, list):
        for v in value:
            _assert_plain_json(v)
    else:
        assert value is None or type(value) in (str, int, float, bool), type(value)
        if type(value) is float:
            assert math.isfinite(value)


def test_serialization_is_plain_stable_json() -> None:
    entailed = both([S[0], S[2], S[4]], [S[1], S[3]]) | primary_to(S[1], S[3])
    first = cluster_samples(build(entailed)).to_dict()
    second = cluster_samples(build(entailed)).to_dict()
    _assert_plain_json(first)
    text = json.dumps(first, allow_nan=False)
    assert text == json.dumps(second, allow_nan=False)
    data = json.loads(text)
    assert list(data) == [
        "rule_version",
        "algorithm_version",
        "sample_answer_ids",
        "evidence",
        "clusters",
        "features",
        "primary_relationship",
    ]
    assert data["rule_version"] == "bidirectional_argmax_entailment_v1"
    assert data["algorithm_version"] == "ordered_complete_link_first_fit_v1"
    assert data["clusters"] == [
        {"cluster_index": 0, "sample_answer_ids": [S[0], S[2], S[4]], "size": 3},
        {"cluster_index": 1, "sample_answer_ids": [S[1], S[3]], "size": 2},
    ]
    assert data["features"]["cluster_count"] == 2
    assert data["primary_relationship"]["fully_matching_cluster_indices"] == [1]
    assert data["algorithm_version"] == CLUSTERING_ALGORITHM_VERSION


def test_clustering_does_not_import_transformers() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src'); sys.path.insert(0, 'tests');"
        "import test_clustering as t;"
        "t.cluster_samples(t.build(t.both(t.S)));"
        "assert 'transformers' not in sys.modules, 'transformers was imported'"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
