"""Tests for secondlook.primary_relationship on SYNTHETIC serialized clustering results.

The helper was moved unchanged out of ``partition_evaluation`` (D44). The reference below is
the removed private function, copied verbatim, and the two are compared on every partition of
five samples with every possible equivalence pattern of the primary answer.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from secondlook import partition_evaluation as pe
from secondlook.primary_relationship import PRIMARY_RELATIONSHIPS, classify_primary_relationship

SAMPLES = [f"sample-{i}" for i in range(5)]


def removed_private_relationship(clustering: Mapping[str, Any]) -> tuple[str, int, bool]:
    """Verbatim copy of ``partition_evaluation._relationship`` before D44."""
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


def partitions(items: list[str]) -> list[list[list[str]]]:
    if not items:
        return [[]]
    first, rest = items[0], items[1:]
    result = []
    for partition in partitions(rest):
        result.append([[first], *partition])
        for i in range(len(partition)):
            result.append([*partition[:i], [first, *partition[i]], *partition[i + 1 :]])
    return result


def clustering(groups: list[list[str]], equivalent: set[str]) -> dict[str, Any]:
    clusters = [
        {"cluster_index": i, "sample_answer_ids": sorted(g), "size": len(g)}
        for i, g in enumerate(groups)
    ]
    matching = [i for i, g in enumerate(groups) if set(g) <= equivalent]
    return {
        "clusters": clusters,
        "primary_relationship": {
            "primary_answer_id": "primary",
            "evidence": [],
            "equivalent_sample_ids": sorted(equivalent),
            "fully_matching_cluster_indices": matching,
        },
    }


def all_cases() -> list[dict[str, Any]]:
    cases = []
    for groups in partitions(SAMPLES):
        for r in range(len(SAMPLES) + 1):
            for chosen in itertools.combinations(SAMPLES, r):
                cases.append(clustering(groups, set(chosen)))
    return cases


def test_identical_to_the_removed_private_function_on_every_case() -> None:
    cases = all_cases()
    assert len(cases) == 52 * 32  # Bell(5) partitions times 2**5 equivalence sets
    seen = set()
    for case in cases:
        got = classify_primary_relationship(case)
        assert got == removed_private_relationship(case)
        seen.add(got[0])
    assert seen == set(PRIMARY_RELATIONSHIPS)


@pytest.mark.parametrize(
    ("groups", "equivalent", "expected"),
    [
        ([SAMPLES], set(SAMPLES), ("in_largest_cluster", 5, True)),
        ([SAMPLES[:3], SAMPLES[3:]], set(SAMPLES[3:]), ("in_smaller_cluster", 2, False)),
        (
            [SAMPLES[:2], SAMPLES[2:4], SAMPLES[4:]],
            set(SAMPLES[2:4]),
            ("in_largest_cluster", 2, True),
        ),
        ([SAMPLES[:3], SAMPLES[3:]], {SAMPLES[0]}, ("partial_equivalence_only", 1, False)),
        ([SAMPLES], set(), ("no_equivalent_sample", 0, False)),
    ],
)
def test_named_cases(
    groups: list[list[str]], equivalent: set[str], expected: tuple[Any, ...]
) -> None:
    assert classify_primary_relationship(clustering(groups, equivalent)) == expected


def test_partition_evaluation_uses_the_shared_helper() -> None:
    assert pe.RELATIONSHIPS == PRIMARY_RELATIONSHIPS
    assert not hasattr(pe, "_relationship")
    assert getattr(pe, "classify_primary_relationship") is classify_primary_relationship  # noqa: B009


def test_module_imports_only_the_standard_library() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import secondlook.primary_relationship;"
        "bad = sorted(m for m in ('torch', 'transformers', 'duckdb', 'numpy', 'sklearn')"
        " if m in sys.modules); assert not bad, bad"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
