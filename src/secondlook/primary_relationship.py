"""How the greedy primary answer relates to the sample clusters (``docs/DECISIONS.md`` D44).

A pure function of a serialized clustering result (``SemanticClusteringResult.to_dict()``).
It is diagnostic metadata only: the primary answer never joins a cluster and never changes
cluster sizes or semantic features, and agreement between answers says nothing about whether
they are correct.

This module imports nothing beyond the standard library, so the experiment code that flattens
stored analyses (``secondlook.partition_evaluation``) and the application can share it without
importing torch. The logic was moved here unchanged from ``partition_evaluation``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

__all__ = ["PRIMARY_RELATIONSHIPS", "classify_primary_relationship"]

# Every value classify_primary_relationship can return, in order of precedence.
PRIMARY_RELATIONSHIPS: Final = (
    "in_largest_cluster",
    "in_smaller_cluster",
    "partial_equivalence_only",
    "no_equivalent_sample",
)


def classify_primary_relationship(clustering: Mapping[str, Any]) -> tuple[str, int, bool]:
    """Return ``(relationship, equivalent sample count, matches a largest cluster)``.

    - ``in_largest_cluster``: the primary is equivalent to every member of a cluster of
      maximal size (ties for largest included).
    - ``in_smaller_cluster``: it fully matches only clusters smaller than the largest.
    - ``partial_equivalence_only``: it is equivalent to some samples but fully matches no
      cluster.
    - ``no_equivalent_sample``: it is equivalent to no sample.
    """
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
