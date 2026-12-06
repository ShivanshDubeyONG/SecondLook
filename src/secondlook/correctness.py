"""Conservative tri-state correctness policy (``docs/DECISIONS.md`` D35).

Policy ``exact_with_forward_containment_ambiguity_v1`` assesses one primary answer
against its sanitized original reference aliases:

1. The production exact matcher (``secondlook.matching.match_answer_aliases``, D29) runs
   unchanged. If it matches, the label is ``correct``.
2. Otherwise only forward whole-token containment is checked: the complete normalized
   alias token sequence must occur contiguously inside the normalized prediction token
   sequence. If it does, the label is ``ambiguous`` with reason
   ``forward_containment_without_exact_match``.
3. Otherwise the label is ``incorrect``.

Exact matching is the only automatic route to ``correct``. Reverse containment (the
prediction inside an alias), symmetric or guarded containment, substrings inside tokens,
fuzzy matching, synonyms, NLI, judges and audit decisions are never used.

``ambiguous`` means only that these deterministic rules cannot assign a sufficiently
reliable binary label. It does not mean the question is ambiguous, the answer is half
correct, the risk is 50% or the model is uncertain. Ambiguous records get no binary
target (:func:`binary_target`) and are excluded from primary binary fitting and metrics.

Normalization is never reimplemented here: every normalized text comes from the D29
records returned by the production matcher. This module imports no torch, transformers
or DuckDB.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from secondlook.matching import (
    MATCHING_RULE_VERSION,
    AliasMatchResult,
    match_answer_aliases,
)

__all__ = [
    "AMBIGUITY_REASON",
    "AMBIGUOUS",
    "CONTAINMENT_RULE_VERSION",
    "CORRECT",
    "INCORRECT",
    "LABELS",
    "POLICY_VERSION",
    "CorrectnessAssessment",
    "CorrectnessError",
    "CorrectnessEvidence",
    "CorrectnessPolicyConfig",
    "ForwardContainmentCheck",
    "assess_answer_correctness",
    "binary_target",
    "find_contiguous_tokens",
]

POLICY_VERSION: Final = "exact_with_forward_containment_ambiguity_v1"
CONTAINMENT_RULE_VERSION: Final = "forward_whole_token_containment_v1"
CORRECT: Final = "correct"
INCORRECT: Final = "incorrect"
AMBIGUOUS: Final = "ambiguous"
LABELS: Final = (CORRECT, INCORRECT, AMBIGUOUS)
AMBIGUITY_REASON: Final = "forward_containment_without_exact_match"

EVIDENCE_EXACT: Final = "exact_match"
EVIDENCE_FORWARD: Final = "forward_whole_token_containment"
EVIDENCE_NONE: Final = "no_match"


class CorrectnessError(ValueError):
    """An input is invalid, or an assessment is internally inconsistent."""


def find_contiguous_tokens(needle: Sequence[str], haystack: Sequence[str]) -> int | None:
    """Start of the leftmost contiguous whole-token occurrence of ``needle`` in ``haystack``.

    A non-empty ``needle`` strictly shorter than ``haystack`` is required: equal-length
    sequences are the exact matcher's business, and an empty sequence never matches.
    """
    if not needle or len(needle) >= len(haystack):
        return None
    width = len(needle)
    for start in range(len(haystack) - width + 1):
        if list(haystack[start : start + width]) == list(needle):
            return start
    return None


@dataclass(frozen=True, slots=True)
class CorrectnessPolicyConfig:
    """The policy's fixed identity. Only the values below are valid in this version."""

    policy_version: str = POLICY_VERSION
    matching_rule_version: str = MATCHING_RULE_VERSION
    containment_rule_version: str = CONTAINMENT_RULE_VERSION

    def __post_init__(self) -> None:
        if (
            self.policy_version != POLICY_VERSION
            or self.matching_rule_version != MATCHING_RULE_VERSION
            or self.containment_rule_version != CONTAINMENT_RULE_VERSION
        ):
            raise CorrectnessError("unknown correctness policy configuration")

    def to_dict(self) -> dict[str, str]:
        return {
            "policy_version": self.policy_version,
            "matching_rule_version": self.matching_rule_version,
            "containment_rule_version": self.containment_rule_version,
        }


@dataclass(frozen=True, slots=True)
class ForwardContainmentCheck:
    """Result of the forward containment check; present only when exact matching failed."""

    matched: bool
    alias_index: int | None
    token_span: tuple[int, int] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": CONTAINMENT_RULE_VERSION,
            "matched": self.matched,
            "alias_index": self.alias_index,
            "token_span": None if self.token_span is None else list(self.token_span),
        }


@dataclass(frozen=True, slots=True)
class CorrectnessEvidence:
    """What decided the label: an exact alias, a forward-contained alias, or nothing."""

    kind: str
    alias_index: int | None
    alias_original: str | None
    alias_normalized: str | None
    token_span: tuple[int, int] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "alias_index": self.alias_index,
            "alias_original": self.alias_original,
            "alias_normalized": self.alias_normalized,
            "token_span": None if self.token_span is None else list(self.token_span),
        }


def _forward_check(exact: AliasMatchResult) -> ForwardContainmentCheck:
    prediction = exact.normalized_prediction.split()
    for index, alias in enumerate(exact.normalized_aliases):
        alias_tokens = alias.split()
        start = find_contiguous_tokens(alias_tokens, prediction)
        if start is not None:
            return ForwardContainmentCheck(True, index, (start, start + len(alias_tokens)))
    return ForwardContainmentCheck(False, None, None)


def _derive(
    exact: AliasMatchResult,
) -> tuple[str, ForwardContainmentCheck | None, CorrectnessEvidence, str | None]:
    """The only place where the policy is applied; used to build and to re-check."""
    if exact.is_correct:
        index = exact.matched_alias_index
        assert index is not None
        evidence = CorrectnessEvidence(
            EVIDENCE_EXACT,
            index,
            exact.aliases[index].original_text,
            exact.aliases[index].normalized_text,
            (0, len(exact.normalized_prediction.split())),
        )
        return CORRECT, None, evidence, None
    check = _forward_check(exact)
    if check.matched:
        assert check.alias_index is not None
        alias = exact.aliases[check.alias_index]
        evidence = CorrectnessEvidence(
            EVIDENCE_FORWARD,
            check.alias_index,
            alias.original_text,
            alias.normalized_text,
            check.token_span,
        )
        return AMBIGUOUS, check, evidence, AMBIGUITY_REASON
    return INCORRECT, check, CorrectnessEvidence(EVIDENCE_NONE, None, None, None, None), None


@dataclass(frozen=True, slots=True)
class CorrectnessAssessment:
    """One primary answer's tri-state label with its evidence. Re-checked on construction."""

    config: CorrectnessPolicyConfig
    label: str
    exact: AliasMatchResult
    containment: ForwardContainmentCheck | None
    evidence: CorrectnessEvidence
    ambiguity_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.config, CorrectnessPolicyConfig):
            raise CorrectnessError("config must be a CorrectnessPolicyConfig")
        if not isinstance(self.exact, AliasMatchResult):
            raise CorrectnessError("exact must be the production AliasMatchResult")
        if self.label not in LABELS:
            raise CorrectnessError(f"unknown label {self.label!r}")
        if (self.label, self.containment, self.evidence, self.ambiguity_reason) != _derive(
            self.exact
        ):
            raise CorrectnessError("correctness assessment is internally inconsistent")

    @property
    def is_determinate(self) -> bool:
        return self.label != AMBIGUOUS

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible, with a fixed key order and no non-JSON values."""
        prediction = self.exact.prediction
        return {
            "policy": self.config.to_dict(),
            "label": self.label,
            "ambiguity_reason": self.ambiguity_reason,
            "prediction_original": prediction.original_text,
            "prediction_normalized": prediction.normalized_text,
            "exact": self.exact.to_dict(),
            "containment": None if self.containment is None else self.containment.to_dict(),
            "evidence": self.evidence.to_dict(),
        }


def assess_answer_correctness(
    prediction: str, aliases: list[str] | tuple[str, ...]
) -> CorrectnessAssessment:
    """Apply ``exact_with_forward_containment_ambiguity_v1`` to one primary answer.

    ``aliases`` must be a list or tuple of the record's sanitized original aliases, in
    source order. Invalid predictions or aliases raise ``MatchingError`` exactly as the
    production matcher does; a non-list, non-tuple alias collection raises
    ``CorrectnessError``.
    """
    if not isinstance(aliases, list | tuple):
        raise CorrectnessError(
            f"aliases must be a materialized list or tuple, got {type(aliases).__name__}"
        )
    exact = match_answer_aliases(prediction, aliases)
    label, containment, evidence, reason = _derive(exact)
    return CorrectnessAssessment(
        config=CorrectnessPolicyConfig(),
        label=label,
        exact=exact,
        containment=containment,
        evidence=evidence,
        ambiguity_reason=reason,
    )


def binary_target(label: str) -> int | None:
    """Primary binary target: incorrect 1, correct 0, ambiguous ``None`` (no target)."""
    if label == INCORRECT:
        return 1
    if label == CORRECT:
        return 0
    if label == AMBIGUOUS:
        return None
    raise CorrectnessError(f"unknown label {label!r}")
