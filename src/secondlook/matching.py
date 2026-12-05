"""Exact alias correctness matching for short answers (``docs/DECISIONS.md`` D29).

A primary answer is labelled ``"correct"`` only when its normalized text is
exactly equal to the normalized text of at least one supplied reference alias.
Otherwise it is labelled ``"incorrect"``. Containment, judging and manual
review are not part of this rule. A ``"correct"`` label says only that the
answer matched a supplied alias. Nothing here establishes factual truth beyond
those aliases, and the rule has not been compared with TriviaQA's official
evaluator.

Normalization ``nfkc_casefold_unicode_punctuation_articles_v1``, in this order:

1. require a ``str`` that encodes as UTF-8 (lone surrogates are rejected);
2. Unicode NFKC normalization;
3. Unicode casefolding;
4. every character whose Unicode category starts with ``"P"`` becomes one space;
5. split on whitespace (``str.split()``);
6. drop tokens exactly equal to ``a``, ``an`` or ``the``;
7. join the remaining tokens with one ASCII space.

Punctuation is a separator, not deleted ("New-York" -> "new york"). Symbols
(categories S*), digits and letters, including accented letters, are kept.
There is no stemming, transliteration, number conversion or synonym handling.
Distinct surface forms can merge, for example "C#" and "C" (``#`` is
punctuation) or "Vitamin A" and "Vitamin" (``a`` is an article).

This normalizer is for answers only. It is not a question-deduplication rule.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "ARTICLES",
    "CORRECT",
    "INCORRECT",
    "MATCHING_RULE_VERSION",
    "AliasMatchResult",
    "AnswerNormalization",
    "MatchingError",
    "match_answer_aliases",
    "normalize_answer",
]

MATCHING_RULE_VERSION: Final = "nfkc_casefold_unicode_punctuation_articles_v1"
ARTICLES: Final = frozenset({"a", "an", "the"})
CORRECT: Final = "correct"
INCORRECT: Final = "incorrect"


class MatchingError(ValueError):
    """An input to the matcher is invalid, or a match result is inconsistent."""


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise MatchingError(f"{name} must be a string, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise MatchingError(f"{name} is not valid Unicode text (lone surrogate)") from error
    return value


def _normalize_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    separated = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in folded)
    return " ".join(token for token in separated.split() if token not in ARTICLES)


@dataclass(frozen=True, slots=True)
class AnswerNormalization:
    """One text and its normalized form under ``rule_version``."""

    rule_version: str
    original_text: str
    normalized_text: str

    def __post_init__(self) -> None:
        if self.rule_version != MATCHING_RULE_VERSION:
            raise MatchingError(f"unknown matching rule version {self.rule_version!r}")
        original = _require_text("original_text", self.original_text)
        if not isinstance(self.normalized_text, str):
            raise MatchingError("normalized_text must be a string")
        if self.normalized_text != _normalize_text(original):
            raise MatchingError("normalized_text does not match the normalization of original_text")

    def to_dict(self) -> dict[str, str]:
        return {
            "rule_version": self.rule_version,
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
        }


def normalize_answer(text: str) -> AnswerNormalization:
    """Normalize ``text``; the original is kept unchanged alongside the result."""
    text = _require_text("text", text)
    return AnswerNormalization(MATCHING_RULE_VERSION, text, _normalize_text(text))


def _first_match(
    prediction: AnswerNormalization, aliases: Sequence[AnswerNormalization]
) -> int | None:
    if not prediction.normalized_text:
        return None
    for index, alias in enumerate(aliases):
        if alias.normalized_text == prediction.normalized_text:
            return index
    return None


def _validate_alias(index: int, alias: AnswerNormalization) -> None:
    if not alias.original_text.strip():
        raise MatchingError(f"alias {index} is empty or whitespace-only")
    if not alias.normalized_text:
        raise MatchingError(
            f"alias {index} normalizes to an empty string (punctuation or articles only)"
        )


@dataclass(frozen=True, slots=True)
class AliasMatchResult:
    """Exact normalized alias match of one primary answer against its reference aliases."""

    rule_version: str
    prediction: AnswerNormalization
    aliases: tuple[AnswerNormalization, ...]
    is_correct: bool
    label: str
    matched_alias_index: int | None

    def __post_init__(self) -> None:
        if self.rule_version != MATCHING_RULE_VERSION:
            raise MatchingError(f"unknown matching rule version {self.rule_version!r}")
        if not isinstance(self.prediction, AnswerNormalization):
            raise MatchingError("prediction must be an AnswerNormalization")
        if not isinstance(self.aliases, tuple) or not self.aliases:
            raise MatchingError("aliases must be a non-empty tuple")
        for index, alias in enumerate(self.aliases):
            if not isinstance(alias, AnswerNormalization):
                raise MatchingError(f"alias {index} must be an AnswerNormalization")
            _validate_alias(index, alias)
        if self.prediction.rule_version != self.rule_version or any(
            alias.rule_version != self.rule_version for alias in self.aliases
        ):
            raise MatchingError("prediction and aliases must use the result's rule version")
        expected_index = _first_match(self.prediction, self.aliases)
        if (
            type(self.is_correct) is not bool
            or self.matched_alias_index != expected_index
            or (self.matched_alias_index is not None and type(self.matched_alias_index) is not int)
            or self.is_correct != (expected_index is not None)
            or self.label != (CORRECT if self.is_correct else INCORRECT)
        ):
            raise MatchingError("match result is internally inconsistent")

    @property
    def normalized_prediction(self) -> str:
        return self.prediction.normalized_text

    @property
    def normalized_aliases(self) -> tuple[str, ...]:
        return tuple(alias.normalized_text for alias in self.aliases)

    @property
    def matched_alias_original(self) -> str | None:
        if self.matched_alias_index is None:
            return None
        return self.aliases[self.matched_alias_index].original_text

    @property
    def matched_alias_normalized(self) -> str | None:
        if self.matched_alias_index is None:
            return None
        return self.aliases[self.matched_alias_index].normalized_text

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "rule_version": self.rule_version,
            "label": self.label,
            "is_correct": self.is_correct,
            "prediction": self.prediction.to_dict(),
            "aliases": [alias.to_dict() for alias in self.aliases],
            "matched_alias_index": self.matched_alias_index,
            "matched_alias_original": self.matched_alias_original,
            "matched_alias_normalized": self.matched_alias_normalized,
        }


def match_answer_aliases(prediction: str, aliases: Sequence[str]) -> AliasMatchResult:
    """Label ``prediction`` by exact equality of normalized text with any alias.

    ``aliases`` must be a materialized sequence (for example a list or tuple),
    not a string, bytes or a one-use iterator. Input order is kept, every
    normalized alias is recorded, and the first matching alias is reported. An
    empty prediction, or one that normalizes to an empty string, is incorrect.
    """
    normalized_prediction = normalize_answer(_require_text("prediction", prediction))
    if isinstance(aliases, str | bytes | bytearray | memoryview) or not isinstance(
        aliases, Sequence
    ):
        raise MatchingError(
            f"aliases must be a list or tuple of strings, got {type(aliases).__name__}"
        )
    if len(aliases) == 0:
        raise MatchingError("at least one alias is required")
    normalized_aliases: list[AnswerNormalization] = []
    for index, alias in enumerate(aliases):
        normalized = normalize_answer(_require_text(f"alias {index}", alias))
        _validate_alias(index, normalized)
        normalized_aliases.append(normalized)
    matched = _first_match(normalized_prediction, normalized_aliases)
    return AliasMatchResult(
        rule_version=MATCHING_RULE_VERSION,
        prediction=normalized_prediction,
        aliases=tuple(normalized_aliases),
        is_correct=matched is not None,
        label=CORRECT if matched is not None else INCORRECT,
        matched_alias_index=matched,
    )
