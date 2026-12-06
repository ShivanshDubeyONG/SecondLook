"""Matching-rule sensitivity analysis on the development pilot (``docs/DECISIONS.md`` D34).

Compares the production exact matcher (D29) with three predeclared whole-token
containment candidates. This is development sensitivity analysis only:

- the exact matcher ``nfkc_casefold_unicode_punctuation_articles_v1`` stays the
  only authoritative correctness label, and no candidate rule is selected here;
- the audit used for comparison (D33) is an LLM-assisted exploratory review, not
  human ground truth, and its strata oversample deliberately, so raw audit
  proportions are not overall error rates;
- only the 500 source-train pilot records are used. No validation or test record
  is read.

Every candidate uses the D29 normalization unchanged and tokenizes only with
``normalized_text.split()``. There is no stemming, fuzzy matching, edit distance,
synonym handling, embedding, NLI or external knowledge.

This module imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from secondlook.evaluation import CORRECT, INCORRECT, EvaluationRecord, tie_aware_auroc
from secondlook.matching import MATCHING_RULE_VERSION, match_answer_aliases

__all__ = [
    "ALIAS_IN_PREDICTION",
    "AUROC_DIAGNOSTICS",
    "EXACT",
    "EXACT_DIRECTION",
    "FORWARD",
    "GUARDED",
    "GUARD_MAX_EXTRA_TOKENS",
    "GUARD_MIN_ALNUM_CHARS",
    "PREDICTION_IN_ALIAS",
    "RULES",
    "RULE_DEFINITIONS",
    "SYMMETRIC",
    "AuditRow",
    "InputExpectations",
    "MatchingSensitivityError",
    "PilotItem",
    "RuleResult",
    "analyze",
    "audit_rows",
    "containment_profile",
    "evaluate_rule",
    "evaluate_rules",
    "find_contiguous",
    "parse_position_range",
    "render_markdown",
    "validate_provenance",
]

SENSITIVITY_VERSION: Final = "triviaqa_matching_sensitivity_v1"
ARTIFACT_SCHEMA_VERSION: Final = "secondlook.matching_sensitivity.v1"

EXACT: Final = "exact_v1"
FORWARD: Final = "forward_whole_token_containment_v1"
SYMMETRIC: Final = "symmetric_whole_token_containment_v1"
GUARDED: Final = "guarded_symmetric_whole_token_containment_v1"
RULES: Final = (EXACT, FORWARD, SYMMETRIC, GUARDED)

EXACT_DIRECTION: Final = "exact"
ALIAS_IN_PREDICTION: Final = "alias_in_prediction"
PREDICTION_IN_ALIAS: Final = "prediction_in_alias"
DIRECTIONS: Final = (EXACT_DIRECTION, ALIAS_IN_PREDICTION, PREDICTION_IN_ALIAS)

GUARD_MIN_ALNUM_CHARS: Final = 4
GUARD_MAX_EXTRA_TOKENS: Final = 3

GUARD_NOT_APPLICABLE: Final = "not_applicable"
GUARD_EXACT: Final = "exact_match_not_guarded"
GUARD_PASSED: Final = "passed"
GUARD_NO_CONTAINMENT: Final = "no_containment"
GUARD_TOO_FEW_ALNUM: Final = "rejected_too_few_alphanumeric_characters"
GUARD_TOO_MANY_EXTRA: Final = "rejected_too_many_extra_tokens"
GUARD_BOTH: Final = "rejected_too_few_alphanumeric_characters_and_too_many_extra_tokens"
GUARD_REJECTIONS: Final = (GUARD_TOO_FEW_ALNUM, GUARD_TOO_MANY_EXTRA, GUARD_BOTH)

RULE_DEFINITIONS: Final[Mapping[str, str]] = {
    EXACT: "Production D29 rule: the normalized prediction tokens equal the normalized "
    "tokens of at least one alias.",
    FORWARD: "Exact match, or the complete normalized alias token sequence occurs "
    "contiguously inside the normalized prediction token sequence.",
    SYMMETRIC: "Exact match, or alias tokens occur contiguously inside prediction tokens, "
    "or prediction tokens occur contiguously inside alias tokens.",
    GUARDED: "Exact match always qualifies. Otherwise symmetric contiguous whole-token "
    f"containment, only when the contained sequence has at least {GUARD_MIN_ALNUM_CHARS} "
    "Unicode alphanumeric characters in total and the longer sequence has at most "
    f"{GUARD_MAX_EXTRA_TOKENS} additional tokens.",
}
SHARED_RULE_SEMANTICS: Final = (
    "All rules use the D29 normalization unchanged and tokenize with str.split() on the "
    "normalized text. Containment compares complete tokens, never substrings. Aliases are "
    "validated exactly as match_answer_aliases() does. An empty normalized prediction never "
    "matches. If any alias matches exactly, the first exact alias is reported, so every "
    "exact-correct record keeps the production matched alias; otherwise the first alias in "
    "source order that qualifies under the rule is reported, with the leftmost occurrence "
    "of the contained sequence as its token span."
)

# Single-feature diagnostics: (stored feature, sign, offset); score = sign * value + offset.
# Directions follow the declarations made before the pilot run (D32).
AUROC_DIAGNOSTICS: Final[Mapping[str, tuple[str, float, float]]] = {
    "mean_nll": ("mean_nll", 1.0, 0.0),
    "negative_logprob_p10": ("logprob_p10", -1.0, 0.0),
    "mean_token_entropy": ("mean_token_entropy", 1.0, 0.0),
    "negative_minimum_probability": ("minimum_selected_probability_diagnostic", -1.0, 0.0),
    "sample_semantic_entropy": ("sample_semantic_entropy", 1.0, 0.0),
    "semantic_disagreement": ("dominant_cluster_share", -1.0, 1.0),
    "cluster_count": ("cluster_count", 1.0, 0.0),
}

ACCEPTABLE: Final = "acceptable"
UNACCEPTABLE: Final = "unacceptable"
NOT_BINARY: Final = ("ambiguous", "cannot_determine")

PILOT_EVALUATION_RUN_ID: Final = "0daf2da923fe98b245308145d202969ae1e164089b0d8a50bc0e9946b78d17a6"
AUDIT_SELECTION_ID: Final = "c42205b6a2d626b35a604bc0920f9fbf68277d11d2c0c019ef84b85ba166c477"
AUDIT_DECISIONS_SHA256: Final = "dfabf9be3233d0b38a620e8cf8a30ea7f68ecc39b199e7cf8d13d2a7615b287b"
PROVENANCE_REVIEW_MODE: Final = "llm_assisted_exploratory"
PROVENANCE_KEYS: Final = frozenset(
    {
        "schema_version",
        "audit_selection_id",
        "review_mode",
        "reviewers_by_position",
        "human_ground_truth",
        "ground_truth_statement",
        "external_verification_used",
        "external_verification_statement",
        "decisions_file_sha256",
        "completed_at_utc",
    }
)


class MatchingSensitivityError(Exception):
    """An input identity, hash or record is inconsistent. The analysis stops."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def question_ids_digest(question_ids: Sequence[str]) -> str:
    """SHA-256 of the canonical JSON list of the sorted question IDs."""
    return sha256_text(canonical_json(sorted(question_ids)))


# --- rules ------------------------------------------------------------------------------------


def find_contiguous(needle: Sequence[str], haystack: Sequence[str]) -> int | None:
    """Start of the leftmost contiguous occurrence of ``needle`` in ``haystack`` (whole tokens)."""
    if not needle or len(needle) > len(haystack):
        return None
    width = len(needle)
    for start in range(len(haystack) - width + 1):
        if list(haystack[start : start + width]) == list(needle):
            return start
    return None


def alphanumeric_count(tokens: Sequence[str]) -> int:
    return sum(1 for token in tokens for ch in token if ch.isalnum())


def _guard_reason(alnum: int, extra: int) -> str | None:
    few = alnum < GUARD_MIN_ALNUM_CHARS
    many = extra > GUARD_MAX_EXTRA_TOKENS
    if few and many:
        return GUARD_BOTH
    if few:
        return GUARD_TOO_FEW_ALNUM
    if many:
        return GUARD_TOO_MANY_EXTRA
    return None


@dataclass(frozen=True, slots=True)
class _Containment:
    alias_index: int
    direction: str
    start: int
    contained_tokens: int
    extra_tokens: int
    contained_alnum: int


def _containment(
    index: int, prediction: Sequence[str], alias: Sequence[str], symmetric: bool
) -> _Containment | None:
    if not prediction or len(prediction) == len(alias):
        return None
    if len(alias) < len(prediction):
        start = find_contiguous(alias, prediction)
        direction, shorter, longer = ALIAS_IN_PREDICTION, alias, prediction
    elif symmetric:
        start = find_contiguous(prediction, alias)
        direction, shorter, longer = PREDICTION_IN_ALIAS, prediction, alias
    else:
        return None
    if start is None:
        return None
    return _Containment(
        index,
        direction,
        start,
        len(shorter),
        len(longer) - len(shorter),
        alphanumeric_count(shorter),
    )


@dataclass(frozen=True, slots=True)
class GuardRejection:
    alias_index: int
    direction: str
    contained_token_count: int
    extra_token_count: int
    contained_alphanumeric_chars: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias_index": self.alias_index,
            "direction": self.direction,
            "contained_token_count": self.contained_token_count,
            "extra_token_count": self.extra_token_count,
            "contained_alphanumeric_chars": self.contained_alphanumeric_chars,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class RuleResult:
    """One rule applied to one primary answer and its aliases."""

    rule_version: str
    matched: bool
    alias_index: int | None
    direction: str | None
    normalized_prediction: str
    normalized_alias: str | None
    contained_span: tuple[int, int] | None
    contained_token_count: int | None
    extra_token_count: int | None
    contained_alphanumeric_chars: int | None
    guard: str
    guard_rejections: tuple[GuardRejection, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.rule_version not in RULES:
            raise MatchingSensitivityError(f"unknown rule {self.rule_version!r}")
        details = (
            self.alias_index,
            self.direction,
            self.normalized_alias,
            self.contained_span,
            self.contained_token_count,
            self.extra_token_count,
            self.contained_alphanumeric_chars,
        )
        if self.matched != all(value is not None for value in details) or (
            not self.matched and any(value is not None for value in details)
        ):
            raise MatchingSensitivityError("rule result is internally inconsistent")
        if self.direction is not None and self.direction not in DIRECTIONS:
            raise MatchingSensitivityError(f"unknown direction {self.direction!r}")

    @property
    def label(self) -> str:
        return CORRECT if self.matched else INCORRECT

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "matched": self.matched,
            "label": self.label,
            "alias_index": self.alias_index,
            "direction": self.direction,
            "normalized_prediction": self.normalized_prediction,
            "normalized_alias": self.normalized_alias,
            "contained_span": None if self.contained_span is None else list(self.contained_span),
            "contained_token_count": self.contained_token_count,
            "extra_token_count": self.extra_token_count,
            "contained_alphanumeric_chars": self.contained_alphanumeric_chars,
            "guard": self.guard,
            "guard_rejections": [r.to_dict() for r in self.guard_rejections],
        }


def evaluate_rule(rule: str, prediction: str, aliases: Sequence[str]) -> RuleResult:
    """Apply ``rule``; aliases are validated by ``match_answer_aliases`` (``MatchingError``)."""
    if rule not in RULES:
        raise MatchingSensitivityError(f"unknown rule {rule!r}")
    exact = match_answer_aliases(prediction, aliases)
    normalized = exact.normalized_prediction
    tokens = normalized.split()
    guarded = rule == GUARDED
    if exact.matched_alias_index is not None:
        return RuleResult(
            rule_version=rule,
            matched=True,
            alias_index=exact.matched_alias_index,
            direction=EXACT_DIRECTION,
            normalized_prediction=normalized,
            normalized_alias=exact.normalized_aliases[exact.matched_alias_index],
            contained_span=(0, len(tokens)),
            contained_token_count=len(tokens),
            extra_token_count=0,
            contained_alphanumeric_chars=alphanumeric_count(tokens),
            guard=GUARD_EXACT if guarded else GUARD_NOT_APPLICABLE,
        )
    rejections: list[GuardRejection] = []
    if rule != EXACT:
        for index, alias in enumerate(exact.normalized_aliases):
            found = _containment(index, tokens, alias.split(), symmetric=rule != FORWARD)
            if found is None:
                continue
            if guarded:
                reason = _guard_reason(found.contained_alnum, found.extra_tokens)
                if reason is not None:
                    rejections.append(
                        GuardRejection(
                            index,
                            found.direction,
                            found.contained_tokens,
                            found.extra_tokens,
                            found.contained_alnum,
                            reason,
                        )
                    )
                    continue
            return RuleResult(
                rule_version=rule,
                matched=True,
                alias_index=index,
                direction=found.direction,
                normalized_prediction=normalized,
                normalized_alias=alias,
                contained_span=(found.start, found.start + found.contained_tokens),
                contained_token_count=found.contained_tokens,
                extra_token_count=found.extra_tokens,
                contained_alphanumeric_chars=found.contained_alnum,
                guard=GUARD_PASSED if guarded else GUARD_NOT_APPLICABLE,
                guard_rejections=tuple(rejections),
            )
    if not guarded:
        guard = GUARD_NOT_APPLICABLE
    elif rejections:
        guard = rejections[0].reason
    else:
        guard = GUARD_NO_CONTAINMENT
    return RuleResult(
        rule_version=rule,
        matched=False,
        alias_index=None,
        direction=None,
        normalized_prediction=normalized,
        normalized_alias=None,
        contained_span=None,
        contained_token_count=None,
        extra_token_count=None,
        contained_alphanumeric_chars=None,
        guard=guard,
        guard_rejections=tuple(rejections),
    )


def evaluate_rules(prediction: str, aliases: Sequence[str]) -> dict[str, RuleResult]:
    return {rule: evaluate_rule(rule, prediction, aliases) for rule in RULES}


def containment_profile(prediction: str, aliases: Sequence[str]) -> dict[str, list[int]]:
    """Alias indices in each unguarded containment relation (exact matches excluded)."""
    exact = match_answer_aliases(prediction, aliases)
    tokens = exact.normalized_prediction.split()
    profile: dict[str, list[int]] = {ALIAS_IN_PREDICTION: [], PREDICTION_IN_ALIAS: []}
    for index, alias in enumerate(exact.normalized_aliases):
        found = _containment(index, tokens, alias.split(), symmetric=True)
        if found is not None:
            profile[found.direction].append(index)
    return profile


# --- inputs -----------------------------------------------------------------------------------


def parse_position_range(text: str) -> tuple[int, int]:
    parts = text.split("-")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise MatchingSensitivityError(f"position range {text!r} is not 'first-last'")
    first, last = int(parts[0]), int(parts[1])
    if not 1 <= first <= last:
        raise MatchingSensitivityError(f"position range {text!r} is invalid")
    return first, last


@dataclass(frozen=True, slots=True)
class InputExpectations:
    """Identities every input must have; the analysis stops on any difference."""

    evaluation_run_id: str = PILOT_EVALUATION_RUN_ID
    audit_selection_id: str = AUDIT_SELECTION_ID
    decisions_sha256: str = AUDIT_DECISIONS_SHA256
    record_count: int = 500
    decision_count: int = 80
    reviewer_groups: tuple[tuple[str, str], ...] = (
        ("1-5", "ChatGPT-assisted"),
        ("6-80", "Claude-assisted"),
    )

    def group_of(self, position: int) -> str:
        for positions, reviewer in self.reviewer_groups:
            first, last = parse_position_range(positions)
            if first <= position <= last:
                return f"positions_{positions}_{reviewer}"
        raise MatchingSensitivityError(f"position {position} has no reviewer group")


def validate_provenance(
    provenance: Mapping[str, Any], expectations: InputExpectations, decisions_sha256: str
) -> None:
    """The provenance must state the LLM-assisted split, no ground truth and no verification."""
    if set(provenance) != PROVENANCE_KEYS:
        raise MatchingSensitivityError("provenance has unexpected or missing fields")
    if provenance["audit_selection_id"] != expectations.audit_selection_id:
        raise MatchingSensitivityError("provenance names a different audit selection")
    if provenance["review_mode"] != PROVENANCE_REVIEW_MODE:
        raise MatchingSensitivityError("provenance review mode is not LLM-assisted exploratory")
    if provenance["human_ground_truth"] is not False:
        raise MatchingSensitivityError("provenance must state human_ground_truth is false")
    if provenance["external_verification_used"] is not False:
        raise MatchingSensitivityError("provenance must state no external verification")
    groups = [(g.get("positions"), g.get("reviewer")) for g in provenance["reviewers_by_position"]]
    if groups != list(expectations.reviewer_groups):
        raise MatchingSensitivityError("provenance reviewer split differs from the expected one")
    covered = [
        p
        for positions, _ in expectations.reviewer_groups
        for p in range(parse_position_range(positions)[0], parse_position_range(positions)[1] + 1)
    ]
    if covered != list(range(1, expectations.decision_count + 1)):
        raise MatchingSensitivityError("reviewer groups do not cover every position once")
    if provenance["decisions_file_sha256"] != decisions_sha256:
        raise MatchingSensitivityError("provenance decisions hash differs from the decisions file")
    if decisions_sha256 != expectations.decisions_sha256:
        raise MatchingSensitivityError("decisions file hash differs from the expected hash")


@dataclass(frozen=True, slots=True)
class PilotItem:
    """One pilot record's matching inputs. Contains dataset text; ignored files only."""

    question_id: str
    usable_aliases: tuple[str, ...]
    answer_type: str | None


@dataclass(frozen=True, slots=True)
class AuditRow:
    position: int
    question_id: str
    stratum: str
    automatic_label: str
    judgement: str
    reviewer_group: str


def audit_rows(
    items: Sequence[Any], decisions: Sequence[Any], expectations: InputExpectations
) -> list[AuditRow]:
    """Join selection items (hidden fields) with decisions by audit ordinal."""
    if len(decisions) != expectations.decision_count or len(items) != len(decisions):
        raise MatchingSensitivityError(
            f"expected {expectations.decision_count} decisions for as many items"
        )
    rows = []
    for item, decision in zip(items, decisions, strict=True):
        if item.audit_ordinal != decision.audit_ordinal or item.question_id != decision.question_id:
            raise MatchingSensitivityError("decisions do not follow the selection order")
        position = item.audit_ordinal + 1
        rows.append(
            AuditRow(
                position=position,
                question_id=item.question_id,
                stratum=item.stratum,
                automatic_label=item.automatic_label,
                judgement=decision.judgement,
                reviewer_group=expectations.group_of(position),
            )
        )
    return rows


# --- aggregation ------------------------------------------------------------------------------


def _full_agreement(features: Mapping[str, Any]) -> bool:
    return bool(features["dominant_cluster_share"] == 1.0 and features["cluster_count"] == 1)


def _key(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _distribution(values: Sequence[Any]) -> dict[str, int]:
    return dict(sorted(Counter(_key(v) for v in values).items()))


def _audit_block(rows: Sequence[tuple[AuditRow, RuleResult]]) -> dict[str, Any]:
    binary = [(row, result) for row, result in rows if row.judgement in (ACCEPTABLE, UNACCEPTABLE)]
    pp = sum(1 for r, x in binary if x.matched and r.judgement == ACCEPTABLE)
    pn = sum(1 for r, x in binary if x.matched and r.judgement == UNACCEPTABLE)
    np_ = sum(1 for r, x in binary if not x.matched and r.judgement == ACCEPTABLE)
    nn = sum(1 for r, x in binary if not x.matched and r.judgement == UNACCEPTABLE)
    agreement = pp + nn
    return {
        "items": len(rows),
        "binary_compared": len(binary),
        "agreement": agreement,
        "disagreement": len(binary) - agreement,
        "agreement_rate": agreement / len(binary) if binary else None,
        "candidate_positive": pp + pn,
        "candidate_negative": np_ + nn,
        "candidate_positive_llm_acceptable": pp,
        "candidate_positive_llm_unacceptable": pn,
        "candidate_negative_llm_acceptable": np_,
        "candidate_negative_llm_unacceptable": nn,
        "not_binary": {
            judgement: {
                "items": sum(1 for r, _ in rows if r.judgement == judgement),
                "candidate_positive": sum(
                    1 for r, x in rows if r.judgement == judgement and x.matched
                ),
                "candidate_negative": sum(
                    1 for r, x in rows if r.judgement == judgement and not x.matched
                ),
            }
            for judgement in NOT_BINARY
        },
        "direction_counts": _direction_counts(x for _, x in rows),
        "guard_rejected_items": sum(1 for _, x in rows if x.guard_rejections),
        "guard_rejected_items_unmatched": sum(
            1 for _, x in rows if x.guard_rejections and not x.matched
        ),
    }


def _direction_counts(results: Any) -> dict[str, int]:
    counts = dict.fromkeys(DIRECTIONS, 0)
    for result in results:
        if result.direction is not None:
            counts[result.direction] += 1
    return counts


def _auroc_block(
    complete: Sequence[EvaluationRecord], labels: Mapping[str, bool], exact: Mapping[str, Any]
) -> dict[str, Any]:
    incorrect = sum(1 for r in complete if labels[r.question_id])
    block: dict[str, Any] = {
        "class_counts": {"incorrect": incorrect, "correct": len(complete) - incorrect},
        "features": {},
    }
    for name, (source, sign, offset) in AUROC_DIAGNOSTICS.items():
        pairs = [
            (sign * float(value) + offset, labels[r.question_id])
            for r in complete
            if (value := r.feature_map[source]) is not None
        ]
        auroc = tie_aware_auroc([s for s, _ in pairs], [p for _, p in pairs])
        positives = sum(1 for _, p in pairs if p)
        reason = None
        if auroc is None:
            reason = "no_incorrect_records" if positives == 0 else "no_correct_records"
        reference = exact[name]["auroc"] if exact else auroc
        block["features"][name] = {
            "source_feature": source,
            "score": f"{_key(sign)} * value + {_key(offset)}",
            "n": len(pairs),
            "auroc": auroc,
            "delta_from_exact": None
            if auroc is None or reference is None
            else auroc - float(reference),
            "unavailable_reason": reason,
        }
    return block


def analyze(
    pilot: Mapping[str, PilotItem],
    evaluations: Sequence[EvaluationRecord],
    audit: Sequence[AuditRow],
    *,
    evaluation_run_id: str,
    expectations: InputExpectations,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Aggregate results and per-record details. Only the aggregate may be tracked."""
    if evaluation_run_id != expectations.evaluation_run_id:
        raise MatchingSensitivityError("evaluation run ID differs from the expected run")
    if len(evaluations) != expectations.record_count:
        raise MatchingSensitivityError(
            f"expected {expectations.record_count} evaluation records, got {len(evaluations)}"
        )
    if {r.question_id for r in evaluations} != set(pilot) or len(pilot) != len(evaluations):
        raise MatchingSensitivityError("evaluation records and pilot records differ")
    if any(r.evaluation_run_id != evaluation_run_id for r in evaluations):
        raise MatchingSensitivityError("an evaluation record belongs to another run")
    complete = sorted(
        (r for r in evaluations if r.analysis_status == "complete"), key=lambda r: r.ordinal
    )
    results: dict[str, dict[str, RuleResult]] = {}
    profiles: dict[str, dict[str, list[int]]] = {}
    for record in complete:
        assert record.primary_answer_text is not None
        aliases = pilot[record.question_id].usable_aliases
        rule_results = evaluate_rules(record.primary_answer_text, aliases)
        exact = rule_results[EXACT]
        if (
            exact.label != record.correctness_label
            or exact.alias_index != record.matched_alias_index
        ):
            raise MatchingSensitivityError("exact_v1 does not reproduce a stored ledger label")
        results[record.question_id] = rule_results
        profiles[record.question_id] = containment_profile(record.primary_answer_text, aliases)
    by_id = {r.question_id: r for r in complete}
    for row in audit:
        if row.question_id not in results:
            raise MatchingSensitivityError("an audited record is not a complete pilot record")
        if by_id[row.question_id].correctness_label != row.automatic_label:
            raise MatchingSensitivityError("an audit item's hidden label differs from the ledger")

    full: dict[str, Any] = {}
    aurocs: dict[str, Any] = {}
    risks: dict[str, Any] = {}
    audit_summary: dict[str, Any] = {}
    exact_auroc: dict[str, Any] = {}
    for rule in RULES:
        rule_of = {qid: rr[rule] for qid, rr in results.items()}
        changed = [r for r in complete if rule_of[r.question_id].matched and r.is_incorrect]
        lost = [r for r in complete if not rule_of[r.question_id].matched and not r.is_incorrect]
        if lost:
            raise MatchingSensitivityError(f"{rule} removed an exact match")
        changed_results = [rule_of[r.question_id] for r in changed]
        full[rule] = {
            "complete_records": len(complete),
            "labelled_correct": sum(1 for x in rule_of.values() if x.matched),
            "labelled_incorrect": sum(1 for x in rule_of.values() if not x.matched),
            "changed_from_exact": len(changed),
            "changed_correct_to_incorrect": 0,
            "matched_direction_counts": _direction_counts(rule_of.values()),
            "changed_direction_counts": _direction_counts(changed_results),
            "changed_answer_type_distribution": _distribution(
                [pilot[r.question_id].answer_type for r in changed]
            ),
            "changed_cluster_count_distribution": _distribution(
                [r.feature_map["cluster_count"] for r in changed]
            ),
            "changed_full_agreement": sum(1 for r in changed if _full_agreement(r.feature_map)),
            "changed_primary_truncated": sum(
                1 for r in changed if r.feature_map["primary_is_truncated"] is True
            ),
            "changed_question_ids_sha256": question_ids_digest([r.question_id for r in changed]),
            "guard_rejected_records": sum(1 for x in rule_of.values() if x.guard_rejections),
            "guard_rejected_records_unmatched": sum(
                1 for x in rule_of.values() if x.guard_rejections and not x.matched
            ),
            "guard_rejection_reasons_unmatched": _distribution(
                [x.guard for x in rule_of.values() if x.guard in GUARD_REJECTIONS]
            ),
        }
        labels = {qid: not x.matched for qid, x in rule_of.items()}
        aurocs[rule] = _auroc_block(complete, labels, exact_auroc)
        if rule == EXACT:
            exact_auroc = aurocs[rule]["features"]
        profile_of = {r.question_id: profiles[r.question_id] for r in changed}
        risks[rule] = {
            "changed_records": len(changed),
            "forward_only_containment": sum(
                1
                for p in profile_of.values()
                if p[ALIAS_IN_PREDICTION] and not p[PREDICTION_IN_ALIAS]
            ),
            "reverse_only_containment": sum(
                1
                for p in profile_of.values()
                if p[PREDICTION_IN_ALIAS] and not p[ALIAS_IN_PREDICTION]
            ),
            "both_directions_available": sum(
                1 for p in profile_of.values() if p[PREDICTION_IN_ALIAS] and p[ALIAS_IN_PREDICTION]
            ),
            "single_token_contained_sequence": sum(
                1 for x in changed_results if x.contained_token_count == 1
            ),
            "more_than_three_extra_tokens": sum(
                1 for x in changed_results if (x.extra_token_count or 0) > GUARD_MAX_EXTRA_TOKENS
            ),
            "fewer_than_four_alphanumeric_characters": sum(
                1
                for x in changed_results
                if (x.contained_alphanumeric_chars or 0) < GUARD_MIN_ALNUM_CHARS
            ),
            "exact_incorrect_all_samples_agree": sum(
                1 for r in changed if _full_agreement(r.feature_map)
            ),
            "exact_incorrect_multiple_semantic_clusters": sum(
                1 for r in changed if (r.feature_map["cluster_count"] or 0) > 1
            ),
        }
        joined = [(row, rule_of[row.question_id]) for row in audit]
        audit_summary[rule] = {
            "overall": _audit_block(joined),
            "by_stratum": {
                stratum: _audit_block([(a, x) for a, x in joined if a.stratum == stratum])
                for stratum in sorted({a.stratum for a in audit})
            },
            "by_reviewer_group": {
                group: _audit_block([(a, x) for a, x in joined if a.reviewer_group == group])
                for group in sorted({a.reviewer_group for a in audit}, key=_group_order)
            },
        }

    aggregate = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "sensitivity_version": SENSITIVITY_VERSION,
        "authoritative_matching_rule": MATCHING_RULE_VERSION,
        "authoritative_rule_unchanged": True,
        "candidate_rule_selected": None,
        "rules": dict(RULE_DEFINITIONS),
        "shared_rule_semantics": SHARED_RULE_SEMANTICS,
        "guard": {
            "min_contained_alphanumeric_chars": GUARD_MIN_ALNUM_CHARS,
            "max_extra_tokens": GUARD_MAX_EXTRA_TOKENS,
        },
        "inputs": {
            "evaluation_run_id": evaluation_run_id,
            "audit_selection_id": expectations.audit_selection_id,
            "audit_decisions_sha256": expectations.decisions_sha256,
            "audit_review_mode": PROVENANCE_REVIEW_MODE,
            "audit_reviewer_groups": [list(g) for g in expectations.reviewer_groups],
            "evaluation_records": len(evaluations),
            "complete_records": len(complete),
            "cant_tell_records": len(evaluations) - len(complete),
            "audit_items": len(audit),
        },
        "audit_judgements": _distribution([a.judgement for a in audit]),
        "audit_strata": _distribution([a.stratum for a in audit]),
        "answer_type_distribution_all_complete": _distribution(
            [pilot[r.question_id].answer_type for r in complete]
        ),
        "full_pilot": full,
        "auroc_sensitivity": aurocs,
        "risk_categories_among_changed": risks,
        "audit_comparison": audit_summary,
    }
    audit_of = {a.question_id: a for a in audit}
    details = []
    for record in complete:
        audited = audit_of.get(record.question_id)
        details.append(
            {
                "ordinal": record.ordinal,
                "question_id": record.question_id,
                "answer_type": pilot[record.question_id].answer_type,
                "exact_label": record.correctness_label,
                "cluster_count": record.feature_map["cluster_count"],
                "dominant_cluster_share": record.feature_map["dominant_cluster_share"],
                "primary_is_truncated": record.feature_map["primary_is_truncated"],
                "containment_profile": profiles[record.question_id],
                "audit": None
                if audited is None
                else {
                    "position": audited.position,
                    "stratum": audited.stratum,
                    "judgement": audited.judgement,
                    "reviewer_group": audited.reviewer_group,
                },
                "rules": {rule: results[record.question_id][rule].to_dict() for rule in RULES},
            }
        )
    return aggregate, details


def _group_order(group: str) -> int:
    return int(group.split("_")[1].split("-")[0])


def artifact_bytes(aggregate: Mapping[str, Any], details: Sequence[Mapping[str, Any]]) -> bytes:
    """The ignored detailed artifact. No timestamps: identical inputs give identical bytes."""
    text = json.dumps(
        {"aggregate": aggregate, "records": list(details)},
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


# --- tracked report -----------------------------------------------------------------------------


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _signed(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}"


def _dist(values: Mapping[str, int]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in values.items()) or "none"


AUDIT_COLUMNS: Final = (
    ("agree", "agreement"),
    ("disagree", "disagreement"),
    ("rate", "agreement_rate"),
    ("cand +", "candidate_positive"),
    ("cand -", "candidate_negative"),
    ("+ / acc", "candidate_positive_llm_acceptable"),
    ("+ / unacc", "candidate_positive_llm_unacceptable"),
    ("- / acc", "candidate_negative_llm_acceptable"),
    ("- / unacc", "candidate_negative_llm_unacceptable"),
)


def _audit_table(title_column: str, rows: Sequence[tuple[str, Mapping[str, Any]]]) -> list[str]:
    head = [title_column, "binary n", *(name for name, _ in AUDIT_COLUMNS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, block in rows:
        cells = [label, str(block["binary_compared"])]
        cells += [_f(block[key]) for _, key in AUDIT_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_markdown(aggregate: Mapping[str, Any], artifact_sha256: str) -> str:
    """Aggregate-only tracked report. Contains no question, ID, alias, answer or path."""
    inputs = aggregate["inputs"]
    full = aggregate["full_pilot"]
    audit = aggregate["audit_comparison"]
    lines = [
        "# Matching-rule sensitivity (development data only)",
        "",
        "Generated by `experiments/analyze_matching_sensitivity.py run --write-doc`"
        " (`DECISIONS.md` D34). Aggregate results and rule definitions only.",
        "",
        "> **Read this first.**",
        f"> - The exact matcher `{aggregate['authoritative_matching_rule']}` remains the only"
        " authoritative correctness label. No candidate rule was selected, and no stored"
        " label, analysis or audit decision was changed.",
        "> - The audit used here is an **LLM-assisted exploratory review** ("
        + ", ".join(
            f"positions {positions} {reviewer}"
            for positions, reviewer in inputs["audit_reviewer_groups"]
        )
        + "). It is **not human ground truth**;"
        " counts below are agreement with LLM-assisted judgements, not precision, recall or"
        " verified correctness. The ambiguous and cannot-determine items are kept separate.",
        "> - The audit strata were **deliberately oversampled**. Raw audit proportions are"
        " **not** overall error rates of any rule.",
        "> - Candidate rules were evaluated on **development data only**: the 500 source-train"
        " pilot records. No validation or test record was used.",
        "> - Containment may recover acceptable paraphrases while also introducing false"
        " positives (an answer that contains, or is contained in, an alias without meaning the"
        " same thing). Future human review is required before any primary label changes.",
        "",
        "## Inputs",
        "",
        f"- Evaluation run ID: `{inputs['evaluation_run_id']}`",
        f"- Audit selection ID: `{inputs['audit_selection_id']}`",
        f"- Audit decisions SHA-256: `{inputs['audit_decisions_sha256']}`; review mode"
        f" `{inputs['audit_review_mode']}`",
        f"- Records: {inputs['evaluation_records']} evaluated, {inputs['complete_records']}"
        f" complete, {inputs['cant_tell_records']} can't tell; audit items:"
        f" {inputs['audit_items']}",
        f"- Audit judgements: {_dist(aggregate['audit_judgements'])}",
        f"- Detailed per-record artifact (git-ignored) SHA-256: `{artifact_sha256}`",
        "",
        "## Rules",
        "",
        "| Rule | Definition |",
        "|---|---|",
    ]
    for rule, definition in aggregate["rules"].items():
        lines.append(f"| `{rule}` | {definition} |")
    lines += ["", aggregate["shared_rule_semantics"], ""]
    lines += [
        f"## Audit comparison ({audit[EXACT]['overall']['binary_compared']} binary"
        " LLM-assisted judgements)",
        "",
        "`cand +` / `cand -`: the rule labels the answer correct / incorrect. `acc` / `unacc`:"
        " LLM-assisted acceptable / unacceptable. Agreement is `+ / acc` plus `- / unacc`."
        " The ambiguous item is excluded from these counts and reported separately.",
        "",
    ]
    lines += _audit_table("Rule", [(f"`{rule}`", audit[rule]["overall"]) for rule in RULES])
    lines += ["", "Not-binary judgements, candidate label counts:", ""]
    for rule in RULES:
        nb = audit[rule]["overall"]["not_binary"]
        parts = [
            f"{name} {v['items']} (cand + {v['candidate_positive']}, cand -"
            f" {v['candidate_negative']})"
            for name, v in nb.items()
        ]
        lines.append(f"- `{rule}`: " + "; ".join(parts))
    lines += ["", "### Per stratum", ""]
    for rule in RULES:
        lines += [f"`{rule}`", ""]
        lines += _audit_table("Stratum", list(audit[rule]["by_stratum"].items()))
        lines.append("")
    lines += [
        "### Provenance sensitivity check",
        "",
        "The same counts split by which assistant supported the review.",
        "",
    ]
    for rule in RULES:
        lines += [f"`{rule}`", ""]
        lines += _audit_table("Positions", list(audit[rule]["by_reviewer_group"].items()))
        lines.append("")
    lines += [
        "### Match direction and guard rejections on the 80 audit items",
        "",
        "| Rule | exact | alias_in_prediction | prediction_in_alias | guard-rejected items"
        " | guard-rejected, unmatched |",
        "|---|---|---|---|---|---|",
    ]
    for rule in RULES:
        o = audit[rule]["overall"]
        d = o["direction_counts"]
        lines.append(
            f"| `{rule}` | {d['exact']} | {d['alias_in_prediction']} |"
            f" {d['prediction_in_alias']} | {o['guard_rejected_items']} |"
            f" {o['guard_rejected_items_unmatched']} |"
        )
    lines += [
        "",
        f"## Full pilot ({inputs['evaluation_records']} records)",
        "",
        "| Rule | Correct | Incorrect | Changed from exact | Changed: alias_in_prediction"
        " | Changed: prediction_in_alias | Changed: full agreement | Changed: truncated"
        " | Guard-rejected, unmatched |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rule in RULES:
        f = full[rule]
        d = f["changed_direction_counts"]
        lines.append(
            f"| `{rule}` | {f['labelled_correct']} | {f['labelled_incorrect']} |"
            f" {f['changed_from_exact']} | {d['alias_in_prediction']} |"
            f" {d['prediction_in_alias']} | {f['changed_full_agreement']} |"
            f" {f['changed_primary_truncated']} | {f['guard_rejected_records_unmatched']} |"
        )
    lines += [
        "",
        "No rule changed any exact-correct record to incorrect.",
        "",
        "Answer types of all complete records: "
        f"{_dist(aggregate['answer_type_distribution_all_complete'])}.",
        "",
        "| Rule | Changed: answer types | Changed: cluster counts | Changed-ID digest |",
        "|---|---|---|---|",
    ]
    for rule in RULES:
        f = full[rule]
        lines.append(
            f"| `{rule}` | {_dist(f['changed_answer_type_distribution'])} |"
            f" {_dist(f['changed_cluster_count_distribution'])} |"
            f" `{f['changed_question_ids_sha256'][:16]}…` |"
        )
    lines += [
        "",
        "The changed-ID digest is the SHA-256 of the canonical JSON list of the sorted"
        " changed question IDs (the IDs are kept only in the ignored artifact).",
        "",
        "## Single-feature AUROC under each candidate label",
        "",
        "Label-policy sensitivity, not model selection: no model is fitted and no threshold"
        " is chosen. Positive class: incorrect under the rule. Tie-aware; directions as"
        " declared before the pilot run (D32).",
        "",
    ]
    head = ["Feature", *(f"`{rule}`" for rule in RULES)]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    counts = [
        f"{aurocs['class_counts']['incorrect']} / {aurocs['class_counts']['correct']}"
        for aurocs in (aggregate["auroc_sensitivity"][rule] for rule in RULES)
    ]
    lines.append("| incorrect / correct | " + " | ".join(counts) + " |")
    for name in AUROC_DIAGNOSTICS:
        cells = []
        for rule in RULES:
            value = aggregate["auroc_sensitivity"][rule]["features"][name]
            if value["auroc"] is None:
                cells.append(f"unavailable ({value['unavailable_reason']})")
            elif rule == EXACT:
                cells.append(_f(value["auroc"]))
            else:
                cells.append(f"{_f(value['auroc'])} ({_signed(value['delta_from_exact'])})")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Score definitions: "
        + "; ".join(
            f"`{name}` = {sign:+.0f} x `{source}`" + (f" + {offset:.0f}" if offset else "")
            for name, (source, sign, offset) in AUROC_DIAGNOSTICS.items()
        )
        + ". Values in brackets are the change from the exact-label AUROC.",
        "",
        "## Risk categories among changed records",
        "",
        "Counts of records whose label the rule changes from exact incorrect to correct."
        " Direction categories use every alias, not only the reported one.",
        "",
    ]
    risk_names = list(next(iter(aggregate["risk_categories_among_changed"].values())))
    head = ["Category", *(f"`{rule}`" for rule in RULES)]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name in risk_names:
        cells = [str(aggregate["risk_categories_among_changed"][rule][name]) for rule in RULES]
        lines.append(f"| {name.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limitations",
        "",
        "- Development pilot data (source train split) only; one model, prompt and seed.",
        "- The audit is LLM-assisted and exploratory, with two assistants and no human"
        " second review. Agreement with it is not correctness.",
        "- Audit strata oversample alias-overlap cases on purpose; agreement rates on the 80"
        " items do not estimate any rule's behaviour on the pilot or beyond it.",
        "- The rule definitions were fixed before this analysis; nothing here tunes or selects"
        " them. AUROC differences describe label-policy sensitivity, not feature quality.",
        "- The exact matcher remains authoritative until a human review and a new decision"
        " entry say otherwise.",
        "",
    ]
    return "\n".join(lines)
