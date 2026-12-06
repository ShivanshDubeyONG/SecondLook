"""Blinded, deterministic, resumable manual audit of exact-match labels (``DECISIONS.md`` D33).

A person judges whether each selected primary answer is semantically acceptable
relative to the record's original usable TriviaQA aliases. The audit measures the
quality of the D29 exact matcher's labels on the development pilot. It is not a
model evaluation: it changes no stored analysis, no automatic label and no
labelling policy.

The selection and the decisions are separate, git-ignored JSONL files. Both hold
dataset text, and the decisions hold a person's judgements, so neither may be
tracked. Only the reviewer-facing fields (position, question, primary answer and
usable aliases) are shown before a judgement is saved; the automatic label and the
stratum are revealed only after the decision has been written and read back.

The strata oversample deliberately, so raw counts over the selection are not an
estimate of the matcher's overall error rate. No such estimate is computed here.

This module imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from secondlook.evaluation import (
    CORRECT,
    INCORRECT,
    EvaluationError,
    EvaluationRecord,
    PilotRecord,
    _alias_overlap,
    build_evaluation_record,
)

__all__ = [
    "AUDIT_SELECTION_SEED",
    "AUDIT_SELECTION_VERSION",
    "AUDIT_TOOL_VERSION",
    "BLINDED_FIELDS",
    "JUDGEMENTS",
    "REASON_CODES",
    "STRATA",
    "AuditDecision",
    "AuditItem",
    "AuditSelection",
    "AuditSelectionConfig",
    "AuditSummary",
    "LabelAuditError",
    "build_selection",
    "confirm_against_analyses",
    "load_decisions",
    "load_selection",
    "new_decision",
    "rank_strata",
    "reveal",
    "save_decision",
    "summarize_audit",
    "undo_last_decision",
]

AUDIT_SELECTION_VERSION: Final = "triviaqa_label_audit_v1"
AUDIT_SELECTION_SEED: Final = "secondlook-triviaqa-label-audit-v1"
AUDIT_TOOL_VERSION: Final = "triviaqa_label_audit_tool_v1"
SELECTION_SCHEMA_VERSION: Final = "secondlook.label_audit_selection.v1"
DECISION_SCHEMA_VERSION: Final = "secondlook.label_audit_decision.v1"
SUMMARY_SCHEMA_VERSION: Final = "secondlook.label_audit_summary.v1"
CONTENT_DIGEST_VERSION: Final = "label_audit_content_v1"

ACCEPTABLE: Final = "acceptable"
UNACCEPTABLE: Final = "unacceptable"
AMBIGUOUS: Final = "ambiguous"
CANNOT_DETERMINE: Final = "cannot_determine"
JUDGEMENTS: Final = (ACCEPTABLE, UNACCEPTABLE, AMBIGUOUS, CANNOT_DETERMINE)
JUDGEMENT_DEFINITIONS: Final[Mapping[str, str]] = {
    ACCEPTABLE: "The primary answer is reasonably equivalent to at least one supplied reference "
    "alias, allowing harmless formatting, abbreviation, spelling, word-order or specificity "
    "differences.",
    UNACCEPTABLE: "It is not equivalent, contradicts the references or answers something else.",
    AMBIGUOUS: "The question, prediction or references permit multiple reasonable interpretations.",
    CANNOT_DETERMINE: "The references are insufficient or external factual verification would "
    "be required.",
}

REASON_CODES: Final = (
    "exact_surface_match",
    "containment",
    "abbreviation",
    "acronym",
    "alternate_spelling",
    "punctuation_or_formatting",
    "numeric_format",
    "date_format",
    "word_order",
    "singular_plural",
    "added_detail",
    "missing_detail",
    "synonymous_phrase",
    "reference_alias_gap",
    "prediction_wrong",
    "question_ambiguous",
    "reference_ambiguous",
    "requires_external_verification",
    "other",
)
NOTE_MAX_CHARS: Final = 280

ALIAS_OVERLAP_INCORRECT: Final = "alias_overlap_incorrect"
FULL_AGREEMENT_INCORRECT: Final = "full_agreement_incorrect"
OTHER_INCORRECT: Final = "other_incorrect"
EXACT_CORRECT: Final = "exact_correct"
STRATA: Final = (ALIAS_OVERLAP_INCORRECT, FULL_AGREEMENT_INCORRECT, OTHER_INCORRECT, EXACT_CORRECT)
STRATUM_DEFINITIONS: Final[Mapping[str, str]] = {
    ALIAS_OVERLAP_INCORRECT: "complete analysis labelled incorrect by exact matching whose "
    "normalized primary answer shares a contiguous normalized token run with a usable alias "
    "(the pilot_audit_queue_v1 alias-token-overlap diagnostic)",
    FULL_AGREEMENT_INCORRECT: "complete analysis labelled incorrect, not alias_overlap_incorrect, "
    "with dominant_cluster_share == 1 and cluster_count == 1",
    OTHER_INCORRECT: "complete analysis labelled incorrect that is neither "
    "alias_overlap_incorrect nor full_agreement_incorrect",
    EXACT_CORRECT: "complete analysis labelled correct by exact matching",
}
DEFAULT_REQUESTED_COUNTS: Final = (
    (ALIAS_OVERLAP_INCORRECT, 27),
    (FULL_AGREEMENT_INCORRECT, 25),
    (OTHER_INCORRECT, 13),
    (EXACT_CORRECT, 15),
)
STRATUM_RANKING_RULE: Final = (
    "ascending SHA-256 of canonical JSON {evaluation_run_id, question_id, seed, "
    "selection_version, stratum}, then question ID; the first `requested` are selected"
)
REVIEW_ORDER_RULE: Final = (
    "ascending SHA-256 of canonical JSON {evaluation_run_id, purpose: review_order, "
    "question_id, seed, selection_version}, then question ID"
)
BLINDED_FIELDS: Final = (
    "audit_position",
    "audit_total",
    "question",
    "primary_answer",
    "reference_aliases",
)
LIMITATIONS: Final = (
    "Development pilot data only (source train split); not evaluation evidence.",
    "Strata oversample deliberately; raw counts are not an unweighted estimate of the exact "
    "matcher's overall error rate, and no weighted estimate is computed.",
    "Predicted-risk and judge-path strata (EXPERIMENT_CONTRACT section 9) are not used: no "
    "calibrated risk score and no judge exist yet.",
    "ambiguous and cannot_determine are reported separately and never mapped to a binary label.",
    "One reviewer; judgements are not checked by a second person.",
)

_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_TIMESTAMP: Final = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z")
_UNSAFE_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


class LabelAuditError(Exception):
    """Selection, decisions or inputs are inconsistent. Fails closed; nothing is repaired."""


# --- helpers ----------------------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise LabelAuditError(
            f"value is not canonical-JSON safe: {type(error).__name__}"
        ) from error


def sha256_text(text: str) -> str:
    try:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except UnicodeEncodeError as error:
        raise LabelAuditError("text is not valid UTF-8") from error


def ids_sha256(question_ids: Iterable[str]) -> str:
    """SHA-256 of the canonical JSON list of IDs in the order given (as in D31)."""
    return sha256_text(canonical_json(list(question_ids)))


def _hex64(value: object, name: str) -> None:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise LabelAuditError(f"{name} must be 64 lowercase hex characters")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LabelAuditError(f"{name} must be a non-blank string")
    return value


def _reject_constant(name: str) -> Any:
    raise LabelAuditError(f"non-finite number {name} in JSON")


def _parse_lines(data: bytes, what: str) -> list[dict[str, Any]]:
    """Canonical JSON objects, one per newline-terminated line; anything else is malformed."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise LabelAuditError(f"{what} is not valid UTF-8") from error
    if not text:
        return []
    if not text.endswith("\n") or "\r" in text:
        raise LabelAuditError(f"{what} is malformed: lines must end with a single LF")
    objects = []
    for number, line in enumerate(text[:-1].split("\n"), 1):
        try:
            value = json.loads(line, parse_constant=_reject_constant)
        except json.JSONDecodeError as error:
            raise LabelAuditError(f"{what} line {number} is not JSON") from error
        if not isinstance(value, dict) or canonical_json(value) != line:
            raise LabelAuditError(f"{what} line {number} is not a canonical JSON object (edited?)")
        objects.append(value)
    return objects


def _exact_keys(data: Mapping[str, Any], expected: Iterable[str], what: str) -> None:
    if set(data) != set(expected):
        raise LabelAuditError(f"{what} has unexpected or missing fields")


def write_atomic(path: Path, data: bytes) -> None:
    """Write to a temporary file in the same directory, fsync, then rename into place."""
    if not path.parent.is_dir():
        raise LabelAuditError("the output directory does not exist")
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def safe_display(text: str) -> str:
    """Escape control, format and line-separator characters so dataset text cannot drive
    the terminal. Display only; stored text is never changed."""
    if not text:
        return "(empty)"
    return "".join(
        f"\\u{ord(ch):04x}" if unicodedata.category(ch) in _UNSAFE_CATEGORIES else ch for ch in text
    )


# --- configuration ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AuditSelectionConfig:
    """Selection version, seed and requested count per stratum (fixed stratum order)."""

    selection_version: str = AUDIT_SELECTION_VERSION
    seed: str = AUDIT_SELECTION_SEED
    requested_counts: tuple[tuple[str, int], ...] = DEFAULT_REQUESTED_COUNTS

    def __post_init__(self) -> None:
        if self.selection_version != AUDIT_SELECTION_VERSION:
            raise LabelAuditError(f"only {AUDIT_SELECTION_VERSION} is implemented")
        if _text(self.seed, "seed") != self.seed.strip():
            raise LabelAuditError("seed must not have outer whitespace")
        if tuple(name for name, _ in self.requested_counts) != STRATA:
            raise LabelAuditError(f"requested counts must name the strata {STRATA} in order")
        if any(type(count) is not int or count < 1 for _, count in self.requested_counts):
            raise LabelAuditError("requested counts must be positive integers")

    @property
    def requested(self) -> dict[str, int]:
        return dict(self.requested_counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selection_version": self.selection_version,
            "seed": self.seed,
            "strata": [
                {"name": name, "definition": STRATUM_DEFINITIONS[name], "requested": count}
                for name, count in self.requested_counts
            ],
            "stratum_ranking": STRATUM_RANKING_RULE,
            "review_order": REVIEW_ORDER_RULE,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditSelectionConfig:
        _exact_keys(
            data,
            ("selection_version", "seed", "strata", "stratum_ranking", "review_order"),
            "selection config",
        )
        strata = data["strata"]
        if not isinstance(strata, list) or not all(isinstance(s, dict) for s in strata):
            raise LabelAuditError("selection config strata are malformed")
        config = cls(
            selection_version=data["selection_version"],
            seed=data["seed"],
            requested_counts=tuple((s.get("name"), s.get("requested")) for s in strata),
        )
        if config.to_dict() != dict(data):
            raise LabelAuditError("selection config definitions differ from this tool version")
        return config


# --- strata and ranking -------------------------------------------------------------------------


def stratum_of(record: EvaluationRecord, usable_aliases: Sequence[str]) -> str | None:
    """The one stratum a ledger record belongs to; ``None`` for ``cant_tell``."""
    if record.analysis_status != "complete":
        return None
    if record.correctness_label == CORRECT:
        return EXACT_CORRECT
    if record.correctness_label != INCORRECT or record.primary_answer_text is None:
        raise LabelAuditError("a complete record needs an exact label and a primary answer")
    if _alias_overlap(record.primary_answer_text, usable_aliases):
        return ALIAS_OVERLAP_INCORRECT
    features = record.feature_map
    if features["dominant_cluster_share"] == 1.0 and features["cluster_count"] == 1:
        return FULL_AGREEMENT_INCORRECT
    return OTHER_INCORRECT


def _stratum_rank_digest(
    config: AuditSelectionConfig, run_id: str, stratum: str, question_id: str
) -> str:
    return sha256_text(
        canonical_json(
            {
                "selection_version": config.selection_version,
                "seed": config.seed,
                "evaluation_run_id": run_id,
                "stratum": stratum,
                "question_id": question_id,
            }
        )
    )


def _review_digest(config: AuditSelectionConfig, run_id: str, question_id: str) -> str:
    return sha256_text(
        canonical_json(
            {
                "purpose": "review_order",
                "selection_version": config.selection_version,
                "seed": config.seed,
                "evaluation_run_id": run_id,
                "question_id": question_id,
            }
        )
    )


def audit_item_id(config: AuditSelectionConfig, run_id: str, question_id: str) -> str:
    """Opaque item ID: reveals neither the question ID nor the stratum."""
    return sha256_text(
        canonical_json(
            {
                "purpose": "audit_item_id",
                "selection_version": config.selection_version,
                "seed": config.seed,
                "evaluation_run_id": run_id,
                "question_id": question_id,
            }
        )
    )


def content_digest(question: str, primary_answer_text: str, usable_aliases: Sequence[str]) -> str:
    """Digest of exactly the blinded content the reviewer judges."""
    return sha256_text(
        canonical_json(
            {
                "content_digest_version": CONTENT_DIGEST_VERSION,
                "question": question,
                "primary_answer_text": primary_answer_text,
                "usable_aliases": list(usable_aliases),
            }
        )
    )


def _check_inputs(
    run_id: str,
    pilot_records: Sequence[PilotRecord],
    evaluation_records: Sequence[EvaluationRecord],
) -> dict[str, PilotRecord]:
    pilot = {r.question_id: r for r in pilot_records}
    if len(pilot) != len(pilot_records):
        raise LabelAuditError("pilot question IDs are not unique")
    seen: set[str] = set()
    for record in evaluation_records:
        if record.evaluation_run_id != run_id:
            raise LabelAuditError("a ledger record belongs to a different evaluation run")
        source = pilot.get(record.question_id)
        if source is None or source.ordinal != record.ordinal:
            raise LabelAuditError("a ledger record does not match the pilot")
        if record.question_id in seen:
            raise LabelAuditError("the ledger has a duplicate question ID")
        seen.add(record.question_id)
    if seen != set(pilot):
        raise LabelAuditError("the ledger does not cover exactly the pilot records")
    return pilot


def rank_strata(
    config: AuditSelectionConfig,
    run_id: str,
    pilot_records: Sequence[PilotRecord],
    evaluation_records: Sequence[EvaluationRecord],
) -> dict[str, list[EvaluationRecord]]:
    """Every eligible record per stratum, in selection rank order. Input order is irrelevant."""
    pilot = _check_inputs(run_id, pilot_records, evaluation_records)
    ranked: dict[str, list[EvaluationRecord]] = {name: [] for name in STRATA}
    for record in evaluation_records:
        stratum = stratum_of(record, pilot[record.question_id].usable_aliases)
        if stratum is not None:
            ranked[stratum].append(record)
    return {
        stratum: sorted(
            members,
            key=lambda r: (
                _stratum_rank_digest(config, run_id, stratum, r.question_id),
                r.question_id,
            ),
        )
        for stratum, members in ranked.items()
    }


def confirm_against_analyses(
    run_id: str,
    pilot_records: Sequence[PilotRecord],
    evaluation_records: Sequence[EvaluationRecord],
    stored_result: Callable[[str], Mapping[str, Any] | None],
) -> None:
    """Every ledger record must reproduce exactly from its stored (authoritative) analysis."""
    pilot = _check_inputs(run_id, pilot_records, evaluation_records)
    for record in evaluation_records:
        result = stored_result(record.analysis_id)
        if result is None:
            raise LabelAuditError("a ledger record has no stored analysis")
        try:
            rebuilt = build_evaluation_record(run_id, pilot[record.question_id], result)
        except (EvaluationError, KeyError, TypeError) as error:
            raise LabelAuditError("a stored analysis cannot be relabelled") from error
        if rebuilt != record:
            raise LabelAuditError("a ledger record does not reproduce from its stored analysis")


# --- items and selection ------------------------------------------------------------------------


_ITEM_FIELDS: Final = (
    "kind",
    "audit_ordinal",
    "audit_item_id",
    "question_id",
    "question",
    "primary_answer_text",
    "usable_aliases",
    "content_digest",
    "pilot_ordinal",
    "analysis_id",
    "hidden_until_decided",
)


@dataclass(frozen=True, slots=True)
class AuditItem:
    """One selected record. Holds dataset text and hidden fields; ignored files only."""

    audit_ordinal: int
    audit_item_id: str
    question_id: str
    question: str
    primary_answer_text: str
    usable_aliases: tuple[str, ...]
    content_digest: str
    pilot_ordinal: int
    analysis_id: str
    stratum: str
    stratum_rank: int
    automatic_label: str

    def __post_init__(self) -> None:
        for name in ("audit_ordinal", "pilot_ordinal", "stratum_rank"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise LabelAuditError(f"{name} must be a non-negative integer")
        _text(self.question_id, "question_id")
        _text(self.question, "question")
        if not isinstance(self.primary_answer_text, str):
            raise LabelAuditError("primary_answer_text must be a string")
        if (
            not isinstance(self.usable_aliases, tuple)
            or not self.usable_aliases
            or not all(isinstance(a, str) and a.strip() for a in self.usable_aliases)
        ):
            raise LabelAuditError("usable_aliases must be a non-empty tuple of strings")
        for name in ("audit_item_id", "content_digest", "analysis_id"):
            _hex64(getattr(self, name), name)
        if self.content_digest != content_digest(
            self.question, self.primary_answer_text, self.usable_aliases
        ):
            raise LabelAuditError("item content does not match its content digest")
        if self.stratum not in STRATA:
            raise LabelAuditError("unknown stratum")
        if self.automatic_label not in (CORRECT, INCORRECT):
            raise LabelAuditError("unknown automatic label")
        if (self.stratum == EXACT_CORRECT) != (self.automatic_label == CORRECT):
            raise LabelAuditError("stratum and automatic label disagree")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "item",
            "audit_ordinal": self.audit_ordinal,
            "audit_item_id": self.audit_item_id,
            "question_id": self.question_id,
            "question": self.question,
            "primary_answer_text": self.primary_answer_text,
            "usable_aliases": list(self.usable_aliases),
            "content_digest": self.content_digest,
            "pilot_ordinal": self.pilot_ordinal,
            "analysis_id": self.analysis_id,
            "hidden_until_decided": {
                "stratum": self.stratum,
                "stratum_rank": self.stratum_rank,
                "automatic_exact_match_label": self.automatic_label,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditItem:
        _exact_keys(data, _ITEM_FIELDS, "selection item")
        hidden = data["hidden_until_decided"]
        if not isinstance(hidden, dict):
            raise LabelAuditError("selection item hidden fields are malformed")
        _exact_keys(hidden, ("stratum", "stratum_rank", "automatic_exact_match_label"), "item")
        aliases = data["usable_aliases"]
        if not isinstance(aliases, list):
            raise LabelAuditError("usable_aliases must be a list")
        return cls(
            audit_ordinal=data["audit_ordinal"],
            audit_item_id=data["audit_item_id"],
            question_id=data["question_id"],
            question=data["question"],
            primary_answer_text=data["primary_answer_text"],
            usable_aliases=tuple(aliases),
            content_digest=data["content_digest"],
            pilot_ordinal=data["pilot_ordinal"],
            analysis_id=data["analysis_id"],
            stratum=hidden["stratum"],
            stratum_rank=hidden["stratum_rank"],
            automatic_label=hidden["automatic_exact_match_label"],
        )


@dataclass(frozen=True, slots=True)
class StratumCount:
    name: str
    eligible: int
    requested: int
    selected: int

    @property
    def shortfall(self) -> int:
        return max(0, self.requested - self.eligible)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "eligible": self.eligible,
            "requested": self.requested,
            "selected": self.selected,
            "shortfall": self.shortfall,
        }


@dataclass(frozen=True, slots=True)
class AuditSelection:
    """The ordered audit items plus the identity of everything they were drawn from."""

    config: AuditSelectionConfig
    evaluation_run_id: str
    pilot_ordered_question_ids_sha256: str
    pilot_membership_sha256: str
    items: tuple[AuditItem, ...]
    strata_counts: tuple[StratumCount, ...]
    excluded_cant_tell: int

    def __post_init__(self) -> None:
        _text(self.evaluation_run_id, "evaluation_run_id")
        _hex64(self.pilot_ordered_question_ids_sha256, "pilot ordered-ID digest")
        _hex64(self.pilot_membership_sha256, "pilot membership digest")
        if type(self.excluded_cant_tell) is not int or self.excluded_cant_tell < 0:
            raise LabelAuditError("excluded_cant_tell must be a non-negative integer")
        if not self.items:
            raise LabelAuditError("a selection needs at least one item")
        if [i.audit_ordinal for i in self.items] != list(range(len(self.items))):
            raise LabelAuditError("audit ordinals must run 0, 1, 2, ...")
        if len({i.question_id for i in self.items}) != len(self.items):
            raise LabelAuditError("a question appears more than once in the selection")
        for item in self.items:
            expected_id = audit_item_id(self.config, self.evaluation_run_id, item.question_id)
            if item.audit_item_id != expected_id:
                raise LabelAuditError("an audit item ID does not match its question")
        review = sorted(
            self.items,
            key=lambda i: (
                _review_digest(self.config, self.evaluation_run_id, i.question_id),
                i.question_id,
            ),
        )
        if review != list(self.items):
            raise LabelAuditError("items are not in the deterministic review order")
        if tuple(c.name for c in self.strata_counts) != STRATA:
            raise LabelAuditError("strata counts must name every stratum in order")
        requested = self.config.requested
        for count in self.strata_counts:
            members = sorted(
                (i for i in self.items if i.stratum == count.name), key=lambda i: i.stratum_rank
            )
            if count.requested != requested[count.name] or count.selected != len(members):
                raise LabelAuditError("strata counts disagree with the items")
            if count.selected != min(count.requested, count.eligible):
                raise LabelAuditError("a stratum was not filled to min(requested, eligible)")
            if [i.stratum_rank for i in members] != list(range(len(members))):
                raise LabelAuditError("selected stratum ranks must be the top-ranked candidates")
            digests = [
                _stratum_rank_digest(self.config, self.evaluation_run_id, count.name, i.question_id)
                for i in members
            ]
            if [(d, i.question_id) for d, i in zip(digests, members, strict=True)] != sorted(
                (d, i.question_id) for d, i in zip(digests, members, strict=True)
            ):
                raise LabelAuditError("stratum ranks disagree with the ranking digests")

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def ordered_selected_question_ids_sha256(self) -> str:
        return ids_sha256(i.question_id for i in self.items)

    @property
    def selected_membership_sha256(self) -> str:
        return ids_sha256(sorted(i.question_id for i in self.items))

    def identity_dict(self) -> dict[str, Any]:
        config = self.config.to_dict()
        return {
            "selection_version": config["selection_version"],
            "seed": config["seed"],
            "evaluation_run_id": self.evaluation_run_id,
            "pilot_ordered_question_ids_sha256": self.pilot_ordered_question_ids_sha256,
            "pilot_membership_sha256": self.pilot_membership_sha256,
            "strata": config["strata"],
            "stratum_ranking": config["stratum_ranking"],
            "review_order": config["review_order"],
            "ordered_selected_question_ids_sha256": self.ordered_selected_question_ids_sha256,
            "selected_membership_sha256": self.selected_membership_sha256,
        }

    @property
    def audit_selection_id(self) -> str:
        return sha256_text(canonical_json(self.identity_dict()))

    def header_dict(self) -> dict[str, Any]:
        """Selection metadata. Contains no question ID, question, alias or answer."""
        return {
            "kind": "selection_header",
            "selection_schema_version": SELECTION_SCHEMA_VERSION,
            "audit_selection_id": self.audit_selection_id,
            "selection": self.config.to_dict(),
            "evaluation_run_id": self.evaluation_run_id,
            "pilot_ordered_question_ids_sha256": self.pilot_ordered_question_ids_sha256,
            "pilot_membership_sha256": self.pilot_membership_sha256,
            "ordered_selected_question_ids_sha256": self.ordered_selected_question_ids_sha256,
            "selected_membership_sha256": self.selected_membership_sha256,
            "item_count": self.total,
            "strata_counts": [c.to_dict() for c in self.strata_counts],
            "excluded_cant_tell": self.excluded_cant_tell,
        }

    def to_jsonl(self) -> bytes:
        lines = [self.header_dict(), *(i.to_dict() for i in self.items)]
        return "".join(canonical_json(line) + "\n" for line in lines).encode("utf-8")

    @classmethod
    def from_jsonl(cls, data: bytes) -> AuditSelection:
        lines = _parse_lines(data, "selection")
        if not lines or lines[0].get("kind") != "selection_header":
            raise LabelAuditError("selection has no header")
        header = lines[0]
        if header.get("selection_schema_version") != SELECTION_SCHEMA_VERSION:
            raise LabelAuditError("unsupported selection schema version")
        try:
            counts = tuple(
                StratumCount(c["name"], c["eligible"], c["requested"], c["selected"])
                for c in header["strata_counts"]
            )
            selection = cls(
                config=AuditSelectionConfig.from_dict(header["selection"]),
                evaluation_run_id=header["evaluation_run_id"],
                pilot_ordered_question_ids_sha256=header["pilot_ordered_question_ids_sha256"],
                pilot_membership_sha256=header["pilot_membership_sha256"],
                items=tuple(AuditItem.from_dict(line) for line in lines[1:]),
                strata_counts=counts,
                excluded_cant_tell=header["excluded_cant_tell"],
            )
        except (KeyError, TypeError) as error:
            raise LabelAuditError("selection is malformed") from error
        if selection.header_dict() != header:
            raise LabelAuditError("selection header does not match its items (edited?)")
        return selection


def build_selection(
    config: AuditSelectionConfig,
    *,
    evaluation_run_id: str,
    pilot_ordered_question_ids_sha256: str,
    pilot_membership_sha256: str,
    pilot_records: Sequence[PilotRecord],
    evaluation_records: Sequence[EvaluationRecord],
) -> AuditSelection:
    """Rank each stratum, take the top ``requested`` (all if fewer), order for review.

    A short stratum keeps every eligible record and reports the shortfall; it is never
    filled from another stratum.
    """
    pilot = {r.question_id: r for r in pilot_records}
    ranked = rank_strata(config, evaluation_run_id, pilot_records, evaluation_records)
    chosen: list[tuple[str, int, EvaluationRecord]] = []
    counts = []
    for stratum, requested in config.requested_counts:
        members = ranked[stratum][:requested]
        chosen.extend((stratum, rank, record) for rank, record in enumerate(members))
        counts.append(StratumCount(stratum, len(ranked[stratum]), requested, len(members)))
    chosen.sort(
        key=lambda c: (
            _review_digest(config, evaluation_run_id, c[2].question_id),
            c[2].question_id,
        )
    )
    items = []
    for ordinal, (stratum, rank, record) in enumerate(chosen):
        source = pilot[record.question_id]
        assert record.primary_answer_text is not None and record.correctness_label is not None
        items.append(
            AuditItem(
                audit_ordinal=ordinal,
                audit_item_id=audit_item_id(config, evaluation_run_id, record.question_id),
                question_id=record.question_id,
                question=source.question,
                primary_answer_text=record.primary_answer_text,
                usable_aliases=tuple(source.usable_aliases),
                content_digest=content_digest(
                    source.question, record.primary_answer_text, source.usable_aliases
                ),
                pilot_ordinal=record.ordinal,
                analysis_id=record.analysis_id,
                stratum=stratum,
                stratum_rank=rank,
                automatic_label=record.correctness_label,
            )
        )
    return AuditSelection(
        config=config,
        evaluation_run_id=evaluation_run_id,
        pilot_ordered_question_ids_sha256=pilot_ordered_question_ids_sha256,
        pilot_membership_sha256=pilot_membership_sha256,
        items=tuple(items),
        strata_counts=tuple(counts),
        excluded_cant_tell=sum(1 for r in evaluation_records if r.analysis_status != "complete"),
    )


def load_selection(path: Path) -> AuditSelection:
    if not path.is_file():
        raise LabelAuditError("no audit selection found; run build-selection first")
    return AuditSelection.from_jsonl(path.read_bytes())


def legacy_queue_checks(
    ranked: Mapping[str, Sequence[EvaluationRecord]], queue: Sequence[Mapping[str, Any]]
) -> dict[str, bool]:
    """Consistency with the D32 queue (``pilot_audit_queue_v1``). Never used for review."""
    by_stratum: dict[str, set[str]] = {}
    for entry in queue:
        for stratum in entry["strata"]:
            by_stratum.setdefault(stratum, set()).add(entry["question_id"])
    population = {name: {r.question_id for r in ranked[name]} for name in STRATA}
    labels = {r.question_id: r.correctness_label for members in ranked.values() for r in members}
    overlap = population[ALIAS_OVERLAP_INCORRECT]
    agreement = population[FULL_AGREEMENT_INCORRECT]
    return {
        "legacy_alias_overlap_equals_alias_overlap_population": by_stratum.get(
            "incorrect_alias_token_overlap", set()
        )
        == overlap,
        "legacy_full_agreement_within_alias_overlap_or_full_agreement": by_stratum.get(
            "incorrect_full_agreement", set()
        )
        <= overlap | agreement,
        "legacy_labels_match_ledger": all(
            labels.get(entry["question_id"]) == entry["correctness_label"] for entry in queue
        ),
    }


# --- judgements, reason codes, notes ------------------------------------------------------------


def parse_judgement(text: str) -> str:
    """A judgement from its menu number (1-4) or its exact name."""
    value = text.strip()
    if value.isdigit() and 1 <= int(value) <= len(JUDGEMENTS):
        return JUDGEMENTS[int(value) - 1]
    if value in JUDGEMENTS:
        return value
    raise LabelAuditError(f"unknown judgement; choose 1-{len(JUDGEMENTS)} or a name")


def normalize_reason_codes(codes: Iterable[str]) -> tuple[str, ...]:
    """Valid, distinct codes in vocabulary order."""
    values = list(codes)
    for code in values:
        if not isinstance(code, str) or code not in REASON_CODES:
            raise LabelAuditError("unknown reason code")
    if len(set(values)) != len(values):
        raise LabelAuditError("a reason code is repeated")
    return tuple(sorted(values, key=REASON_CODES.index))


def parse_reason_codes(text: str) -> tuple[str, ...]:
    """Zero or more codes by menu number (1-based) or name, separated by commas or spaces."""
    codes = []
    for token in re.split(r"[,\s]+", text.strip()):
        if not token:
            continue
        if token.isdigit() and 1 <= int(token) <= len(REASON_CODES):
            codes.append(REASON_CODES[int(token) - 1])
        elif token in REASON_CODES:
            codes.append(token)
        else:
            raise LabelAuditError(f"unknown reason code {safe_display(token[:40])!r}")
    return normalize_reason_codes(codes)


def validate_note(note: str | None) -> str | None:
    """One short line of safe text, stripped; blank means no note."""
    if note is None:
        return None
    if not isinstance(note, str):
        raise LabelAuditError("a note must be a string")
    value = note.strip()
    if not value:
        return None
    if len(value) > NOTE_MAX_CHARS:
        raise LabelAuditError(f"a note may have at most {NOTE_MAX_CHARS} characters")
    if any(unicodedata.category(ch) in _UNSAFE_CATEGORIES for ch in value):
        raise LabelAuditError("a note must not contain control, format or line-break characters")
    return value


# --- decisions ----------------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def format_timestamp(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise LabelAuditError("review timestamps must be timezone-aware")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


_DECISION_FIELDS: Final = (
    "decision_schema_version",
    "audit_tool_version",
    "audit_selection_id",
    "evaluation_run_id",
    "decision_sequence",
    "audit_ordinal",
    "audit_item_id",
    "question_id",
    "content_digest",
    "judgement",
    "reason_codes",
    "note",
    "reviewed_at",
    "previous_decision_sha256",
    "decision_sha256",
)


@dataclass(frozen=True, slots=True)
class AuditDecision:
    """One saved judgement. Each decision chains to the previous one and seals itself."""

    audit_selection_id: str
    evaluation_run_id: str
    decision_sequence: int
    audit_ordinal: int
    audit_item_id: str
    question_id: str
    content_digest: str
    judgement: str
    reason_codes: tuple[str, ...]
    note: str | None
    reviewed_at: str
    previous_decision_sha256: str
    audit_tool_version: str = AUDIT_TOOL_VERSION

    def __post_init__(self) -> None:
        for name in ("audit_selection_id", "audit_item_id", "content_digest"):
            _hex64(getattr(self, name), name)
        _hex64(self.previous_decision_sha256, "previous_decision_sha256")
        _text(self.evaluation_run_id, "evaluation_run_id")
        _text(self.question_id, "question_id")
        for name in ("decision_sequence", "audit_ordinal"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise LabelAuditError(f"{name} must be a non-negative integer")
        if self.judgement not in JUDGEMENTS:
            raise LabelAuditError("unknown judgement")
        if (
            not isinstance(self.reason_codes, tuple)
            or normalize_reason_codes(self.reason_codes) != self.reason_codes
        ):
            raise LabelAuditError("reason codes must be distinct, valid and in vocabulary order")
        if validate_note(self.note) != self.note:
            raise LabelAuditError("note is not in normalized form")
        if not isinstance(self.reviewed_at, str) or not _TIMESTAMP.fullmatch(self.reviewed_at):
            raise LabelAuditError(
                "reviewed_at must be a UTC timestamp like 2026-01-01T00:00:00.000000Z"
            )
        if self.audit_tool_version != AUDIT_TOOL_VERSION:
            raise LabelAuditError("decision was written by a different audit tool version")

    def _body(self) -> dict[str, Any]:
        return {
            "decision_schema_version": DECISION_SCHEMA_VERSION,
            "audit_tool_version": self.audit_tool_version,
            "audit_selection_id": self.audit_selection_id,
            "evaluation_run_id": self.evaluation_run_id,
            "decision_sequence": self.decision_sequence,
            "audit_ordinal": self.audit_ordinal,
            "audit_item_id": self.audit_item_id,
            "question_id": self.question_id,
            "content_digest": self.content_digest,
            "judgement": self.judgement,
            "reason_codes": list(self.reason_codes),
            "note": self.note,
            "reviewed_at": self.reviewed_at,
            "previous_decision_sha256": self.previous_decision_sha256,
        }

    @property
    def decision_sha256(self) -> str:
        return sha256_text(canonical_json(self._body()))

    def to_dict(self) -> dict[str, Any]:
        return {**self._body(), "decision_sha256": self.decision_sha256}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditDecision:
        _exact_keys(data, _DECISION_FIELDS, "decision")
        if data["decision_schema_version"] != DECISION_SCHEMA_VERSION:
            raise LabelAuditError("unsupported decision schema version")
        codes = data["reason_codes"]
        if not isinstance(codes, list):
            raise LabelAuditError("reason codes must be a list")
        decision = cls(
            audit_selection_id=data["audit_selection_id"],
            evaluation_run_id=data["evaluation_run_id"],
            decision_sequence=data["decision_sequence"],
            audit_ordinal=data["audit_ordinal"],
            audit_item_id=data["audit_item_id"],
            question_id=data["question_id"],
            content_digest=data["content_digest"],
            judgement=data["judgement"],
            reason_codes=tuple(codes),
            note=data["note"],
            reviewed_at=data["reviewed_at"],
            previous_decision_sha256=data["previous_decision_sha256"],
            audit_tool_version=data["audit_tool_version"],
        )
        if decision.decision_sha256 != data["decision_sha256"]:
            raise LabelAuditError("a decision does not match its own digest (edited?)")
        return decision


def validate_decision_history(
    selection: AuditSelection, decisions: Sequence[AuditDecision]
) -> None:
    """Decisions must be the selection's items in review order, chained, unedited."""
    if len(decisions) > selection.total:
        raise LabelAuditError("more decisions than selected items")
    previous = selection.audit_selection_id
    seen: set[int] = set()
    for sequence, decision in enumerate(decisions):
        if decision.audit_selection_id != selection.audit_selection_id:
            raise LabelAuditError("a decision belongs to a different audit selection")
        if decision.evaluation_run_id != selection.evaluation_run_id:
            raise LabelAuditError("a decision belongs to a different evaluation run")
        if decision.decision_sequence != sequence:
            raise LabelAuditError("decision sequence numbers are not 0, 1, 2, ...")
        if decision.audit_ordinal in seen:
            raise LabelAuditError("duplicate decision for one audit ordinal")
        seen.add(decision.audit_ordinal)
        if decision.audit_ordinal != sequence:
            raise LabelAuditError("decisions are not in review order")
        item = selection.items[sequence]
        if (decision.audit_item_id, decision.question_id) != (item.audit_item_id, item.question_id):
            raise LabelAuditError("a decision does not match its audit item")
        if decision.content_digest != item.content_digest:
            raise LabelAuditError("a decision's content digest differs from the selected item")
        if decision.previous_decision_sha256 != previous:
            raise LabelAuditError("decision history chain is broken (edited or reordered?)")
        previous = decision.decision_sha256


def decisions_to_bytes(decisions: Sequence[AuditDecision]) -> bytes:
    return "".join(canonical_json(d.to_dict()) + "\n" for d in decisions).encode("utf-8")


def parse_decisions(data: bytes) -> list[AuditDecision]:
    try:
        return [AuditDecision.from_dict(line) for line in _parse_lines(data, "decision file")]
    except (KeyError, TypeError) as error:
        raise LabelAuditError("decision file is malformed") from error


def load_decisions(path: Path, selection: AuditSelection) -> list[AuditDecision]:
    """Read and fully validate the decision history; a missing file means none yet."""
    if not path.exists():
        return []
    decisions = parse_decisions(path.read_bytes())
    validate_decision_history(selection, decisions)
    return decisions


def new_decision(
    selection: AuditSelection,
    decisions: Sequence[AuditDecision],
    *,
    judgement: str,
    reason_codes: Iterable[str] = (),
    note: str | None = None,
    clock: Callable[[], datetime] = _utc_now,
) -> AuditDecision:
    """The decision for the next unreviewed item."""
    sequence = len(decisions)
    if sequence >= selection.total:
        raise LabelAuditError("every selected item already has a decision")
    item = selection.items[sequence]
    return AuditDecision(
        audit_selection_id=selection.audit_selection_id,
        evaluation_run_id=selection.evaluation_run_id,
        decision_sequence=sequence,
        audit_ordinal=item.audit_ordinal,
        audit_item_id=item.audit_item_id,
        question_id=item.question_id,
        content_digest=item.content_digest,
        judgement=judgement,
        reason_codes=normalize_reason_codes(reason_codes),
        note=validate_note(note),
        reviewed_at=format_timestamp(clock()),
        previous_decision_sha256=(
            decisions[-1].decision_sha256 if decisions else selection.audit_selection_id
        ),
    )


def save_decision(
    path: Path, selection: AuditSelection, decision: AuditDecision
) -> list[AuditDecision]:
    """Append one decision by atomic replacement, then read it back. Returns the history."""
    current = load_decisions(path, selection)
    if decision.decision_sequence != len(current):
        raise LabelAuditError("this is not the next decision (duplicate or out of order)")
    updated = [*current, decision]
    validate_decision_history(selection, updated)
    write_atomic(path, decisions_to_bytes(updated))
    stored = load_decisions(path, selection)
    if stored != updated:
        raise LabelAuditError("decision file did not read back identically")
    return stored


def undo_last_decision(path: Path, selection: AuditSelection) -> AuditDecision:
    """Remove only the latest decision, by atomic replacement."""
    current = load_decisions(path, selection)
    if not current:
        raise LabelAuditError("there is no decision to undo")
    write_atomic(path, decisions_to_bytes(current[:-1]))
    if load_decisions(path, selection) != current[:-1]:
        raise LabelAuditError("decision file did not read back identically")
    return current[-1]


# --- blinded view and reveal ----------------------------------------------------------------------


def blinded_view(item: AuditItem, total: int) -> dict[str, Any]:
    """Exactly the fields a reviewer may see before deciding."""
    return {
        "audit_position": item.audit_ordinal + 1,
        "audit_total": total,
        "question": item.question,
        "primary_answer": item.primary_answer_text,
        "reference_aliases": list(item.usable_aliases),
    }


def render_blinded(view: Mapping[str, Any]) -> str:
    if tuple(view) != BLINDED_FIELDS:
        raise LabelAuditError("a blinded view must contain exactly the blinded fields")
    aliases = view["reference_aliases"]
    width = len(str(len(aliases)))
    return "\n".join(
        [
            f"Item {view['audit_position']} of {view['audit_total']}",
            "",
            f"Question:       {safe_display(view['question'])}",
            f"Primary answer: {safe_display(view['primary_answer'])}",
            f"Reference aliases ({len(aliases)}):",
            *(f"  {n:>{width}}. {safe_display(a)}" for n, a in enumerate(aliases, 1)),
        ]
    )


def binary_agreement(judgement: str, automatic_label: str) -> str | None:
    """agree/disagree for acceptable/unacceptable; ``None`` for the other judgements."""
    if judgement == ACCEPTABLE:
        return "agree" if automatic_label == CORRECT else "disagree"
    if judgement == UNACCEPTABLE:
        return "agree" if automatic_label == INCORRECT else "disagree"
    return None


def reveal(item: AuditItem, decision: AuditDecision) -> dict[str, Any]:
    """Hidden fields for a decided item. Call only after the decision is saved."""
    if (decision.audit_item_id, decision.content_digest) != (
        item.audit_item_id,
        item.content_digest,
    ):
        raise LabelAuditError("the decision is not for this item")
    return {
        "audit_position": item.audit_ordinal + 1,
        "judgement": decision.judgement,
        "automatic_exact_match_label": item.automatic_label,
        "stratum": item.stratum,
        "binary_agreement": binary_agreement(decision.judgement, item.automatic_label),
    }


# --- summary ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GroupCounts:
    """Judgement counts for one group of decided items."""

    name: str
    selected: int
    completed: int
    judgements: tuple[tuple[str, int], ...]
    binary_agree: int
    binary_disagree: int
    false_positive: int
    false_negative: int

    def to_dict(self) -> dict[str, Any]:
        judgements = dict(self.judgements)
        return {
            "selected": self.selected,
            "completed": self.completed,
            "judgements": judgements,
            "binary_agreement": {
                "compared": self.binary_agree + self.binary_disagree,
                "agree": self.binary_agree,
                "disagree": self.binary_disagree,
            },
            "false_positive_exact_correct_human_unacceptable": self.false_positive,
            "false_negative_exact_incorrect_human_acceptable": self.false_negative,
            "not_binary": {
                AMBIGUOUS: judgements[AMBIGUOUS],
                CANNOT_DETERMINE: judgements[CANNOT_DETERMINE],
            },
        }


def _group(
    name: str, items: Sequence[AuditItem], decisions: Mapping[int, AuditDecision]
) -> GroupCounts:
    decided = [(i, decisions[i.audit_ordinal]) for i in items if i.audit_ordinal in decisions]
    counts = Counter(d.judgement for _, d in decided)
    agreement = Counter(binary_agreement(d.judgement, i.automatic_label) for i, d in decided)
    return GroupCounts(
        name=name,
        selected=len(items),
        completed=len(decided),
        judgements=tuple((j, counts[j]) for j in JUDGEMENTS),
        binary_agree=agreement["agree"],
        binary_disagree=agreement["disagree"],
        false_positive=sum(
            1 for i, d in decided if i.automatic_label == CORRECT and d.judgement == UNACCEPTABLE
        ),
        false_negative=sum(
            1 for i, d in decided if i.automatic_label == INCORRECT and d.judgement == ACCEPTABLE
        ),
    )


@dataclass(frozen=True, slots=True)
class AuditSummary:
    """Counts over decided items only. Contains no question ID, text, alias, answer or note."""

    audit_selection_id: str
    evaluation_run_id: str
    selection_version: str
    total: int
    overall: GroupCounts
    by_stratum: tuple[GroupCounts, ...]
    by_automatic_label: tuple[GroupCounts, ...]
    eligible_population: tuple[tuple[str, int], ...]
    reason_codes: tuple[tuple[str, int], ...]

    @property
    def completed(self) -> int:
        return self.overall.completed

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_schema_version": SUMMARY_SCHEMA_VERSION,
            "audit_tool_version": AUDIT_TOOL_VERSION,
            "audit_selection_id": self.audit_selection_id,
            "evaluation_run_id": self.evaluation_run_id,
            "selection_version": self.selection_version,
            "total": self.total,
            "completed": self.completed,
            "remaining": self.total - self.completed,
            "audit_complete": self.completed == self.total,
            "overall_selected_items": self.overall.to_dict(),
            "by_stratum": {g.name: g.to_dict() for g in self.by_stratum},
            "by_automatic_label": {g.name: g.to_dict() for g in self.by_automatic_label},
            "eligible_population_by_stratum": dict(self.eligible_population),
            "reason_code_counts": dict(self.reason_codes),
            "weighted_estimate": None,
            "limitations": list(LIMITATIONS),
        }


def summarize_audit(selection: AuditSelection, decisions: Sequence[AuditDecision]) -> AuditSummary:
    validate_decision_history(selection, decisions)
    by_ordinal = {d.audit_ordinal: d for d in decisions}
    items = selection.items
    reasons = Counter(code for d in decisions for code in d.reason_codes)
    return AuditSummary(
        audit_selection_id=selection.audit_selection_id,
        evaluation_run_id=selection.evaluation_run_id,
        selection_version=selection.config.selection_version,
        total=selection.total,
        overall=_group("all", items, by_ordinal),
        by_stratum=tuple(
            _group(name, [i for i in items if i.stratum == name], by_ordinal) for name in STRATA
        ),
        by_automatic_label=tuple(
            _group(label, [i for i in items if i.automatic_label == label], by_ordinal)
            for label in (CORRECT, INCORRECT)
        ),
        eligible_population=tuple((c.name, c.eligible) for c in selection.strata_counts),
        reason_codes=tuple((code, reasons[code]) for code in REASON_CODES),
    )
