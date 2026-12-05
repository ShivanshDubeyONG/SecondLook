"""TriviaQA ``unfiltered.nocontext`` adapter and pilot selection (``docs/DECISIONS.md`` D31).

Reads only the local, already downloaded Parquet files named in the tracked
source manifest (D30). Each file is checked against the manifest's size and
SHA-256 before it is read, and its columns must equal the pinned schema
exactly. No URL is ever opened.

Split roles: source ``train`` is the development pool, source ``validation`` is
reserved as the untouched final-test pool, and source ``test`` is excluded from
any label-bearing use because it has no answer aliases.

Aliases: the original ``answer.aliases`` are authoritative. Each alias is
checked on its own with the D29 answer normalizer. An alias the strict matcher
would reject is dropped with a stable reason code and recorded; the remaining
aliases keep their order and duplicates. A record is rejected only when no
usable alias remains. ``answer.normalized_aliases`` is never read. Questions
are kept exactly as given; answer normalization is never applied to them.
Context columns (``entity_pages``, ``search_results``) are never read.

Pilot: ``sha256_ranked_triviaqa_pilot_v1`` ranks every usable source-train
record by the SHA-256 of a canonical JSON object holding the algorithm
version, the seed, the dataset revision, the configuration, the source split
and the question ID, breaks ties by question ID, and keeps the first
``requested_count`` records. Question text, aliases and row position never
affect the ranking.

A usable example is TriviaQA data with uncertain copyright status (D30). Full
records are written only to git-ignored paths; tracked output holds only
hashes and counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

from secondlook.matching import (
    MATCHING_RULE_VERSION,
    MatchingError,
    match_answer_aliases,
    normalize_answer,
)

__all__ = [
    "ADAPTER_VERSION",
    "DEFAULT_PILOT_MANIFEST",
    "DEFAULT_SOURCE_MANIFEST",
    "EXPECTED_COLUMNS",
    "PILOT_SELECTION_ALGORITHM",
    "PILOT_SELECTION_SEED",
    "PILOT_SIZE",
    "SPLIT_ROLES",
    "DropReason",
    "DroppedAlias",
    "PilotBuild",
    "PilotSelection",
    "PilotSelectionConfig",
    "RejectReason",
    "TriviaQAError",
    "TriviaQAExample",
    "TriviaQALoadReport",
    "TriviaQASource",
    "TriviaQASplit",
    "build_pilot",
    "canonical_json",
    "classify_alias",
    "label_audit",
    "load_source_manifest",
    "load_triviaqa_split",
    "pilot_paths",
    "question_ids_sha256",
    "rank_question_ids",
    "ranking_digest",
    "sanitize_aliases",
    "select_pilot",
    "validate_source",
    "verify_pilot",
    "verify_source_file",
    "write_pilot_outputs",
]

ADAPTER_VERSION: Final = "triviaqa_adapter_v1"
SOURCE_MANIFEST_SCHEMA_VERSION: Final = "secondlook.dataset_manifest.v1"
DATASET_NAME: Final = "TriviaQA"
SOURCE_REPOSITORY: Final = "mandarjoshi/trivia_qa"
SUPPORTED_CONFIGURATION: Final = "unfiltered.nocontext"
SOURCE_SPLITS: Final = ("train", "validation", "test")
LABELLED_SPLITS: Final = ("train", "validation")
SPLIT_ROLES: Final[Mapping[str, str]] = {
    "train": "development_pool",
    "validation": "reserved_final_test_pool",
    "test": "excluded_no_answer_aliases",
}

PILOT_SELECTION_ALGORITHM: Final = "sha256_ranked_triviaqa_pilot_v1"
PILOT_SELECTION_SEED: Final = "secondlook-triviaqa-pilot-v1"
PILOT_SIZE: Final = 500
PILOT_SOURCE_SPLIT: Final = "train"
PILOT_SELECTION_SCHEMA_VERSION: Final = "secondlook.triviaqa_pilot_selection.v1"
PILOT_MANIFEST_SCHEMA_VERSION: Final = "secondlook.triviaqa_pilot_manifest.v1"
PILOT_RECORD_SCHEMA_VERSION: Final = "secondlook.triviaqa_pilot_record.v1"

DEFAULT_SOURCE_MANIFEST: Final = PurePosixPath("data/manifests/triviaqa_unfiltered_nocontext.json")
DEFAULT_PILOT_MANIFEST: Final = PurePosixPath("data/manifests/triviaqa_pilot_v1.json")
RAW_PREFIX: Final = "data/raw/"
PROCESSED_ROOT: Final = PurePosixPath("data/processed/triviaqa")
PILOT_FILENAME: Final = "pilot_v1.jsonl"

# Columns and DuckDB types of the pinned files (D30), in file order.
EXPECTED_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("question", "VARCHAR"),
    ("question_id", "VARCHAR"),
    ("question_source", "VARCHAR"),
    (
        "entity_pages",
        "STRUCT(doc_source VARCHAR[], filename VARCHAR[], title VARCHAR[], wiki_context VARCHAR[])",
    ),
    (
        "search_results",
        "STRUCT(description VARCHAR[], filename VARCHAR[], rank INTEGER[], title VARCHAR[], "
        "url VARCHAR[], search_context VARCHAR[])",
    ),
    (
        "answer",
        "STRUCT(aliases VARCHAR[], normalized_aliases VARCHAR[], matched_wiki_entity_name VARCHAR, "
        "normalized_matched_wiki_entity_name VARCHAR, normalized_value VARCHAR, "
        '"type" VARCHAR, "value" VARCHAR)',
    ),
)

# Static SQL only; the file path is the single bound parameter. Context columns and
# answer.normalized_aliases are never selected.
_SQL_DESCRIBE: Final = "DESCRIBE SELECT * FROM read_parquet(?)"
_SQL_ROWS: Final = (
    'SELECT question_id, question, question_source, answer.aliases, answer."type", '
    'answer."value", answer.matched_wiki_entity_name '
    "FROM read_parquet(?, file_row_number = true) ORDER BY file_row_number"
)
_DUCKDB_CONFIG: Final = {"autoinstall_known_extensions": False, "autoload_known_extensions": False}

_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CHUNK: Final = 1 << 20


class TriviaQAError(Exception):
    """The source, its schema, an invariant or a pilot output is invalid. Fails closed."""


class DropReason:
    BLANK_ALIAS: Final = "blank_alias"
    NORMALIZES_TO_EMPTY: Final = "normalizes_to_empty"
    INVALID_UNICODE: Final = "invalid_unicode"
    INVALID_ALIAS_TYPE: Final = "invalid_alias_type"
    ALL: Final = (BLANK_ALIAS, NORMALIZES_TO_EMPTY, INVALID_UNICODE, INVALID_ALIAS_TYPE)


_DROP_MESSAGES: Final = {
    DropReason.BLANK_ALIAS: "alias is empty or whitespace-only",
    DropReason.NORMALIZES_TO_EMPTY: (
        f"alias normalizes to an empty string under {MATCHING_RULE_VERSION}"
    ),
    DropReason.INVALID_UNICODE: "alias is not valid Unicode text; stored backslash-escaped",
    DropReason.INVALID_ALIAS_TYPE: "alias is null",
}


class RejectReason:
    BLANK_QUESTION: Final = "blank_question"
    MISSING_ALIASES: Final = "missing_aliases"
    NO_USABLE_ALIAS: Final = "no_usable_alias"
    ALL: Final = (BLANK_QUESTION, MISSING_ALIASES, NO_USABLE_ALIAS)


# --- helpers ------------------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    """Sorted keys, compact separators, UTF-8 text, no NaN or infinity."""
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        text.encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TriviaQAError(f"value is not canonical-JSON safe: {type(error).__name__}") from error
    return text


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def question_ids_sha256(question_ids: Iterable[str]) -> str:
    """SHA-256 of the canonical JSON list of IDs, in the order given."""
    return _sha256_text(canonical_json(list(question_ids)))


def _revision(value: object) -> str:
    if not isinstance(value, str) or not _REVISION.fullmatch(value):
        raise TriviaQAError("revision must be a full 40-character lowercase commit SHA")
    return value


def _sha256(value: object) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise TriviaQAError("sha256 must be 64 lowercase hex characters")
    return value


def _relative_path(value: object, prefix: str) -> str:
    """A safe repository-relative POSIX path under ``prefix``."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise TriviaQAError("path must be a repository-relative POSIX path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or any(part in (".", "..") for part in path.parts)
        or not value.startswith(prefix)
    ):
        raise TriviaQAError(f"path must be relative and under {prefix!r}")
    return value


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TriviaQAError(f"{name} must be a non-blank string")
    return value


def _optional_text(name: str, value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TriviaQAError(f"{name} must be a string or null")
    return value


def _count(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise TriviaQAError(f"{name} must be a non-negative integer")
    return value


def _counts(reasons: Sequence[str], counter: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    unknown = set(counter) - set(reasons)
    if unknown:
        raise TriviaQAError(f"unknown reason codes {sorted(unknown)}")
    return tuple((reason, counter.get(reason, 0)) for reason in sorted(reasons))


# --- source -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TriviaQASource:
    """One pinned source file, as recorded in the tracked source manifest."""

    dataset_name: str
    repository: str
    revision: str
    configuration: str
    split: str
    relative_path: str
    size_bytes: int
    sha256: str
    manifest_schema_version: str

    def __post_init__(self) -> None:
        if self.dataset_name != DATASET_NAME or self.repository != SOURCE_REPOSITORY:
            raise TriviaQAError("unsupported dataset or repository")
        if self.manifest_schema_version != SOURCE_MANIFEST_SCHEMA_VERSION:
            raise TriviaQAError("unsupported source manifest schema version")
        if self.configuration != SUPPORTED_CONFIGURATION:
            raise TriviaQAError(f"unsupported configuration {self.configuration!r}")
        if self.split not in SOURCE_SPLITS:
            raise TriviaQAError(f"unsupported split {self.split!r}")
        _revision(self.revision)
        _relative_path(self.relative_path, RAW_PREFIX)
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise TriviaQAError("size_bytes must be a positive integer")
        _sha256(self.sha256)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "repository": self.repository,
            "revision": self.revision,
            "configuration": self.configuration,
            "split": self.split,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "manifest_schema_version": self.manifest_schema_version,
        }


def _pinned_url(repository: str, revision: str, configuration: str, split: str) -> str:
    return (
        f"https://huggingface.co/datasets/{repository}/resolve/{revision}/"
        f"{configuration}/{split}-00000-of-00001.parquet"
    )


def load_source_manifest(manifest_path: Path) -> dict[str, TriviaQASource]:
    """Parse the tracked source manifest (D30) into one ``TriviaQASource`` per split."""
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TriviaQAError(f"cannot read source manifest: {type(error).__name__}") from error
    if not isinstance(data, dict):
        raise TriviaQAError("source manifest must be a JSON object")
    if data.get("manifest_schema_version") != SOURCE_MANIFEST_SCHEMA_VERSION:
        raise TriviaQAError("unsupported source manifest schema version")
    if data.get("configuration") != SUPPORTED_CONFIGURATION:
        raise TriviaQAError(f"unsupported configuration {data.get('configuration')!r}")
    revision = _revision(data.get("source_revision"))
    splits = data.get("splits")
    if not isinstance(splits, list) or [
        item.get("split") if isinstance(item, dict) else None for item in splits
    ] != list(SOURCE_SPLITS):
        raise TriviaQAError(f"source manifest must list exactly the splits {list(SOURCE_SPLITS)}")
    sources: dict[str, TriviaQASource] = {}
    for item in splits:
        split = item["split"]
        if item.get("url") != _pinned_url(
            str(data.get("source_repository")), revision, SUPPORTED_CONFIGURATION, split
        ):
            raise TriviaQAError(f"source URL for {split!r} is not pinned to the revision")
        sources[split] = TriviaQASource(
            dataset_name=str(data.get("dataset_name")),
            repository=str(data.get("source_repository")),
            revision=revision,
            configuration=data["configuration"],
            split=split,
            relative_path=item.get("local_path"),
            size_bytes=item.get("size_bytes"),
            sha256=item.get("sha256"),
            manifest_schema_version=data["manifest_schema_version"],
        )
    return sources


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_file(source: TriviaQASource, project_root: Path) -> Path:
    """The local file, after checking it exists inside the root with the pinned size and hash."""
    root = project_root.resolve()
    path = root / source.relative_path
    if not path.is_file():
        raise TriviaQAError(f"source file for {source.split!r} is missing")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise TriviaQAError(f"source file for {source.split!r} resolves outside the project root")
    if resolved.stat().st_size != source.size_bytes:
        raise TriviaQAError(f"source file for {source.split!r} has the wrong size")
    if _file_sha256(resolved) != source.sha256:
        raise TriviaQAError(f"source file for {source.split!r} has the wrong SHA-256")
    return resolved


def _connect() -> Any:
    import duckdb

    return duckdb.connect(":memory:", config=dict(_DUCKDB_CONFIG))


def _read(path: Path, rows: bool) -> tuple[tuple[tuple[str, str], ...], list[tuple[Any, ...]]]:
    import duckdb

    connection = _connect()
    try:
        described = connection.execute(_SQL_DESCRIBE, [str(path)]).fetchall()
        columns = tuple((str(row[0]), str(row[1])) for row in described)
        if columns != EXPECTED_COLUMNS:
            raise TriviaQAError("source columns differ from the pinned TriviaQA schema")
        data = connection.execute(_SQL_ROWS, [str(path)]).fetchall() if rows else []
    except duckdb.Error as error:
        raise TriviaQAError(f"cannot read source file: {type(error).__name__}") from error
    finally:
        connection.close()
    return columns, data


def validate_source(manifest_path: Path, project_root: Path, split: str) -> TriviaQASource:
    """Check provenance (size, SHA-256) and the exact schema of one split, without loading it."""
    if split not in SOURCE_SPLITS:
        raise TriviaQAError(f"unsupported split {split!r}")
    source = load_source_manifest(manifest_path)[split]
    _read(verify_source_file(source, project_root), rows=False)
    return source


def label_audit(manifest_path: Path, project_root: Path, split: str) -> dict[str, int]:
    """Row count and rows with at least one alias, for any split, including ``test``."""
    if split not in SOURCE_SPLITS:
        raise TriviaQAError(f"unsupported split {split!r}")
    source = load_source_manifest(manifest_path)[split]
    _, rows = _read(verify_source_file(source, project_root), rows=True)
    with_aliases = sum(1 for row in rows if isinstance(row[3], list) and row[3])
    return {"source_row_count": len(rows), "rows_with_any_alias": with_aliases}


# --- aliases and examples -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DroppedAlias:
    """One source alias the strict matcher would reject, kept for auditing."""

    alias_index: int
    original_alias: str | None
    reason: str
    message: str

    def __post_init__(self) -> None:
        _count("alias_index", self.alias_index)
        _optional_text("original_alias", self.original_alias)
        if self.reason not in DropReason.ALL or self.message != _DROP_MESSAGES[self.reason]:
            raise TriviaQAError("unknown drop reason or message")

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias_index": self.alias_index,
            "original_alias": self.original_alias,
            "reason": self.reason,
            "message": self.message,
        }


def classify_alias(alias: object) -> str | None:
    """The drop reason for one alias, or ``None`` if the D29 matcher accepts it."""
    if alias is None:
        return DropReason.INVALID_ALIAS_TYPE
    if not isinstance(alias, str):
        raise TriviaQAError(f"alias has unexpected type {type(alias).__name__}")
    if not alias.strip():
        return DropReason.BLANK_ALIAS
    try:
        normalized = normalize_answer(alias)
    except MatchingError:
        return DropReason.INVALID_UNICODE
    return None if normalized.normalized_text else DropReason.NORMALIZES_TO_EMPTY


def _storable(alias: object, reason: str | None) -> str | None:
    if reason == DropReason.INVALID_UNICODE:
        assert isinstance(alias, str)
        return alias.encode("utf-8", "backslashreplace").decode("utf-8")
    return alias if isinstance(alias, str) else None


def sanitize_aliases(
    aliases: Sequence[object],
) -> tuple[tuple[str | None, ...], tuple[str, ...], tuple[DroppedAlias, ...]]:
    """Stored originals, usable aliases in source order (duplicates kept) and dropped aliases."""
    originals: list[str | None] = []
    usable: list[str] = []
    dropped: list[DroppedAlias] = []
    for index, alias in enumerate(aliases):
        reason = classify_alias(alias)
        stored = _storable(alias, reason)
        originals.append(stored)
        if reason is None:
            assert isinstance(alias, str)
            usable.append(alias)
        else:
            dropped.append(DroppedAlias(index, stored, reason, _DROP_MESSAGES[reason]))
    return tuple(originals), tuple(usable), tuple(dropped)


@dataclass(frozen=True, slots=True)
class TriviaQAExample:
    """One usable labelled question. Context columns are never part of it."""

    dataset: str
    dataset_revision: str
    configuration: str
    source_split: str
    question_id: str
    question: str
    question_source: str | None
    original_aliases: tuple[str | None, ...]
    usable_aliases: tuple[str, ...]
    dropped_aliases: tuple[DroppedAlias, ...]
    answer_type: str | None
    answer_value: str | None
    matched_wiki_entity_name: str | None

    def __post_init__(self) -> None:
        if self.dataset != DATASET_NAME or self.configuration != SUPPORTED_CONFIGURATION:
            raise TriviaQAError("unsupported dataset or configuration")
        _revision(self.dataset_revision)
        if self.source_split not in LABELLED_SPLITS:
            raise TriviaQAError(f"split {self.source_split!r} is not label-bearing")
        _text("question_id", self.question_id)
        _text("question", self.question)
        for name in ("question_source", "answer_type", "answer_value", "matched_wiki_entity_name"):
            _optional_text(name, getattr(self, name))
        if not isinstance(self.original_aliases, tuple) or not isinstance(
            self.usable_aliases, tuple
        ):
            raise TriviaQAError("aliases must be tuples")
        if not isinstance(self.dropped_aliases, tuple) or not all(
            isinstance(d, DroppedAlias) for d in self.dropped_aliases
        ):
            raise TriviaQAError("dropped_aliases must be a tuple of DroppedAlias")
        dropped_at = [d.alias_index for d in self.dropped_aliases]
        if dropped_at != sorted(set(dropped_at)) or any(
            i >= len(self.original_aliases) for i in dropped_at
        ):
            raise TriviaQAError("dropped alias indices are inconsistent")
        if any(
            self.original_aliases[d.alias_index] != d.original_alias for d in self.dropped_aliases
        ):
            raise TriviaQAError("dropped aliases do not match the originals")
        dropped_set = set(dropped_at)
        kept = tuple(a for i, a in enumerate(self.original_aliases) if i not in dropped_set)
        if kept != self.usable_aliases or not self.usable_aliases:
            raise TriviaQAError("usable aliases must be the non-dropped originals, at least one")
        try:
            match_answer_aliases("", self.usable_aliases)
        except MatchingError as error:
            raise TriviaQAError("usable aliases are not accepted by the strict matcher") from error

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "dataset_revision": self.dataset_revision,
            "configuration": self.configuration,
            "source_split": self.source_split,
            "question_id": self.question_id,
            "question": self.question,
            "question_source": self.question_source,
            "original_aliases": list(self.original_aliases),
            "usable_aliases": list(self.usable_aliases),
            "dropped_aliases": [d.to_dict() for d in self.dropped_aliases],
            "answer_type": self.answer_type,
            "answer_value": self.answer_value,
            "matched_wiki_entity_name": self.matched_wiki_entity_name,
        }


# --- loading ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TriviaQALoadReport:
    """Aggregate counts for one loaded split. Holds no question or alias text."""

    source: TriviaQASource
    adapter_version: str
    matching_rule_version: str
    source_row_count: int
    usable_record_count: int
    rejected_record_count: int
    rejected_records_by_reason: tuple[tuple[str, int], ...]
    valid_alias_count: int
    dropped_alias_count: int
    dropped_aliases_by_reason: tuple[tuple[str, int], ...]
    records_with_dropped_aliases: int
    usable_question_ids_sha256: str

    def __post_init__(self) -> None:
        if self.adapter_version != ADAPTER_VERSION:
            raise TriviaQAError("unsupported adapter version")
        if self.matching_rule_version != MATCHING_RULE_VERSION:
            raise TriviaQAError("unsupported matching rule version")
        for name in (
            "source_row_count",
            "usable_record_count",
            "rejected_record_count",
            "valid_alias_count",
            "dropped_alias_count",
            "records_with_dropped_aliases",
        ):
            _count(name, getattr(self, name))
        if self.usable_record_count + self.rejected_record_count != self.source_row_count:
            raise TriviaQAError("usable plus rejected records must equal source rows")
        if [r for r, _ in self.rejected_records_by_reason] != sorted(RejectReason.ALL) or sum(
            c for _, c in self.rejected_records_by_reason
        ) != self.rejected_record_count:
            raise TriviaQAError("rejected-record counts are inconsistent")
        if [r for r, _ in self.dropped_aliases_by_reason] != sorted(DropReason.ALL) or sum(
            c for _, c in self.dropped_aliases_by_reason
        ) != self.dropped_alias_count:
            raise TriviaQAError("dropped-alias counts are inconsistent")
        _sha256(self.usable_question_ids_sha256)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.to_dict(),
            "adapter_version": self.adapter_version,
            "matching_rule_version": self.matching_rule_version,
            "source_row_count": self.source_row_count,
            "usable_record_count": self.usable_record_count,
            "rejected_record_count": self.rejected_record_count,
            "rejected_records_by_reason": dict(self.rejected_records_by_reason),
            "valid_alias_count": self.valid_alias_count,
            "dropped_alias_count": self.dropped_alias_count,
            "dropped_aliases_by_reason": dict(self.dropped_aliases_by_reason),
            "records_with_dropped_aliases": self.records_with_dropped_aliases,
            "usable_question_ids_sha256": self.usable_question_ids_sha256,
            "usable_question_ids_digest_rule": (
                "SHA-256 of the canonical JSON list of usable question IDs in source order"
            ),
        }


@dataclass(frozen=True, slots=True)
class TriviaQASplit:
    report: TriviaQALoadReport
    examples: tuple[TriviaQAExample, ...]


def _examples_from_rows(
    source: TriviaQASource, rows: Sequence[tuple[Any, ...]]
) -> tuple[tuple[TriviaQAExample, ...], TriviaQALoadReport]:
    seen: set[str] = set()
    examples: list[TriviaQAExample] = []
    rejected: Counter[str] = Counter()
    dropped_by_reason: Counter[str] = Counter()
    valid_aliases = records_with_dropped = 0
    for question_id, question, question_source, aliases, kind, value, wiki_name in rows:
        if not isinstance(question_id, str) or not question_id.strip():
            raise TriviaQAError("a record has a null or blank question_id")
        if question_id in seen:
            raise TriviaQAError(f"duplicate question_id {question_id!r}")
        seen.add(question_id)
        if aliases is not None and not isinstance(aliases, list):
            raise TriviaQAError("answer.aliases is not a list")
        if not isinstance(question, str) or not question.strip():
            rejected[RejectReason.BLANK_QUESTION] += 1
            continue
        if not aliases:
            rejected[RejectReason.MISSING_ALIASES] += 1
            continue
        originals, usable, dropped = sanitize_aliases(aliases)
        if not usable:
            rejected[RejectReason.NO_USABLE_ALIAS] += 1
            continue
        dropped_by_reason.update(d.reason for d in dropped)
        records_with_dropped += bool(dropped)
        valid_aliases += len(usable)
        examples.append(
            TriviaQAExample(
                dataset=DATASET_NAME,
                dataset_revision=source.revision,
                configuration=source.configuration,
                source_split=source.split,
                question_id=question_id,
                question=question,
                question_source=question_source,
                original_aliases=originals,
                usable_aliases=usable,
                dropped_aliases=dropped,
                answer_type=kind,
                answer_value=value,
                matched_wiki_entity_name=wiki_name,
            )
        )
    report = TriviaQALoadReport(
        source=source,
        adapter_version=ADAPTER_VERSION,
        matching_rule_version=MATCHING_RULE_VERSION,
        source_row_count=len(rows),
        usable_record_count=len(examples),
        rejected_record_count=sum(rejected.values()),
        rejected_records_by_reason=_counts(RejectReason.ALL, rejected),
        valid_alias_count=valid_aliases,
        dropped_alias_count=sum(dropped_by_reason.values()),
        dropped_aliases_by_reason=_counts(DropReason.ALL, dropped_by_reason),
        records_with_dropped_aliases=records_with_dropped,
        usable_question_ids_sha256=question_ids_sha256(e.question_id for e in examples),
    )
    return tuple(examples), report


def load_triviaqa_split(manifest_path: Path, project_root: Path, split: str) -> TriviaQASplit:
    """Load one label-bearing split (``train`` or ``validation``) from verified local files.

    ``project_root`` is the directory the manifest's relative ``local_path`` values
    resolve against. The source ``test`` split is refused: it has no answer aliases.
    """
    if split == "test":
        raise TriviaQAError("the source test split is excluded: it has no answer aliases")
    if split not in LABELLED_SPLITS:
        raise TriviaQAError(f"unsupported split {split!r}")
    source = load_source_manifest(manifest_path)[split]
    _, rows = _read(verify_source_file(source, project_root), rows=True)
    examples, report = _examples_from_rows(source, rows)
    return TriviaQASplit(report=report, examples=examples)


# --- pilot selection ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PilotSelectionConfig:
    algorithm_version: str = PILOT_SELECTION_ALGORITHM
    seed: str = PILOT_SELECTION_SEED
    requested_count: int = PILOT_SIZE
    source_split: str = PILOT_SOURCE_SPLIT

    def __post_init__(self) -> None:
        if self.algorithm_version != PILOT_SELECTION_ALGORITHM:
            raise TriviaQAError(f"unknown selection algorithm {self.algorithm_version!r}")
        if not isinstance(self.seed, str) or not self.seed or self.seed != self.seed.strip():
            raise TriviaQAError("seed must be a non-blank string without outer whitespace")
        if type(self.requested_count) is not int or self.requested_count <= 0:
            raise TriviaQAError("requested_count must be a positive integer")
        if self.source_split != PILOT_SOURCE_SPLIT:
            raise TriviaQAError("the pilot may only be selected from the source train split")

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_version": self.algorithm_version,
            "seed": self.seed,
            "requested_count": self.requested_count,
            "source_split": self.source_split,
        }


def ranking_digest(
    *,
    algorithm_version: str,
    seed: str,
    dataset_revision: str,
    configuration: str,
    source_split: str,
    question_id: str,
) -> str:
    """SHA-256 of the canonical JSON object of the six ranking fields (no text or aliases)."""
    return _sha256_text(
        canonical_json(
            {
                "algorithm_version": algorithm_version,
                "seed": seed,
                "dataset_revision": dataset_revision,
                "configuration": configuration,
                "source_split": source_split,
                "question_id": question_id,
            }
        )
    )


def rank_question_ids(
    question_ids: Iterable[str],
    *,
    config: PilotSelectionConfig,
    dataset_revision: str,
    configuration: str,
    source_split: str,
) -> list[tuple[str, str]]:
    """``(ranking digest, question_id)`` pairs, ascending by digest, then by question ID."""
    ids = list(question_ids)
    if len(set(ids)) != len(ids):
        raise TriviaQAError("question IDs must be unique for ranking")
    ranked = [
        (
            ranking_digest(
                algorithm_version=config.algorithm_version,
                seed=config.seed,
                dataset_revision=dataset_revision,
                configuration=configuration,
                source_split=source_split,
                question_id=qid,
            ),
            qid,
        )
        for qid in ids
    ]
    return sorted(ranked)


@dataclass(frozen=True, slots=True)
class PilotSelection:
    """Which source-train records form the pilot, and how they were chosen.

    ``ordered_question_ids_sha256`` covers the IDs in pilot order, so it changes if the
    order changes. ``membership_sha256`` covers the sorted IDs, so it depends only on
    which records were selected.
    """

    selection_schema_version: str
    config: PilotSelectionConfig
    source: TriviaQASource
    selected_question_ids: tuple[str, ...]
    ranking_digests: tuple[str, ...]
    ordered_question_ids_sha256: str
    membership_sha256: str
    source_load_report: TriviaQALoadReport
    tool_version: str

    def __post_init__(self) -> None:
        if self.selection_schema_version != PILOT_SELECTION_SCHEMA_VERSION:
            raise TriviaQAError("unsupported selection schema version")
        if self.tool_version != ADAPTER_VERSION:
            raise TriviaQAError("unsupported tool version")
        if self.source.split != self.config.source_split or self.source_load_report.source != (
            self.source
        ):
            raise TriviaQAError("selection source does not match the configuration or report")
        ids = self.selected_question_ids
        if len(ids) != self.config.requested_count or len(set(ids)) != len(ids):
            raise TriviaQAError("selected IDs must be unique and exactly the requested count")
        if len(self.ranking_digests) != len(ids) or list(
            zip(self.ranking_digests, ids, strict=True)
        ) != sorted(zip(self.ranking_digests, ids, strict=True)):
            raise TriviaQAError("selected IDs are not in ranking order")
        if self.ordered_question_ids_sha256 != question_ids_sha256(ids):
            raise TriviaQAError("ordered ID digest is inconsistent")
        if self.membership_sha256 != question_ids_sha256(sorted(ids)):
            raise TriviaQAError("membership digest is inconsistent")

    @property
    def selected_count(self) -> int:
        return len(self.selected_question_ids)


@dataclass(frozen=True, slots=True)
class PilotBuild:
    selection: PilotSelection
    examples: tuple[TriviaQAExample, ...]


def select_pilot(split: TriviaQASplit, config: PilotSelectionConfig | None = None) -> PilotBuild:
    """Rank every usable source-train record and keep the first ``requested_count``."""
    config = config or PilotSelectionConfig()
    source = split.report.source
    if source.split != config.source_split or any(
        e.source_split != config.source_split or e.dataset_revision != source.revision
        for e in split.examples
    ):
        raise TriviaQAError("the pilot may only contain source-train records of one revision")
    ranked = rank_question_ids(
        (e.question_id for e in split.examples),
        config=config,
        dataset_revision=source.revision,
        configuration=source.configuration,
        source_split=source.split,
    )
    if len(ranked) < config.requested_count:
        raise TriviaQAError(
            f"only {len(ranked)} usable records; {config.requested_count} were requested"
        )
    chosen = ranked[: config.requested_count]
    by_id = {e.question_id: e for e in split.examples}
    ids = tuple(qid for _, qid in chosen)
    selection = PilotSelection(
        selection_schema_version=PILOT_SELECTION_SCHEMA_VERSION,
        config=config,
        source=source,
        selected_question_ids=ids,
        ranking_digests=tuple(digest for digest, _ in chosen),
        ordered_question_ids_sha256=question_ids_sha256(ids),
        membership_sha256=question_ids_sha256(sorted(ids)),
        source_load_report=split.report,
        tool_version=ADAPTER_VERSION,
    )
    return PilotBuild(selection=selection, examples=tuple(by_id[qid] for qid in ids))


# --- pilot outputs ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PilotPaths:
    jsonl: Path
    manifest: Path
    jsonl_relative: str


def pilot_paths(
    project_root: Path, revision: str, manifest_relative: PurePosixPath = DEFAULT_PILOT_MANIFEST
) -> PilotPaths:
    relative = PROCESSED_ROOT / _revision(revision) / PILOT_FILENAME
    root = project_root.resolve()
    return PilotPaths(root / relative, root / manifest_relative, str(relative))


def pilot_jsonl_bytes(build: PilotBuild) -> bytes:
    lines = []
    for rank, (example, digest) in enumerate(
        zip(build.examples, build.selection.ranking_digests, strict=True)
    ):
        record = {
            "record_schema_version": PILOT_RECORD_SCHEMA_VERSION,
            "pilot_rank": rank,
            "ranking_digest": digest,
            "selection_algorithm_version": build.selection.config.algorithm_version,
            "selection_seed": build.selection.config.seed,
            "adapter_version": ADAPTER_VERSION,
            "example": example.to_dict(),
        }
        lines.append(canonical_json(record) + "\n")
    return "".join(lines).encode("utf-8")


def _alias_summary(examples: Sequence[TriviaQAExample]) -> dict[str, Any]:
    dropped: Counter[str] = Counter(d.reason for e in examples for d in e.dropped_aliases)
    return {
        "valid_alias_count": sum(len(e.usable_aliases) for e in examples),
        "dropped_alias_count": sum(dropped.values()),
        "dropped_aliases_by_reason": dict(_counts(DropReason.ALL, dropped)),
        "records_with_dropped_aliases": sum(1 for e in examples if e.dropped_aliases),
    }


def pilot_manifest_dict(build: PilotBuild, jsonl: bytes, jsonl_relative: str) -> dict[str, Any]:
    """Tracked aggregate manifest: no question IDs, questions, aliases or answer values."""
    selection = build.selection
    report = selection.source_load_report.to_dict()
    report.pop("source")
    return {
        "pilot_manifest_schema_version": PILOT_MANIFEST_SCHEMA_VERSION,
        "selection_schema_version": selection.selection_schema_version,
        "adapter_version": selection.tool_version,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "dataset_name": selection.source.dataset_name,
        "source_repository": selection.source.repository,
        "source_revision": selection.source.revision,
        "configuration": selection.source.configuration,
        "source_split": selection.source.split,
        "source_split_roles": dict(SPLIT_ROLES),
        "source_file": {
            "relative_path": selection.source.relative_path,
            "size_bytes": selection.source.size_bytes,
            "sha256": selection.source.sha256,
        },
        "source_manifest_schema_version": selection.source.manifest_schema_version,
        "selection_algorithm_version": selection.config.algorithm_version,
        "selection_seed": selection.config.seed,
        "requested_count": selection.config.requested_count,
        "selected_count": selection.selected_count,
        "ordered_question_ids_sha256": selection.ordered_question_ids_sha256,
        "membership_sha256": selection.membership_sha256,
        "digest_rules": {
            "ordered_question_ids_sha256": (
                "SHA-256 of the canonical JSON list of selected question IDs in pilot order"
            ),
            "membership_sha256": (
                "SHA-256 of the canonical JSON list of selected question IDs sorted ascending"
            ),
        },
        "source_load_report": report,
        "pilot_alias_sanitation": _alias_summary(build.examples),
        "pilot_role": (
            "development/pilot data; excluded from calibration and final testing; whether it may "
            "join the training partition is Open"
        ),
        "local_output": {
            "relative_path": jsonl_relative,
            "size_bytes": len(jsonl),
            "sha256": hashlib.sha256(jsonl).hexdigest(),
            "git_ignored": True,
        },
        "protected_content_tracked": False,
        "protected_content_note": (
            "Question IDs, questions, aliases and answer values are not tracked. They exist only "
            "in the git-ignored local output."
        ),
    }


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _string_values(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key)
            yield from _string_values(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _string_values(child)


def assert_no_protected_content(
    manifest: Mapping[str, Any], examples: Sequence[TriviaQAExample]
) -> None:
    """Fail on any question ID or question text, or any alias or answer as a whole value."""
    strings = list(_string_values(manifest))
    blob = "\n".join(strings)
    exact = set(strings)
    for example in examples:
        if example.question_id in blob or example.question in blob:
            raise TriviaQAError("tracked manifest contains a question ID or question")
        protected = {a for a in example.original_aliases if a} | {
            v for v in (example.answer_value, example.matched_wiki_entity_name) if v
        }
        if protected & exact:
            raise TriviaQAError("tracked manifest contains an alias or answer value")
    if any(
        re.search(r"(?:^|[\s\"'(])[A-Za-z]:[\\/]", s) or s.startswith(("/", "\\")) for s in strings
    ):
        raise TriviaQAError("tracked manifest contains an absolute path")


@dataclass(frozen=True, slots=True)
class PilotOutputs:
    build: PilotBuild
    paths: PilotPaths
    jsonl: bytes
    manifest: dict[str, Any]
    manifest_bytes: bytes


def build_pilot(
    source_manifest_path: Path,
    project_root: Path,
    config: PilotSelectionConfig | None = None,
    pilot_manifest_relative: PurePosixPath = DEFAULT_PILOT_MANIFEST,
) -> PilotOutputs:
    """Load source train, select the pilot and render both outputs in memory."""
    split = load_triviaqa_split(source_manifest_path, project_root, PILOT_SOURCE_SPLIT)
    build = select_pilot(split, config)
    paths = pilot_paths(project_root, build.selection.source.revision, pilot_manifest_relative)
    jsonl = pilot_jsonl_bytes(build)
    manifest = pilot_manifest_dict(build, jsonl, paths.jsonl_relative)
    assert_no_protected_content(manifest, split.examples)
    return PilotOutputs(build, paths, jsonl, manifest, manifest_bytes(manifest))


def _same_manifest(existing: bytes, expected: bytes) -> bool:
    # A checkout with core.autocrlf may turn the tracked manifest's LF into CRLF.
    return existing.replace(b"\r\n", b"\n") == expected


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def write_pilot_outputs(outputs: PilotOutputs, *, rebuild: bool = False) -> dict[str, str]:
    """Write the ignored JSONL and the tracked manifest atomically.

    An existing file with the same content is left untouched. A different existing
    file is an error unless ``rebuild`` is true. Both files are checked before either
    is written.
    """
    targets = (
        ("jsonl", outputs.paths.jsonl, outputs.jsonl, bytes.__eq__),
        ("manifest", outputs.paths.manifest, outputs.manifest_bytes, _same_manifest),
    )
    plan: dict[str, str] = {}
    for name, path, data, same in targets:
        if path.exists():
            if same(path.read_bytes(), data):
                plan[name] = "unchanged"
            elif rebuild:
                plan[name] = "rebuilt"
            else:
                raise TriviaQAError(
                    f"existing {name} differs from the regenerated output; pass rebuild to replace"
                )
        else:
            plan[name] = "written"
    for name, path, data, _ in targets:
        if plan[name] != "unchanged":
            _write_atomic(path, data)
    return plan


def verify_pilot(
    source_manifest_path: Path,
    project_root: Path,
    config: PilotSelectionConfig | None = None,
    pilot_manifest_relative: PurePosixPath = DEFAULT_PILOT_MANIFEST,
) -> dict[str, Any]:
    """Regenerate the pilot from the pinned source and require identical stored outputs."""
    outputs = build_pilot(source_manifest_path, project_root, config, pilot_manifest_relative)
    for name, path, expected, same in (
        ("pilot JSONL", outputs.paths.jsonl, outputs.jsonl, bytes.__eq__),
        ("pilot manifest", outputs.paths.manifest, outputs.manifest_bytes, _same_manifest),
    ):
        if not path.is_file():
            raise TriviaQAError(f"{name} is missing")
        if not same(path.read_bytes(), expected):
            raise TriviaQAError(f"{name} differs from the regenerated output")
    lines = outputs.paths.jsonl.read_bytes().decode("utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    if any(canonical_json(r) != line for r, line in zip(records, lines, strict=True)):
        raise TriviaQAError("pilot JSONL is not canonical")
    ids = [r["example"]["question_id"] for r in records]
    selection = outputs.build.selection
    if (
        len(records) != selection.config.requested_count
        or question_ids_sha256(ids) != selection.ordered_question_ids_sha256
        or question_ids_sha256(sorted(ids)) != selection.membership_sha256
        or any(r["example"]["source_split"] != PILOT_SOURCE_SPLIT for r in records)
    ):
        raise TriviaQAError("pilot JSONL does not match its selection")
    return {
        "verified": True,
        "selected_count": len(records),
        "ordered_question_ids_sha256": selection.ordered_question_ids_sha256,
        "membership_sha256": selection.membership_sha256,
        "jsonl_sha256": hashlib.sha256(outputs.jsonl).hexdigest(),
        "jsonl_size_bytes": len(outputs.jsonl),
    }
