"""Pin, download and inspect TriviaQA ``unfiltered.nocontext`` (``docs/DECISIONS.md`` D30).

Three explicit subcommands. None runs on import, and none loads a model.

``pin``
    Reads Hugging Face metadata only (no data files). Resolves ``main`` of
    ``mandarjoshi/trivia_qa`` to its full commit SHA, checks that
    ``unfiltered.nocontext/`` holds exactly the three expected Parquet files
    within the size limit, and writes the tracked manifest with
    revision-pinned URLs, sizes and the LFS SHA-256 of each file.

``download``
    Downloads exactly the files named in the manifest into the git-ignored
    ``data/raw/triviaqa/<revision>/unfiltered.nocontext/``: HTTPS only,
    redirects only to Hugging Face hosts, finite timeouts, a ``.part`` file,
    streaming SHA-256, a size cap and a rename only after every check passes.
    A file that is already present is reused only if its hash matches, and is
    never overwritten.

``inspect``
    Verifies the local files against the manifest, reads them with DuckDB and
    writes a deterministic JSON report to the git-ignored
    ``artifacts/dataset_inspection/``. With ``--update-manifest`` it records
    row counts and column types in the manifest.

The question-deduplication normalization here (NFKC, casefold, whitespace
collapse) is deliberately separate from the answer normalization in
``secondlook.matching``: punctuation and articles are kept.

TriviaQA is used locally for research and evaluation only. Raw data is never
committed or redistributed; only hashes and aggregate statistics are tracked.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\inspect_triviaqa.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPMessage
from pathlib import Path, PurePosixPath
from typing import IO, Any, Final, TypeGuard

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondlook.matching import (  # noqa: E402
    MATCHING_RULE_VERSION,
    MatchingError,
    match_answer_aliases,
    normalize_answer,
)

INSPECTION_SCRIPT_VERSION: Final = "inspect_triviaqa_v1"
MANIFEST_SCHEMA_VERSION: Final = "secondlook.dataset_manifest.v1"
REPORT_SCHEMA_VERSION: Final = "secondlook.triviaqa_inspection.v1"
QUESTION_DEDUP_NORMALIZATION_VERSION: Final = "nfkc_casefold_whitespace_v1"

DATASET_NAME: Final = "TriviaQA"
SOURCE_REPOSITORY: Final = "mandarjoshi/trivia_qa"
SOURCE_HOMEPAGE: Final = "https://nlp.cs.washington.edu/triviaqa/"
CONFIGURATION: Final = "unfiltered.nocontext"
SPLITS: Final = ("train", "validation", "test")
SPLIT_FILENAMES: Final = {split: f"{split}-00000-of-00001.parquet" for split in SPLITS}
USAGE_NOTE: Final = (
    "Used locally for research and evaluation only. Raw files are git-ignored and are not "
    "committed or redistributed; this repository tracks only hashes, schema and aggregate "
    "statistics. The Hugging Face dataset card lists the license as 'unknown', and the "
    "questions and answers come from third-party trivia websites, so copyright status is "
    "uncertain: do not republish questions or answers without checking the source terms."
)

HF_HOST: Final = "huggingface.co"
API_BASE: Final = f"https://{HF_HOST}/api/datasets/{SOURCE_REPOSITORY}"
RAW_ROOT: Final = PurePosixPath("data/raw/triviaqa")
DEFAULT_MANIFEST: Final = Path("data/manifests/triviaqa_unfiltered_nocontext.json")
DEFAULT_REPORT_DIR: Final = Path("artifacts/dataset_inspection")

# The three files total about 38.4 MB; anything materially larger is refused.
MAX_FILE_BYTES: Final = 40_000_000
MAX_TOTAL_BYTES: Final = 42_000_000
MAX_METADATA_BYTES: Final = 5_000_000
TIMEOUT_SECONDS: Final = 60.0
CHUNK_BYTES: Final = 1 << 20
MAX_REDIRECTS: Final = 5

SAMPLE_LIMIT: Final = 10
EXAMPLE_LIMIT: Final = 5
SAMPLE_RULE: Final = (
    "the records whose question_id has the smallest SHA-256 hex digest (UTF-8), "
    f"at most {SAMPLE_LIMIT} per split, in that order"
)

_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ALIAS_FIELD = re.compile(r"(?:^STRUCT\(|, )\"?aliases\"? VARCHAR\[\](?:, |\)$)")
_DRIVE_PATH = re.compile(r"(?:^|[\s\"'(])[A-Za-z]:[\\/]")


class SourceError(Exception):
    """The remote source or the manifest does not match the pinned expectations."""


class DownloadError(Exception):
    """A download failed or produced a file that does not match the manifest."""


class SchemaError(Exception):
    """A split lacks a required field, so it cannot be inspected."""


# --- pinned source -----------------------------------------------------------------------


def validate_revision(revision: object) -> str:
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise SourceError("revision must be a full 40-character lowercase commit SHA")
    return revision


def validate_sha256(value: object) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise SourceError("sha256 must be 64 lowercase hex characters")
    return value


def _check_split(split: object) -> str:
    if split not in SPLIT_FILENAMES:
        raise SourceError(f"unknown split {split!r}; allowed: {list(SPLITS)}")
    assert isinstance(split, str)
    return split


def remote_path(split: str) -> str:
    return f"{CONFIGURATION}/{SPLIT_FILENAMES[_check_split(split)]}"


def pinned_url(revision: str, split: str) -> str:
    """The download URL for one split at one exact commit (never a branch name)."""
    revision = validate_revision(revision)
    return f"https://{HF_HOST}/datasets/{SOURCE_REPOSITORY}/resolve/{revision}/{remote_path(split)}"


def local_path(revision: str, split: str) -> PurePosixPath:
    """Repository-relative, git-ignored location of one split."""
    revision = validate_revision(revision)
    return RAW_ROOT / revision / CONFIGURATION / SPLIT_FILENAMES[_check_split(split)]


def validate_pinned_url(url: object, revision: str, split: str) -> str:
    if not isinstance(url, str):
        raise SourceError("url must be a string")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise SourceError("url must use https")
    if url != pinned_url(revision, split):
        raise SourceError(f"url for {split!r} is not the revision-pinned URL")
    return url


def is_allowed_delivery_url(url: str) -> bool:
    """HTTPS on huggingface.co or a Hugging Face CDN host, without credentials or odd ports."""
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or parsed.username or parsed.password or port not in (None, 443):
        return False
    return host == HF_HOST or host.endswith((".hf.co", ".huggingface.co"))


def files_from_tree(revision: str, tree: object) -> dict[str, dict[str, Any]]:
    """Check a Hugging Face tree listing of the configuration folder; return expected files."""
    revision = validate_revision(revision)
    if not isinstance(tree, list):
        raise SourceError("tree listing must be a list")
    expected = {remote_path(split): split for split in SPLITS}
    found: dict[str, dict[str, Any]] = {}
    for entry in tree:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise SourceError("malformed tree entry")
        path = entry["path"]
        if path not in expected:
            raise SourceError(f"unexpected entry in {CONFIGURATION}/: {path!r}")
        lfs = entry.get("lfs")
        if entry.get("type") != "file" or not isinstance(lfs, dict):
            raise SourceError(f"{path!r} is not an LFS file")
        size = entry.get("size")
        if type(size) is not int or size <= 0 or size > MAX_FILE_BYTES or lfs.get("size") != size:
            raise SourceError(f"{path!r} has a missing, inconsistent or too large size")
        split = expected[path]
        found[split] = {
            "split": split,
            "url": pinned_url(revision, split),
            "local_path": str(local_path(revision, split)),
            "size_bytes": size,
            "sha256": validate_sha256(lfs.get("oid")),
            "row_count": None,
            "schema": None,
        }
    missing = [split for split in SPLITS if split not in found]
    if missing:
        raise SourceError(f"missing expected files for splits {missing}")
    total = sum(item["size_bytes"] for item in found.values())
    if total > MAX_TOTAL_BYTES:
        raise SourceError(f"total size {total} exceeds the limit {MAX_TOTAL_BYTES}")
    return found


def new_manifest(revision: str, files: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    manifest = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "source_repository": SOURCE_REPOSITORY,
        "source_repository_type": "dataset",
        "source_revision": validate_revision(revision),
        "configuration": CONFIGURATION,
        "source_homepage": SOURCE_HOMEPAGE,
        "retrieved_at_utc": None,
        "usage_note": USAGE_NOTE,
        "splits": [dict(files[split]) for split in SPLITS],
        "inspection_script_version": INSPECTION_SCRIPT_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "question_dedup_normalization_version": QUESTION_DEDUP_NORMALIZATION_VERSION,
    }
    validate_manifest(manifest)
    return manifest


def _check_schema_summary(schema: object, split: str) -> None:
    if schema is None:
        return
    if not isinstance(schema, list) or not schema:
        raise SourceError(f"schema for {split!r} must be null or a non-empty list")
    for column in schema:
        if (
            not isinstance(column, dict)
            or set(column) != {"name", "type"}
            or not all(isinstance(v, str) and v for v in column.values())
        ):
            raise SourceError(f"malformed schema column for {split!r}")


def validate_manifest(manifest: object) -> dict[str, Any]:
    """Reject any manifest that is not exactly the pinned, expected source."""
    if not isinstance(manifest, dict):
        raise SourceError("manifest must be a JSON object")
    fixed = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "source_repository": SOURCE_REPOSITORY,
        "source_repository_type": "dataset",
        "configuration": CONFIGURATION,
        "source_homepage": SOURCE_HOMEPAGE,
        "usage_note": USAGE_NOTE,
        "inspection_script_version": INSPECTION_SCRIPT_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "question_dedup_normalization_version": QUESTION_DEDUP_NORMALIZATION_VERSION,
    }
    expected_keys = {*fixed, "source_revision", "retrieved_at_utc", "splits"}
    if set(manifest) != expected_keys:
        raise SourceError("manifest has missing or unexpected keys")
    for key, value in fixed.items():
        if manifest[key] != value:
            raise SourceError(f"manifest field {key!r} does not match this script")
    revision = validate_revision(manifest["source_revision"])
    retrieved = manifest["retrieved_at_utc"]
    if retrieved is not None and (
        not isinstance(retrieved, str)
        or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", retrieved)
    ):
        raise SourceError("retrieved_at_utc must be null or YYYY-MM-DDTHH:MM:SSZ")
    splits = manifest["splits"]
    if not isinstance(splits, list) or [
        s.get("split") for s in splits if isinstance(s, dict)
    ] != list(SPLITS):
        raise SourceError(f"manifest must list exactly the splits {list(SPLITS)} in order")
    total = 0
    for item in splits:
        split = item["split"]
        if set(item) != {
            "split",
            "url",
            "local_path",
            "size_bytes",
            "sha256",
            "row_count",
            "schema",
        }:
            raise SourceError(f"split {split!r} has missing or unexpected keys")
        validate_pinned_url(item["url"], revision, split)
        if item["local_path"] != str(local_path(revision, split)):
            raise SourceError(f"local_path for {split!r} is not the expected ignored location")
        size = item["size_bytes"]
        if type(size) is not int or size <= 0 or size > MAX_FILE_BYTES:
            raise SourceError(f"size_bytes for {split!r} is out of range")
        total += size
        validate_sha256(item["sha256"])
        rows = item["row_count"]
        if rows is not None and (type(rows) is not int or rows < 0):
            raise SourceError(f"row_count for {split!r} must be null or a non-negative integer")
        _check_schema_summary(item["schema"], split)
    if total > MAX_TOTAL_BYTES:
        raise SourceError(f"total size {total} exceeds the limit {MAX_TOTAL_BYTES}")
    leaks = find_local_path_leaks(manifest)
    if leaks:
        raise SourceError(f"manifest contains local paths: {leaks[:3]}")
    return manifest


# --- JSON output -------------------------------------------------------------------------


def _forbidden_fragments() -> list[str]:
    fragments = {str(Path.home()), str(Path.cwd().resolve()), str(_SRC.parent)}
    for name in ("USERNAME", "USER"):
        user = os.environ.get(name)
        if user and len(user) >= 3:
            fragments.add(user)
    return sorted(f for f in fragments if f and f not in ("/", "\\"))


def find_local_path_leaks(value: object, extra: Sequence[str] = ()) -> list[str]:
    """Strings that look like absolute local paths or contain this machine's home or user name."""
    fragments = [*_forbidden_fragments(), *extra]
    leaks: list[str] = []

    def visit(item: object) -> None:
        if isinstance(item, str):
            lowered = item.lower()
            if (
                _DRIVE_PATH.search(item)
                or item.startswith(("\\\\", "/home/", "/Users/", "/tmp/"))
                or any(fragment.lower() in lowered for fragment in fragments)
            ):
                leaks.append(item)
        elif isinstance(item, Mapping):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, list | tuple):
            for child in item:
                visit(child)

    visit(value)
    return leaks


def dumps_deterministic(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_json_atomic(path: Path, value: Any) -> None:
    """Write deterministic JSON through a temporary file in the same folder, then rename."""
    text = dumps_deterministic(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SourceError(f"cannot read manifest: {type(error).__name__}") from error
    return validate_manifest(data)


# --- network -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchedStream:
    final_url: str
    content_length: int | None
    chunks: Iterator[bytes]


Fetcher = Callable[[str], AbstractContextManager[FetchedStream]]


class _HuggingFaceRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not is_allowed_delivery_url(newurl):
            host = urllib.parse.urlsplit(newurl).hostname
            raise DownloadError(f"refused redirect to a non-Hugging Face location ({host!r})")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_HuggingFaceRedirectHandler)


def _request(url: str) -> urllib.request.Request:
    # A generic client name only; no credentials, tokens or personal details are sent.
    return urllib.request.Request(url, headers={"User-Agent": "secondlook-dataset-inspector"})


def _http_failure(error: urllib.error.HTTPError) -> DownloadError:
    if error.code in (401, 403):
        return DownloadError(f"HTTP {error.code}: authentication was requested; stopping")
    return DownloadError(f"HTTP {error.code}")


@contextmanager
def urllib_fetch(url: str) -> Iterator[FetchedStream]:
    if not is_allowed_delivery_url(url):
        raise DownloadError("only https URLs on Hugging Face hosts may be fetched")
    try:
        response = _opener().open(_request(url), timeout=TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        raise _http_failure(error) from error
    with response:
        length = response.headers.get("Content-Length")
        yield FetchedStream(
            final_url=response.geturl(),
            content_length=int(length) if length is not None and length.isdigit() else None,
            chunks=iter(lambda: response.read(CHUNK_BYTES), b""),
        )


def fetch_metadata(url: str) -> Any:
    """GET a JSON document from the Hugging Face API for this dataset only."""
    if not url.startswith(API_BASE + "/"):
        raise SourceError("metadata may only be read from this dataset's API")
    with urllib_fetch(url) as stream:
        data = bytearray()
        for chunk in stream.chunks:
            data.extend(chunk)
            if len(data) > MAX_METADATA_BYTES:
                raise SourceError("metadata response is unexpectedly large")
    return json.loads(bytes(data))


def resolve_source(get_json: Callable[[str], Any] = fetch_metadata) -> dict[str, Any]:
    """Resolve ``main`` to a commit and build a manifest from that commit's file listing."""
    info = get_json(f"{API_BASE}/revision/main")
    if not isinstance(info, dict):
        raise SourceError("unexpected revision metadata")
    if info.get("gated") not in (False, None) or info.get("private") not in (False, None):
        raise SourceError("the dataset is gated or private; stopping")
    revision = validate_revision(info.get("sha"))
    tree = get_json(f"{API_BASE}/tree/{revision}/{CONFIGURATION}")
    return new_manifest(revision, files_from_tree(revision, tree))


# --- download ----------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    destination: Path,
    expected_size: int,
    expected_sha256: str,
    fetch: Fetcher = urllib_fetch,
) -> str:
    """Download ``url`` to ``destination``; return ``"downloaded"`` or ``"reused"``."""
    validate_sha256(expected_sha256)
    if type(expected_size) is not int or not 0 < expected_size <= MAX_FILE_BYTES:
        raise DownloadError("expected size is out of range")
    if not is_allowed_delivery_url(url):
        raise DownloadError("only https URLs on Hugging Face hosts may be downloaded")
    if destination.exists():
        if destination.stat().st_size == expected_size and sha256_file(destination) == (
            expected_sha256
        ):
            return "reused"
        raise DownloadError(f"{destination.name} exists but does not match; it was not changed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)
    digest = hashlib.sha256()
    received = 0
    try:
        with fetch(url) as stream, part.open("xb") as handle:
            if not is_allowed_delivery_url(stream.final_url):
                raise DownloadError("download ended on a non-Hugging Face location")
            if stream.content_length is not None and stream.content_length != expected_size:
                raise DownloadError(
                    f"server reports {stream.content_length} bytes, expected {expected_size}"
                )
            for chunk in stream.chunks:
                received += len(chunk)
                if received > expected_size:
                    raise DownloadError(f"download exceeded the expected {expected_size} bytes")
                digest.update(chunk)
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if received != expected_size:
            raise DownloadError(f"incomplete download: {received} of {expected_size} bytes")
        if digest.hexdigest() != expected_sha256:
            raise DownloadError(f"SHA-256 mismatch for {destination.name}")
        if destination.exists():
            raise DownloadError(f"{destination.name} appeared during download; not overwritten")
        os.rename(part, destination)
    except DownloadError:
        part.unlink(missing_ok=True)
        raise
    except (OSError, ValueError) as error:
        part.unlink(missing_ok=True)
        raise DownloadError(f"download failed: {type(error).__name__}") from error
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return "downloaded"


def utc_timestamp(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def download_all(
    manifest: dict[str, Any], root: Path, fetch: Fetcher = urllib_fetch
) -> dict[str, str]:
    validate_manifest(manifest)
    outcomes: dict[str, str] = {}
    for item in manifest["splits"]:
        outcomes[item["split"]] = download_file(
            item["url"], root / item["local_path"], item["size_bytes"], item["sha256"], fetch
        )
    return outcomes


def verify_local_files(manifest: dict[str, Any], root: Path) -> None:
    for item in manifest["splits"]:
        path = root / item["local_path"]
        if not path.is_file():
            raise SourceError(f"missing local file for {item['split']!r}; run download first")
        if path.stat().st_size != item["size_bytes"] or sha256_file(path) != item["sha256"]:
            raise SourceError(f"local file for {item['split']!r} does not match the manifest")


# --- reading -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitData:
    columns: tuple[tuple[str, str], ...]
    rows: tuple[dict[str, Any], ...]


def read_parquet(path: Path) -> SplitData:
    """All rows in file order, read with DuckDB without loading or installing extensions."""
    import duckdb

    connection = duckdb.connect(
        ":memory:",
        config={"autoinstall_known_extensions": False, "autoload_known_extensions": False},
    )
    try:
        described = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
        ).fetchall()
        cursor = connection.execute(
            "SELECT * FROM read_parquet(?, file_row_number = true) ORDER BY file_row_number",
            [str(path)],
        )
        names = [d[0] for d in cursor.description or ()]
        rows = tuple(
            {k: v for k, v in zip(names, row, strict=True) if k != "file_row_number"}
            for row in cursor.fetchall()
        )
    finally:
        connection.close()
    return SplitData(tuple((str(name), str(kind)) for name, kind, *_ in described), rows)


# --- analysis ----------------------------------------------------------------------------


def normalize_question(text: str) -> str:
    """Conservative question key: NFKC, casefold, collapse whitespace. Nothing else."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _is_text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def summarize(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": float(statistics.median(values)),
        "mean": round(math.fsum(values) / len(values), 6),
        "max": max(values),
    }


def check_schema(columns: Sequence[tuple[str, str]]) -> dict[str, bool]:
    """Fail closed unless question_id, question and answer.aliases are identifiable."""
    types = dict(columns)
    problems = []
    if types.get("question_id") != "VARCHAR":
        problems.append("question_id VARCHAR column not found")
    if types.get("question") != "VARCHAR":
        problems.append("question VARCHAR column not found")
    answer = types.get("answer", "")
    if not _ALIAS_FIELD.search(answer):
        problems.append("answer STRUCT with field aliases VARCHAR[] not found")
    if problems:
        raise SchemaError("; ".join(problems))

    def has(field: str, kind: str) -> bool:
        return (
            re.search(rf"(?:^STRUCT\(|, )\"?{field}\"? {re.escape(kind)}(?:, |\)$)", answer)
            is not None
        )

    return {
        "normalized_aliases": has("normalized_aliases", "VARCHAR[]"),
        "type": has("type", "VARCHAR"),
        "value": has("value", "VARCHAR"),
        "question_source": types.get("question_source") == "VARCHAR",
    }


def _value_paths(value: object, path: str, out: set[str]) -> None:
    """Paths holding non-blank text or any other non-null scalar (numbers, booleans)."""
    if isinstance(value, str):
        if value.strip():
            out.add(path)
    elif value is not None and not isinstance(value, Mapping | list | tuple):
        out.add(path)
    elif isinstance(value, Mapping):
        for key in sorted(value):
            _value_paths(value[key], f"{path}.{key}", out)
    elif isinstance(value, list | tuple):
        for child in value:
            _value_paths(child, f"{path}[]", out)


def _duplicates(counter: Counter[str]) -> dict[str, int]:
    repeated = [c for c in counter.values() if c > 1]
    return {"values_repeated": len(repeated), "extra_rows": sum(c - 1 for c in repeated)}


def _alias_check(alias: object) -> str:
    """Why the exact matcher would reject one alias, or ``"ok"``."""
    if not isinstance(alias, str):
        return "non_string"
    if not alias.strip():
        return "blank"
    try:
        normalized = normalize_answer(alias)
    except MatchingError:
        return "invalid_unicode"
    return "ok" if normalized.normalized_text else "normalizes_to_empty"


def analyze_split(data: SplitData) -> dict[str, Any]:
    optional = check_schema(data.columns)
    rows = data.rows
    ids: Counter[str] = Counter()
    exact_questions: Counter[str] = Counter()
    normalized_questions: Counter[str] = Counter()
    malformed: Counter[str] = Counter()
    alias_problems: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    answer_types: Counter[str] = Counter()
    extra_value_rows: Counter[str] = Counter()
    alias_counts: list[float] = []
    question_lengths: list[float] = []
    alias_lengths: list[float] = []
    matcher_rejects = no_usable_alias = usable = 0
    records_with_duplicate_aliases = collapsed_aliases = 0
    provided_equal = provided_differ = ours_only = provided_only = 0
    provided_examples: list[dict[str, Any]] = []
    rejected_examples: list[dict[str, Any]] = []

    for row in rows:
        qid, question, answer = row.get("question_id"), row.get("question"), row.get("answer")
        id_ok = _is_text(qid)
        question_ok = _is_text(question)
        if _is_text(qid):
            ids[qid] += 1
        else:
            malformed["null_or_blank_question_id"] += 1
        if _is_text(question):
            exact_questions[question] += 1
            normalized_questions[normalize_question(question)] += 1
            question_lengths.append(len(question))
        else:
            malformed["null_or_blank_question"] += 1
        if optional["question_source"]:
            sources[str(row.get("question_source"))] += 1

        paths: set[str] = set()
        for column, value in row.items():
            if column not in ("question_id", "question", "answer"):
                _value_paths(value, column, paths)
        extra_value_rows.update(paths)

        if not isinstance(answer, Mapping):
            malformed["answer_not_struct"] += 1
            aliases: object = None
        else:
            aliases = answer.get("aliases")
            if optional["type"]:
                answer_types[str(answer.get("type"))] += 1
        if not isinstance(aliases, list):
            malformed["aliases_not_list"] += 1
            alias_list: list[object] = []
        else:
            alias_list = aliases
        alias_counts.append(len(alias_list))
        if not alias_list:
            malformed["no_aliases"] += 1

        ok_normalized: list[str] = []
        for alias in alias_list:
            reason = _alias_check(alias)
            alias_problems[reason] += 1
            if isinstance(alias, str):
                alias_lengths.append(len(alias))
            if reason == "ok":
                assert isinstance(alias, str)
                ok_normalized.append(normalize_answer(alias).normalized_text)
        if not ok_normalized:
            no_usable_alias += 1
        collapsed = len(ok_normalized) - len(set(ok_normalized))
        if collapsed:
            records_with_duplicate_aliases += 1
            collapsed_aliases += collapsed

        try:
            match_answer_aliases("", alias_list if isinstance(aliases, list) else aliases)  # type: ignore[arg-type]
            matcher_ok = True
        except MatchingError:
            matcher_ok = False
            matcher_rejects += 1
            if len(rejected_examples) < EXAMPLE_LIMIT:
                rejected_examples.append(
                    {
                        "question_id": qid,
                        "rejected_aliases": [a for a in alias_list if _alias_check(a) != "ok"],
                        "usable_alias_count": len(ok_normalized),
                    }
                )
        if id_ok and question_ok and matcher_ok:
            usable += 1

        if optional["normalized_aliases"] and isinstance(answer, Mapping) and ok_normalized:
            provided_raw = answer.get("normalized_aliases")
            provided = (
                {p for p in provided_raw if isinstance(p, str)}
                if isinstance(provided_raw, list)
                else set()
            )
            ours = set(ok_normalized)
            if ours == provided:
                provided_equal += 1
            else:
                provided_differ += 1
                ours_only += len(ours - provided)
                provided_only += len(provided - ours)
                if len(provided_examples) < EXAMPLE_LIMIT:
                    provided_examples.append(
                        {
                            "question_id": qid,
                            "aliases": list(alias_list),
                            "ours_only": sorted(ours - provided),
                            "provided_only": sorted(provided - ours),
                        }
                    )

    sample_rows = sorted(
        (r for r in rows if _is_text(r.get("question_id"))),
        key=lambda r: (
            hashlib.sha256(r["question_id"].encode("utf-8")).hexdigest(),
            r["question_id"],
        ),
    )[:SAMPLE_LIMIT]
    sample = [
        {
            "question_id": r["question_id"],
            "question": r.get("question"),
            "aliases": (r.get("answer") or {}).get("aliases"),
            "question_source": r.get("question_source"),
            "answer_type": (r.get("answer") or {}).get("type"),
        }
        for r in sample_rows
    ]
    total_aliases = sum(alias_problems.values())
    return {
        "row_count": len(rows),
        "columns": [{"name": n, "type": t} for n, t in data.columns],
        "optional_fields_present": optional,
        "question_ids": {
            "null_or_blank": malformed["null_or_blank_question_id"],
            "distinct": len(ids),
            "duplicates": _duplicates(ids),
        },
        "questions": {
            "null_or_blank": malformed["null_or_blank_question"],
            "exact_duplicates": _duplicates(exact_questions),
            "conservative_normalized_duplicates": _duplicates(normalized_questions),
            "character_length": summarize(question_lengths),
        },
        "answers": {
            "answer_not_struct": malformed["answer_not_struct"],
            "aliases_not_list": malformed["aliases_not_list"],
            "records_with_no_aliases": malformed["no_aliases"],
            "alias_count_per_record": summarize(alias_counts),
            "alias_count_per_record_excluding_empty": summarize([c for c in alias_counts if c]),
            "total_aliases": total_aliases,
            "alias_check": {key: alias_problems[key] for key in sorted(alias_problems)},
            "records_rejected_by_exact_matcher": matcher_rejects,
            "rejected_record_examples": rejected_examples,
            "records_with_no_usable_alias": no_usable_alias,
            "records_with_duplicate_normalized_aliases": records_with_duplicate_aliases,
            "aliases_collapsed_by_normalization": collapsed_aliases,
            "alias_character_length": summarize(alias_lengths),
            "provided_normalized_aliases_diagnostic": {
                "records_compared": provided_equal + provided_differ,
                "records_same_set": provided_equal,
                "records_different_set": provided_differ,
                "normalized_aliases_only_ours": ours_only,
                "normalized_aliases_only_provided": provided_only,
                "examples": provided_examples,
            },
        },
        "usable_records": usable,
        "question_source_counts": dict(sorted(sources.items())),
        "answer_type_counts": dict(sorted(answer_types.items())),
        "rows_with_values_outside_question_and_answer": dict(sorted(extra_value_rows.items())),
        "sample": sample,
    }


def overlap(
    first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Question-ID and question-text overlap between two splits, with a few example IDs."""

    def keyed(
        rows: Sequence[dict[str, Any]], key: Callable[[dict[str, Any]], str | None]
    ) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for row in rows:
            qid = row.get("question_id")
            value = key(row)
            if value is not None and _is_text(qid):
                out.setdefault(value, []).append(qid)
        return out

    def question(row: dict[str, Any]) -> str | None:
        q = row.get("question")
        return q if _is_text(q) else None

    def normalized(row: dict[str, Any]) -> str | None:
        q = question(row)
        return None if q is None else normalize_question(q)

    def ident(row: dict[str, Any]) -> str | None:
        q = row.get("question_id")
        return q if _is_text(q) else None

    result: dict[str, dict[str, Any]] = {}
    for name, key in (
        ("question_id", ident),
        ("exact_question_text", question),
        ("conservative_normalized_question_text", normalized),
    ):
        a, b = keyed(first, key), keyed(second, key)
        shared = set(a) & set(b)
        example_ids = sorted({qid for value in shared for qid in a[value] + b[value]})
        result[name] = {
            "shared_values": len(shared),
            "example_question_ids": example_ids[:EXAMPLE_LIMIT],
        }
    return result


def inspect_manifest(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    validate_manifest(manifest)
    verify_local_files(manifest, root)
    splits: dict[str, Any] = {}
    rows: dict[str, tuple[dict[str, Any], ...]] = {}
    failures: list[dict[str, str]] = []
    for item in manifest["splits"]:
        data = read_parquet(root / item["local_path"])
        rows[item["split"]] = data.rows
        try:
            splits[item["split"]] = analyze_split(data)
        except SchemaError as error:
            failures.append({"split": item["split"], "error": str(error)})
    return build_report(manifest, splits, rows, failures)


def build_report(
    manifest: Mapping[str, Any],
    splits: Mapping[str, Any],
    rows: Mapping[str, Sequence[dict[str, Any]]],
    failures: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    cross = {
        f"{a}__{b}": overlap(rows[a], rows[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
        if a in rows and b in rows
    }
    report = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "inspection_script_version": INSPECTION_SCRIPT_VERSION,
        "matching_rule_version": MATCHING_RULE_VERSION,
        "question_dedup_normalization_version": QUESTION_DEDUP_NORMALIZATION_VERSION,
        "source": {
            "repository": manifest["source_repository"],
            "revision": manifest["source_revision"],
            "configuration": manifest["configuration"],
            "files": {
                item["split"]: {"sha256": item["sha256"], "size_bytes": item["size_bytes"]}
                for item in manifest["splits"]
            },
        },
        "sample_rule": SAMPLE_RULE,
        "example_limit": EXAMPLE_LIMIT,
        "usage_note": USAGE_NOTE,
        "blocking_schema_failures": list(failures),
        "splits": dict(splits),
        "cross_split_overlap": cross,
    }
    leaks = find_local_path_leaks(report)
    if leaks:
        raise SourceError(f"report contains local paths: {leaks[:3]}")
    return report


def manifest_with_inspection(manifest: dict[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    if report["blocking_schema_failures"]:
        raise SchemaError("not updating the manifest: the report has blocking schema failures")
    updated = json.loads(json.dumps(manifest))
    for item in updated["splits"]:
        split = report["splits"][item["split"]]
        item["row_count"] = split["row_count"]
        item["schema"] = split["columns"]
    return validate_manifest(updated)


# --- command line ------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inspect_triviaqa.py",
        description=(
            "Pin, download and inspect TriviaQA unfiltered.nocontext. Nothing runs without a "
            "subcommand; only 'pin' and 'download' use the network."
        ),
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="manifest path")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "pin", help="resolve the current commit and write the manifest (metadata only)"
    )
    download = commands.add_parser("download", help="download exactly the files in the manifest")
    download.add_argument("--root", type=Path, default=Path("."), help="repository root")
    inspect = commands.add_parser("inspect", help="inspect the local files (no network)")
    inspect.add_argument("--root", type=Path, default=Path("."), help="repository root")
    inspect.add_argument("--output", type=Path, default=None, help="report path")
    inspect.add_argument(
        "--update-manifest", action="store_true", help="record row counts and schema"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "pin":
            manifest = resolve_source()
            if args.manifest.exists():
                existing = load_manifest(args.manifest)
                if existing["source_revision"] != manifest["source_revision"]:
                    raise SourceError("manifest exists with a different revision; not overwritten")
                print(f"manifest already pinned to {existing['source_revision']}")
                return 0
            write_json_atomic(args.manifest, manifest)
            print(f"pinned {manifest['source_revision']}")
            return 0
        manifest = load_manifest(args.manifest)
        if args.command == "download":
            outcomes = download_all(manifest, args.root)
            if manifest["retrieved_at_utc"] is None:
                manifest["retrieved_at_utc"] = utc_timestamp()
                write_json_atomic(args.manifest, validate_manifest(manifest))
            print(json.dumps(outcomes, sort_keys=True))
            return 0
        report = inspect_manifest(manifest, args.root)
        output = args.output or DEFAULT_REPORT_DIR / (
            f"triviaqa_unfiltered_nocontext_{manifest['source_revision'][:12]}.json"
        )
        write_json_atomic(output, report)
        print(f"report written to {output.as_posix()}")
        if report["blocking_schema_failures"]:
            print("blocking schema failures:", report["blocking_schema_failures"])
            return 2
        if args.update_manifest:
            write_json_atomic(args.manifest, manifest_with_inspection(manifest, report))
            print("manifest updated with row counts and schema")
        return 0
    except (SourceError, DownloadError, SchemaError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
