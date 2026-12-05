"""Tests for experiments/inspect_triviaqa.py.

No test uses the network. Every Parquet file here is synthetic, written with
DuckDB into a temporary folder, and is not TriviaQA data.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from http.client import HTTPMessage
from pathlib import Path
from typing import Any

import duckdb
import pytest

import inspect_triviaqa as it
from secondlook.matching import normalize_answer

REV = "0123456789abcdef0123456789abcdef01234567"
ROOT = Path(__file__).resolve().parents[1]


# --- helpers ------------------------------------------------------------------------------


def tree_entry(split: str, size: int = 100, sha: str = "a" * 64) -> dict[str, Any]:
    return {
        "type": "file",
        "path": f"unfiltered.nocontext/{split}-00000-of-00001.parquet",
        "size": size,
        "lfs": {"oid": sha, "size": size, "pointerSize": 130},
    }


def good_tree() -> list[dict[str, Any]]:
    return [tree_entry(s) for s in ("test", "train", "validation")]


def good_manifest() -> dict[str, Any]:
    return it.new_manifest(REV, it.files_from_tree(REV, good_tree()))


def fake_fetch(
    chunks: Sequence[bytes],
    final_url: str = "https://cdn-lfs.hf.co/x",
    content_length: int | None = None,
    error_after: int | None = None,
) -> it.Fetcher:
    @contextmanager
    def fetch(url: str) -> Iterator[it.FetchedStream]:
        def gen() -> Iterator[bytes]:
            for index, chunk in enumerate(chunks):
                if error_after is not None and index == error_after:
                    raise ConnectionResetError("synthetic reset")
                yield chunk

        yield it.FetchedStream(final_url, content_length, gen())

    return fetch


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


URL = it.pinned_url(REV, "train")
EXTRA_SHARD = "unfiltered.nocontext/train-00001-of-00002.parquet"

ANSWER_TYPE = (
    "STRUCT(aliases VARCHAR[], normalized_aliases VARCHAR[], matched_wiki_entity_name VARCHAR, "
    'normalized_matched_wiki_entity_name VARCHAR, normalized_value VARCHAR, "type" VARCHAR, '
    '"value" VARCHAR)'
)
COLUMNS_SQL = (
    "question VARCHAR, question_id VARCHAR, question_source VARCHAR, "
    "entity_pages STRUCT(title VARCHAR[], wiki_context VARCHAR[]), "
    f"answer {ANSWER_TYPE}"
)


def answer(aliases: list[str] | None, provided: list[str] | None = None) -> dict[str, Any] | None:
    if aliases is None:
        return None
    if provided is None:
        provided = sorted({n for a in aliases if (n := normalize_answer(a).normalized_text)})
    return {
        "aliases": aliases,
        "normalized_aliases": provided,
        "matched_wiki_entity_name": "",
        "normalized_matched_wiki_entity_name": "",
        "normalized_value": "",
        "type": "WikipediaEntity" if aliases else "",
        "value": aliases[0] if aliases else "",
    }


def write_parquet(
    path: Path, rows: Sequence[tuple[Any, ...]], columns_sql: str = COLUMNS_SQL
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"CREATE TABLE t ({columns_sql})")
        if rows:
            marks = ", ".join("?" for _ in rows[0])
            con.executemany(f"INSERT INTO t VALUES ({marks})", [list(r) for r in rows])
        target = path.as_posix().replace("'", "''")
        con.execute(f"COPY t TO '{target}' (FORMAT parquet)")
    finally:
        con.close()


EMPTY_PAGES: dict[str, list[str]] = {"title": [], "wiki_context": []}

TRAIN_ROWS = [
    (
        "Who painted the Mona Lisa?",
        "q1",
        "src-a",
        EMPTY_PAGES,
        answer(["Leonardo da Vinci", "Da Vinci"]),
    ),
    ("Capital of France?", "q2", "src-a", EMPTY_PAGES, answer(["Paris", "PARIS", "paris."])),
    ("capital  of FRANCE?", "q3", "src-b", EMPTY_PAGES, answer(["Paris"])),
    ("Capital of France?", "q4", "src-b", EMPTY_PAGES, answer(["Paris"])),
    ("Which symbol?", "q5", "src-b", EMPTY_PAGES, answer(["@", "At sign"])),
    ("   ", "q6", "src-b", EMPTY_PAGES, answer(["x"])),
    ("No answer here?", "q7", "src-b", EMPTY_PAGES, answer([])),
    ("Null answer?", "q8", "src-b", EMPTY_PAGES, None),
    ("Blank id?", " ", "src-b", EMPTY_PAGES, answer(["y"])),
    ("Duplicate id?", "q1", "src-b", EMPTY_PAGES, answer(["z"], provided=["different"])),
    ("Evidence?", "q9", "src-b", {"title": ["T"], "wiki_context": ["text"]}, answer(["w"])),
]


def write_split_files(
    root: Path, rows_by_split: Mapping[str, Sequence[tuple[Any, ...]]]
) -> dict[str, Any]:
    files = {}
    for split in it.SPLITS:
        path = root / str(it.local_path(REV, split))
        write_parquet(path, rows_by_split[split])
        data = path.read_bytes()
        files[split] = {
            "split": split,
            "url": it.pinned_url(REV, split),
            "local_path": str(it.local_path(REV, split)),
            "size_bytes": len(data),
            "sha256": sha(data),
            "row_count": None,
            "schema": None,
        }
    return it.new_manifest(REV, files)


# --- pinned source ------------------------------------------------------------------------


def test_revision_must_be_full_lowercase_sha() -> None:
    assert it.validate_revision(REV) == REV
    for bad in ["main", REV[:-1], REV + "0", REV.upper(), "g" * 40, None, 1]:
        with pytest.raises(it.SourceError):
            it.validate_revision(bad)


def test_pinned_url_and_local_path() -> None:
    assert it.pinned_url(REV, "train") == (
        "https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/"
        f"{REV}/unfiltered.nocontext/train-00000-of-00001.parquet"
    )
    assert str(it.local_path(REV, "test")) == (
        f"data/raw/triviaqa/{REV}/unfiltered.nocontext/test-00000-of-00001.parquet"
    )
    with pytest.raises(it.SourceError):
        it.pinned_url("main", "train")
    with pytest.raises(it.SourceError, match="unknown split"):
        it.pinned_url(REV, "dev")


@pytest.mark.parametrize(
    "url",
    [
        URL.replace("https://", "http://"),
        URL.replace(REV, "main"),
        URL.replace("unfiltered.nocontext", "rc.nocontext"),
        URL.replace("mandarjoshi/trivia_qa", "other/trivia_qa"),
        URL.replace("train-00000", "train-00001"),
        URL + "?download=true",
    ],
)
def test_recorded_url_must_be_exactly_pinned(url: str) -> None:
    with pytest.raises(it.SourceError):
        it.validate_pinned_url(url, REV, "train")


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        (URL, True),
        ("https://cdn-lfs.hf.co/repos/x", True),
        ("https://cas-bridge.xethub.hf.co/xet-bridge-us/x", True),
        ("https://cdn-lfs.huggingface.co/x", True),
        ("http://cdn-lfs.hf.co/x", False),
        ("https://example.com/x", False),
        ("https://huggingface.co.example.com/x", False),
        ("https://hf.co.example.com/x", False),
        ("https://user:pw@huggingface.co/x", False),
        ("https://huggingface.co:8443/x", False),
        ("ftp://huggingface.co/x", False),
        ("https://huggingface.co:notaport/x", False),
    ],
)
def test_delivery_hosts(url: str, allowed: bool) -> None:
    assert it.is_allowed_delivery_url(url) is allowed


def test_redirect_handler_refuses_other_hosts() -> None:
    handler = it._HuggingFaceRedirectHandler()
    request = urllib.request.Request(URL)
    headers = HTTPMessage()
    with pytest.raises(it.DownloadError, match="refused redirect"):
        handler.redirect_request(request, None, 302, "Found", headers, "https://example.com/f")  # type: ignore[arg-type]
    with pytest.raises(it.DownloadError, match="refused redirect"):
        handler.redirect_request(request, None, 302, "Found", headers, "http://cdn-lfs.hf.co/f")  # type: ignore[arg-type]
    ok = handler.redirect_request(request, None, 302, "Found", headers, "https://cdn-lfs.hf.co/f")  # type: ignore[arg-type]
    assert ok is not None and ok.full_url == "https://cdn-lfs.hf.co/f"


def test_tree_with_exact_files_builds_pinned_entries() -> None:
    files = it.files_from_tree(REV, good_tree())
    assert list(files) == ["test", "train", "validation"]
    assert all(REV in f["url"] and "/main/" not in f["url"] for f in files.values())


@pytest.mark.parametrize(
    ("tree", "message"),
    [
        (
            [*good_tree(), tree_entry("train", sha="b" * 64) | {"path": EXTRA_SHARD}],
            "unexpected entry",
        ),
        (good_tree()[:2], "missing expected files"),
        (
            [
                tree_entry("test"),
                tree_entry("train", size=it.MAX_FILE_BYTES + 1),
                tree_entry("validation"),
            ],
            "too large",
        ),
        (
            [
                tree_entry("test"),
                tree_entry("train", size=30_000_000),
                tree_entry("validation", size=30_000_000),
            ],
            "exceeds the limit",
        ),
        (
            [tree_entry("test") | {"lfs": None}, tree_entry("train"), tree_entry("validation")],
            "not an LFS file",
        ),
        (
            [tree_entry("test") | {"size": 5}, tree_entry("train"), tree_entry("validation")],
            "inconsistent",
        ),
        (
            [tree_entry("test", sha="A" * 64), tree_entry("train"), tree_entry("validation")],
            "sha256",
        ),
        ({"not": "a list"}, "must be a list"),
    ],
)
def test_tree_rejections(tree: Any, message: str) -> None:
    with pytest.raises(it.SourceError, match=message):
        it.files_from_tree(REV, tree)


def test_resolve_source_pins_the_resolved_commit() -> None:
    calls: list[str] = []

    def get_json(url: str) -> Any:
        calls.append(url)
        if url.endswith("/revision/main"):
            return {"sha": REV, "gated": False, "private": False}
        return good_tree()

    manifest = it.resolve_source(get_json)
    assert manifest["source_revision"] == REV
    assert calls[1].endswith(f"/tree/{REV}/unfiltered.nocontext")
    assert "/main/" not in json.dumps(manifest)


@pytest.mark.parametrize(
    "info", [{"sha": REV, "gated": "auto"}, {"sha": REV, "private": True}, {"sha": "main"}, []]
)
def test_resolve_source_stops_on_gated_private_or_unpinnable(info: Any) -> None:
    with pytest.raises(it.SourceError):
        it.resolve_source(lambda url: info if url.endswith("/main") else good_tree())


def test_metadata_only_from_this_dataset_api() -> None:
    with pytest.raises(it.SourceError):
        it.fetch_metadata("https://huggingface.co/api/datasets/other/repo/revision/main")


# --- manifest -----------------------------------------------------------------------------


def test_manifest_round_trip_and_validation(tmp_path: Path) -> None:
    manifest = good_manifest()
    path = tmp_path / "m.json"
    it.write_json_atomic(path, manifest)
    assert it.load_manifest(path) == manifest
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["splits"][0].update(url=m["splits"][0]["url"].replace(REV, "main")),
        lambda m: m["splits"][0].update(local_path="C:/data/train.parquet"),
        lambda m: m["splits"][0].update(local_path="/abs/train.parquet"),
        lambda m: m["splits"][0].update(size_bytes=it.MAX_FILE_BYTES + 1),
        lambda m: m["splits"][0].update(row_count=-1),
        lambda m: m["splits"].reverse(),
        lambda m: m.update(extra=1),
        lambda m: m.update(configuration="rc.nocontext"),
        lambda m: m.update(source_revision="main"),
        lambda m: m.update(retrieved_at_utc="yesterday"),
        lambda m: m["splits"][0].update(schema=[{"name": "x"}]),
    ],
)
def test_manifest_rejections(mutate: Any) -> None:
    manifest = good_manifest()
    mutate(manifest)
    with pytest.raises(it.SourceError):
        it.validate_manifest(manifest)


def test_local_path_leak_detection() -> None:
    assert it.find_local_path_leaks({"a": "C:\\Users\\x"})
    assert it.find_local_path_leaks(["see D:/data"])
    assert it.find_local_path_leaks({"k": str(Path.home() / "x")})
    assert it.find_local_path_leaks("\\\\server\\share")
    assert not it.find_local_path_leaks({"url": URL, "p": "data/raw/x.parquet", "n": 3})


def test_deterministic_json_is_sorted_and_rejects_nan() -> None:
    assert it.dumps_deterministic({"b": 1, "a": [2]}) == '{\n  "a": [\n    2\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError):
        it.dumps_deterministic({"x": float("nan")})


# --- download -----------------------------------------------------------------------------


def test_sha256_file_streams_large_files(tmp_path: Path) -> None:
    data = bytes(range(256)) * (3 * it.CHUNK_BYTES // 256 + 7)
    path = tmp_path / "f"
    path.write_bytes(data)
    assert it.sha256_file(path) == sha(data)


def test_download_success_is_atomic(tmp_path: Path) -> None:
    data = b"abc" * 1000
    dest = tmp_path / "sub" / "train.parquet"
    result = it.download_file(
        URL, dest, len(data), sha(data), fake_fetch([data[:1000], data[1000:]])
    )
    assert result == "downloaded"
    assert dest.read_bytes() == data
    assert not list(dest.parent.glob("*.part"))


def test_matching_existing_file_is_reused_without_fetching(tmp_path: Path) -> None:
    data = b"payload"
    dest = tmp_path / "f.parquet"
    dest.write_bytes(data)

    @contextmanager
    def never(url: str) -> Iterator[it.FetchedStream]:
        raise AssertionError("must not fetch")
        yield  # pragma: no cover

    assert it.download_file(URL, dest, len(data), sha(data), never) == "reused"


@pytest.mark.parametrize("existing", [b"other!!", b"payload but longer"])
def test_mismatched_existing_file_is_rejected_and_kept(tmp_path: Path, existing: bytes) -> None:
    data = b"payload"
    dest = tmp_path / "f.parquet"
    dest.write_bytes(existing)
    with pytest.raises(it.DownloadError, match="does not match"):
        it.download_file(URL, dest, len(data), sha(data), fake_fetch([data]))
    assert dest.read_bytes() == existing


@pytest.mark.parametrize(
    ("fetch", "message"),
    [
        (fake_fetch([b"0123456789", b"x"]), "exceeded"),
        (fake_fetch([b"01234"]), "incomplete"),
        (fake_fetch([b"0123456789"], content_length=11), "server reports"),
        (fake_fetch([b"0123456789"], final_url="https://example.com/f"), "non-Hugging Face"),
        (fake_fetch([b"01234", b"56789"], error_after=1), "ConnectionResetError"),
        (fake_fetch([b"9876543210"]), "SHA-256 mismatch"),
    ],
)
def test_failed_downloads_leave_nothing(tmp_path: Path, fetch: it.Fetcher, message: str) -> None:
    data = b"0123456789"
    dest = tmp_path / "f.parquet"
    with pytest.raises(it.DownloadError, match=message):
        it.download_file(URL, dest, len(data), sha(data), fetch)
    assert not dest.exists()
    assert not (tmp_path / "f.parquet.part").exists()


def test_interrupt_cleans_part_file(tmp_path: Path) -> None:
    @contextmanager
    def interrupted(url: str) -> Iterator[it.FetchedStream]:
        def gen() -> Iterator[bytes]:
            yield b"01234"
            raise KeyboardInterrupt

        yield it.FetchedStream("https://cdn-lfs.hf.co/x", None, gen())

    dest = tmp_path / "f.parquet"
    with pytest.raises(KeyboardInterrupt):
        it.download_file(URL, dest, 10, sha(b"0123456789"), interrupted)
    assert not (tmp_path / "f.parquet.part").exists()


def test_stale_part_file_is_replaced(tmp_path: Path) -> None:
    data = b"0123456789"
    (tmp_path / "f.parquet.part").write_bytes(b"stale junk")
    it.download_file(URL, tmp_path / "f.parquet", len(data), sha(data), fake_fetch([data]))
    assert (tmp_path / "f.parquet").read_bytes() == data
    assert not (tmp_path / "f.parquet.part").exists()


@pytest.mark.parametrize(
    ("url", "size", "digest"),
    [
        (URL.replace("https", "http"), 10, "a" * 64),
        ("https://example.com/f", 10, "a" * 64),
        (URL, 0, "a" * 64),
        (URL, it.MAX_FILE_BYTES + 1, "a" * 64),
        (URL, 10, "bad"),
    ],
)
def test_download_argument_validation(tmp_path: Path, url: str, size: int, digest: str) -> None:
    with pytest.raises((it.DownloadError, it.SourceError)):
        it.download_file(url, tmp_path / "f", size, digest, fake_fetch([b"x"]))
    assert not list(tmp_path.iterdir())


# --- question normalization ---------------------------------------------------------------


def test_conservative_question_normalization() -> None:
    assert it.normalize_question("  What   is\tTHE capital?\n") == "what is the capital?"
    assert it.normalize_question("\uff37ho?") == "who?"  # NFKC fullwidth
    assert it.normalize_question("Stra\u00dfe?") == "strasse?"  # casefold
    assert it.normalize_question("Who is 'A'?") != it.normalize_question("Who is A?")
    assert it.normalize_question("The Who?") != it.normalize_question("Who?")
    assert it.normalize_question("Paris.") != it.normalize_question("Paris")
    # Separate from answer normalization, which removes punctuation and articles.
    assert normalize_answer("The Who?").normalized_text == "who"
    assert it.normalize_question("The Who?") == "the who?"


def test_question_normalization_is_deterministic() -> None:
    text = "Caf\u00e9 \u2014 THE  question?"
    assert (
        it.normalize_question(text)
        == it.normalize_question(text)
        == "caf\u00e9 \u2014 the question?"
    )
    assert it.normalize_question("Cafe\u0301?") == it.normalize_question("Caf\u00e9?")


# --- schema and analysis ------------------------------------------------------------------


def test_schema_requires_id_question_and_aliases() -> None:
    good = [("question", "VARCHAR"), ("question_id", "VARCHAR"), ("answer", ANSWER_TYPE)]
    optional = it.check_schema(good)
    assert optional == {
        "normalized_aliases": True,
        "type": True,
        "value": True,
        "question_source": False,
    }
    with pytest.raises(it.SchemaError, match="question_id"):
        it.check_schema(good[:1] + good[2:])
    with pytest.raises(it.SchemaError, match="question VARCHAR"):
        it.check_schema([("question", "INTEGER"), *good[1:]])
    with pytest.raises(it.SchemaError, match="aliases"):
        it.check_schema([*good[:2], ("answer", "STRUCT(normalized_aliases VARCHAR[])")])
    with pytest.raises(it.SchemaError, match="aliases"):
        it.check_schema([*good[:2], ("answer", "STRUCT(aliases VARCHAR)")])


def test_analysis_counts_malformed_records(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    write_parquet(path, TRAIN_ROWS)
    report = it.analyze_split(it.read_parquet(path))
    assert report["row_count"] == len(TRAIN_ROWS)
    assert report["question_ids"] == {
        "null_or_blank": 1,
        "distinct": 9,
        "duplicates": {"values_repeated": 1, "extra_rows": 1},
    }
    questions = report["questions"]
    assert questions["null_or_blank"] == 1
    assert questions["exact_duplicates"] == {"values_repeated": 1, "extra_rows": 1}
    assert questions["conservative_normalized_duplicates"] == {
        "values_repeated": 1,
        "extra_rows": 2,
    }
    answers = report["answers"]
    assert answers["answer_not_struct"] == 1
    assert answers["aliases_not_list"] == 1
    assert answers["records_with_no_aliases"] == 2
    assert answers["alias_check"] == {"normalizes_to_empty": 1, "ok": 12}
    assert answers["records_rejected_by_exact_matcher"] == 3  # "@" record, empty list, null answer
    assert answers["records_with_no_usable_alias"] == 2
    assert answers["records_with_duplicate_normalized_aliases"] == 1
    assert answers["aliases_collapsed_by_normalization"] == 2
    assert answers["rejected_record_examples"][0] == {
        "question_id": "q5",
        "rejected_aliases": ["@"],
        "usable_alias_count": 1,
    }
    diagnostic = answers["provided_normalized_aliases_diagnostic"]
    assert diagnostic["records_different_set"] == 1
    assert diagnostic["examples"][0]["question_id"] == "q1"
    assert report["usable_records"] == 6
    assert report["rows_with_values_outside_question_and_answer"] == {
        "entity_pages.title[]": 1,
        "entity_pages.wiki_context[]": 1,
        "question_source": len(TRAIN_ROWS),
    }
    assert report["question_source_counts"] == {"src-a": 2, "src-b": 9}


def test_sample_is_stable_hash_order_and_limited(tmp_path: Path) -> None:
    rows = [(f"Question {i}?", f"id{i}", "s", EMPTY_PAGES, answer([f"A{i}"])) for i in range(25)]
    path = tmp_path / "s.parquet"
    write_parquet(path, rows)
    sample = it.analyze_split(it.read_parquet(path))["sample"]
    expected = sorted(
        (f"id{i}" for i in range(25)), key=lambda q: hashlib.sha256(q.encode()).hexdigest()
    )
    assert [s["question_id"] for s in sample] == expected[: it.SAMPLE_LIMIT]
    assert set(sample[0]) == {
        "question_id",
        "question",
        "aliases",
        "question_source",
        "answer_type",
    }


def test_schema_failure_is_reported_not_skipped(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    write_parquet(path, [("Q?", "1")], "question VARCHAR, qid VARCHAR")
    with pytest.raises(it.SchemaError):
        it.analyze_split(it.read_parquet(path))


def test_cross_split_overlap() -> None:
    a: list[dict[str, Any]] = [
        {"question_id": "x1", "question": "Who?"},
        {"question_id": "x2", "question": "What  is it?"},
        {"question_id": "s1", "question": "Shared?"},
    ]
    b: list[dict[str, Any]] = [
        {"question_id": "x1", "question": "Different?"},
        {"question_id": "y2", "question": "what is IT?"},
        {"question_id": "y3", "question": "Shared?"},
        {"question_id": None, "question": "Who?"},
    ]
    result = it.overlap(a, b)
    assert result["question_id"] == {"shared_values": 1, "example_question_ids": ["x1"]}
    assert result["exact_question_text"] == {
        "shared_values": 1,
        "example_question_ids": ["s1", "y3"],
    }
    assert result["conservative_normalized_question_text"]["shared_values"] == 2
    assert it.overlap(a, [])["question_id"]["shared_values"] == 0


def test_end_to_end_inspection_is_deterministic(tmp_path: Path) -> None:
    rows = {
        "train": TRAIN_ROWS,
        "validation": [("Capital of France?", "v1", "src-a", EMPTY_PAGES, answer(["Paris"]))],
        "test": [("Hidden?", "t1", "src-a", EMPTY_PAGES, answer([]))],
    }
    manifest = write_split_files(tmp_path, rows)
    first = it.inspect_manifest(manifest, tmp_path)
    second = it.inspect_manifest(manifest, tmp_path)
    assert it.dumps_deterministic(first) == it.dumps_deterministic(second)
    assert first["blocking_schema_failures"] == []
    assert (
        first["cross_split_overlap"]["train__validation"]["exact_question_text"]["shared_values"]
        == 1
    )
    assert first["splits"]["test"]["answers"]["records_with_no_aliases"] == 1
    assert not it.find_local_path_leaks(first, extra=[str(tmp_path)])
    updated = it.manifest_with_inspection(manifest, first)
    assert [s["row_count"] for s in updated["splits"]] == [len(TRAIN_ROWS), 1, 1]
    assert updated["splits"][0]["schema"][0] == {"name": "question", "type": "VARCHAR"}
    assert not it.find_local_path_leaks(updated, extra=[str(tmp_path)])


def test_inspection_refuses_files_that_do_not_match_manifest(tmp_path: Path) -> None:
    rows = {s: [("Q?", f"{s}1", "src", EMPTY_PAGES, answer(["A"]))] for s in it.SPLITS}
    manifest = write_split_files(tmp_path, rows)
    path = tmp_path / manifest["splits"][1]["local_path"]
    path.write_bytes(path.read_bytes()[:-1] + b"\0")
    with pytest.raises(it.SourceError, match="does not match"):
        it.inspect_manifest(manifest, tmp_path)


def test_manifest_not_updated_after_schema_failure() -> None:
    with pytest.raises(it.SchemaError):
        it.manifest_with_inspection(good_manifest(), {"blocking_schema_failures": [{"split": "x"}]})


# --- tracked manifest ---------------------------------------------------------------------


def test_tracked_manifest_is_valid_and_has_no_local_paths() -> None:
    path = ROOT / "data" / "manifests" / "triviaqa_unfiltered_nocontext.json"
    manifest = it.load_manifest(path)
    text = path.read_text(encoding="utf-8")
    assert not it.find_local_path_leaks(manifest)
    assert "/resolve/main/" not in text
    assert all(s["row_count"] is not None and s["schema"] for s in manifest["splits"])
    assert text == it.dumps_deterministic(manifest)


# --- isolation ----------------------------------------------------------------------------


def test_import_runs_nothing_and_loads_no_models() -> None:
    code = (
        "import sys; sys.path[:0] = ['src', 'experiments'];"
        "import inspect_triviaqa;"
        "heavy = {'torch', 'transformers', 'duckdb', 'tokenizers', 'huggingface_hub'};"
        "loaded = sorted(heavy & set(sys.modules));"
        "assert not loaded, loaded"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_help_works_offline() -> None:
    # Any accidental network use would go to a dead local proxy and fail.
    dead = "http://127.0.0.1:9"
    env = {**os.environ, "HTTPS_PROXY": dead, "HTTP_PROXY": dead, "NO_PROXY": ""}
    done = subprocess.run(
        [sys.executable, "experiments/inspect_triviaqa.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    for command in ("pin", "download", "inspect"):
        assert command in done.stdout


def test_subcommand_is_required() -> None:
    with pytest.raises(SystemExit) as raised:
        it.main([])
    assert raised.value.code == 2
