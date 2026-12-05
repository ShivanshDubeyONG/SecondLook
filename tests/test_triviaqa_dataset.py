"""Tests for secondlook.datasets.triviaqa on synthetic fixtures (no real dataset, no network)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import triviaqa_fixtures as fx
from secondlook.datasets import triviaqa as tq
from secondlook.matching import normalize_answer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tq.PilotSelectionConfig(requested_count=20)


def load(root: Path, split: str = "train") -> tq.TriviaQASplit:
    return tq.load_triviaqa_split(root / str(tq.DEFAULT_SOURCE_MANIFEST), root, split)


def manifest_path(root: Path) -> Path:
    return root / str(tq.DEFAULT_SOURCE_MANIFEST)


def all_strings(value: Any) -> list[str]:
    return list(tq._string_values(value))


# --- source validation --------------------------------------------------------------------


def test_tracked_source_manifest_parses() -> None:
    sources = tq.load_source_manifest(ROOT / str(tq.DEFAULT_SOURCE_MANIFEST))
    assert list(sources) == ["train", "validation", "test"]
    train = sources["train"]
    assert train.revision == "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
    assert train.configuration == "unfiltered.nocontext"
    assert train.relative_path.startswith("data/raw/triviaqa/")
    assert train.size_bytes == 33210864


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda m: m.update(source_revision="main"), "revision"),
        (lambda m: m["splits"][0].update(url=fx.url("train").replace(fx.REV, "main")), "pinned"),
        (lambda m: m.update(configuration="rc.nocontext"), "unsupported configuration"),
        (lambda m: m["splits"][0].update(local_path="C:/data/raw/x.parquet"), "relative"),
        (lambda m: m["splits"][0].update(local_path="/data/raw/x.parquet"), "relative"),
        (lambda m: m["splits"][0].update(local_path="data/raw/../../x.parquet"), "relative"),
        (lambda m: m["splits"][0].update(local_path="data\\raw\\x.parquet"), "relative"),
        (lambda m: m["splits"][0].update(local_path="elsewhere/x.parquet"), "relative"),
        (lambda m: m["splits"][0].update(sha256="A" * 64), "sha256"),
        (lambda m: m["splits"][0].update(size_bytes=0), "size_bytes"),
        (lambda m: m["splits"].pop(), "exactly the splits"),
        (lambda m: m.update(manifest_schema_version="v0"), "schema version"),
        (lambda m: m.update(dataset_name="Other"), "unsupported dataset"),
    ],
)
def test_source_manifest_rejections(tmp_path: Path, mutate: Any, message: str) -> None:
    path = fx.make_project(tmp_path, fx.numbered_rows(3))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutate(manifest)
    fx.write_manifest(tmp_path, manifest)
    with pytest.raises(tq.TriviaQAError, match=message):
        tq.load_source_manifest(path)


def test_missing_and_modified_source_files_are_rejected(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(3))
    train = tmp_path / fx.local_path("train")
    data = train.read_bytes()
    train.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(tq.TriviaQAError, match="wrong SHA-256"):
        load(tmp_path)
    train.write_bytes(data + b"\0")
    with pytest.raises(tq.TriviaQAError, match="wrong size"):
        load(tmp_path)
    train.unlink()
    with pytest.raises(tq.TriviaQAError, match="missing"):
        load(tmp_path)


def test_wrong_schema_is_rejected(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(3))
    columns = fx.COLUMNS_SQL.replace("question_source VARCHAR", "question_source INTEGER")
    fx.write_parquet(
        tmp_path / fx.local_path("train"),
        [("Q?", "q1", 1, fx.EMPTY_PAGES, fx.EMPTY_RESULTS, None)],
        columns,
    )
    fx.write_manifest(tmp_path, fx.source_manifest(tmp_path))
    with pytest.raises(tq.TriviaQAError, match="pinned TriviaQA schema"):
        load(tmp_path)
    with pytest.raises(tq.TriviaQAError, match="pinned TriviaQA schema"):
        tq.validate_source(manifest_path(tmp_path), tmp_path, "train")


def test_unsupported_and_excluded_splits(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(3))
    with pytest.raises(tq.TriviaQAError, match="test split is excluded"):
        load(tmp_path, "test")
    with pytest.raises(tq.TriviaQAError, match="unsupported split"):
        load(tmp_path, "dev")
    assert tq.validate_source(manifest_path(tmp_path), tmp_path, "test").split == "test"
    assert tq.label_audit(manifest_path(tmp_path), tmp_path, "test") == {
        "source_row_count": 1,
        "rows_with_any_alias": 0,
    }


@pytest.mark.parametrize(
    "rows",
    [
        [fx.row("dup", "One?", ["A"]), fx.row("dup", "Two?", ["B"])],
        [fx.row(None, "One?", ["A"])],
        [fx.row("  ", "One?", ["A"])],
    ],
)
def test_bad_question_ids_fail_closed(tmp_path: Path, rows: list[fx.Row]) -> None:
    fx.make_project(tmp_path, rows)
    with pytest.raises(tq.TriviaQAError, match="question_id"):
        load(tmp_path)


def test_context_fields_are_never_used(tmp_path: Path) -> None:
    pages = {"doc_source": ["X"], "filename": ["f"], "title": ["T"], "wiki_context": ["WIKI-CTX"]}
    results = {
        "description": ["DESC-CTX"],
        "filename": ["g"],
        "rank": [1],
        "title": ["T2"],
        "url": ["u"],
        "search_context": ["SEARCH-CTX"],
    }
    fx.make_project(tmp_path, [fx.row("q1", "Who?", ["Ann"], pages=pages, results=results)])
    example = load(tmp_path).examples[0]
    assert example.question == "Who?"
    text = json.dumps(example.to_dict())
    for marker in ("WIKI-CTX", "DESC-CTX", "SEARCH-CTX"):
        assert marker not in text


def test_question_is_preserved_exactly(tmp_path: Path) -> None:
    question = "  The Who's  'A' side?  "
    fx.make_project(tmp_path, [fx.row("q1", question, ["The Who"])])
    example = load(tmp_path).examples[0]
    assert example.question == question
    assert normalize_answer(question).normalized_text != example.question


# --- alias sanitation ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "reason"),
    [
        ("Paris", None),
        ("", tq.DropReason.BLANK_ALIAS),
        ("  ", tq.DropReason.BLANK_ALIAS),
        ("@", tq.DropReason.NORMALIZES_TO_EMPTY),
        ("The", tq.DropReason.NORMALIZES_TO_EMPTY),
        ("\ud800", tq.DropReason.INVALID_UNICODE),
        (None, tq.DropReason.INVALID_ALIAS_TYPE),
    ],
)
def test_alias_reasons_are_stable(alias: object, reason: str | None) -> None:
    assert tq.classify_alias(alias) == reason


def test_unexpected_alias_type_fails_closed() -> None:
    with pytest.raises(tq.TriviaQAError, match="unexpected type"):
        tq.classify_alias(3)


def test_sanitize_keeps_order_and_duplicates() -> None:
    originals, usable, dropped = tq.sanitize_aliases(["B", "@", "C", "B", "", "c", None])
    assert usable == ("B", "C", "B", "c")
    assert [(d.alias_index, d.original_alias, d.reason) for d in dropped] == [
        (1, "@", "normalizes_to_empty"),
        (4, "", "blank_alias"),
        (6, None, "invalid_alias_type"),
    ]
    assert originals == ("B", "@", "C", "B", "", "c", None)


def test_invalid_unicode_alias_is_stored_escaped() -> None:
    originals, usable, dropped = tq.sanitize_aliases(["ok", "x\ud800"])
    assert usable == ("ok",)
    assert dropped[0].original_alias == "x\\ud800"
    assert originals[1] == "x\\ud800"
    tq.canonical_json([d.to_dict() for d in dropped])


def test_records_with_some_bad_aliases_are_kept_and_all_bad_rejected(tmp_path: Path) -> None:
    rows = [
        fx.row("keep", "Which symbol?", ["@", "At sign", "@", "at sign"]),
        fx.row("allbad", "Bad?", ["@", "...", "the"]),
        fx.row("empty", "Empty?", []),
        fx.row("nullans", "Null?", None, null_answer=True),
        fx.row("blankq", "   ", ["X"]),
        fx.row("fine", "Fine?", ["Fine"]),
    ]
    fx.make_project(tmp_path, rows)
    loaded = load(tmp_path)
    assert [e.question_id for e in loaded.examples] == ["keep", "fine"]
    keep = loaded.examples[0]
    assert keep.usable_aliases == ("At sign", "at sign")
    assert [d.alias_index for d in keep.dropped_aliases] == [0, 2]
    report = loaded.report.to_dict()
    assert report["source_row_count"] == 6
    assert report["usable_record_count"] == 2
    assert report["rejected_record_count"] == 4
    assert report["rejected_records_by_reason"] == {
        "blank_question": 1,
        "missing_aliases": 2,
        "no_usable_alias": 1,
    }
    assert report["valid_alias_count"] == 3
    assert report["dropped_alias_count"] == 2
    assert report["dropped_aliases_by_reason"] == {
        "blank_alias": 0,
        "invalid_alias_type": 0,
        "invalid_unicode": 0,
        "normalizes_to_empty": 2,
    }
    assert report["records_with_dropped_aliases"] == 1
    assert report["usable_question_ids_sha256"] == tq.question_ids_sha256(["keep", "fine"])
    strings = all_strings(report)
    for text in ("Which symbol?", "At sign", "keep", "Fine"):
        assert text not in strings


def test_provided_normalized_aliases_are_never_used(tmp_path: Path) -> None:
    fx.make_project(tmp_path, [fx.row("q1", "Q?", ["Real"], provided=["PROVIDED-ONLY"])])
    example = load(tmp_path).examples[0]
    assert example.usable_aliases == ("Real",)
    assert "PROVIDED-ONLY" not in json.dumps(example.to_dict())


def test_example_invariants() -> None:
    originals, usable, dropped = tq.sanitize_aliases(["@", "C"])
    good = tq.TriviaQAExample(
        dataset="TriviaQA",
        dataset_revision=fx.REV,
        configuration="unfiltered.nocontext",
        source_split="train",
        question_id="q",
        question="Q?",
        question_source=None,
        original_aliases=originals,
        usable_aliases=usable,
        dropped_aliases=dropped,
        answer_type=None,
        answer_value=None,
        matched_wiki_entity_name=None,
    )
    tq.canonical_json(good.to_dict())
    change_sets: list[dict[str, Any]] = [
        {"usable_aliases": ("C", "C")},
        {"usable_aliases": ()},
        {"dropped_aliases": ()},
        {"source_split": "test"},
        {"question": "  "},
        {"dataset_revision": "main"},
    ]
    for changes in change_sets:
        with pytest.raises(tq.TriviaQAError):
            replace(good, **changes)


# --- selection ----------------------------------------------------------------------------


def test_selects_exact_count_stably(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(60))
    first = tq.select_pilot(load(tmp_path), CONFIG)
    second = tq.select_pilot(load(tmp_path), CONFIG)
    assert first.selection.selected_count == 20 == len(first.examples)
    assert first.selection.selected_question_ids == second.selection.selected_question_ids
    assert all(e.source_split == "train" for e in first.examples)


def test_selection_ignores_row_order_question_text_and_aliases(tmp_path: Path) -> None:
    rows = fx.numbered_rows(60)
    fx.make_project(tmp_path / "a", rows)
    fx.make_project(tmp_path / "b", list(reversed(rows)))
    other = [fx.row(f"syn_{i}", f"Different text {i}!", [f"Other {i}", "x"]) for i in range(60)]
    fx.make_project(tmp_path / "c", other)
    picks = [tq.select_pilot(load(tmp_path / name), CONFIG).selection for name in ("a", "b", "c")]
    assert len({p.selected_question_ids for p in picks}) == 1
    assert len({p.ordered_question_ids_sha256 for p in picks}) == 1
    a_report, b_report = picks[0].source_load_report, picks[1].source_load_report
    assert a_report.usable_question_ids_sha256 != b_report.usable_question_ids_sha256


def _top(ids: list[str], **overrides: Any) -> set[str]:
    kwargs: dict[str, Any] = {
        "config": tq.PilotSelectionConfig(),
        "dataset_revision": fx.REV,
        "configuration": "unfiltered.nocontext",
        "source_split": "train",
    } | overrides
    return {qid for _, qid in tq.rank_question_ids(ids, **kwargs)[:20]}


def test_every_ranking_field_changes_membership() -> None:
    ids = [f"id_{i}" for i in range(400)]
    base = _top(ids)
    assert _top(ids, config=tq.PilotSelectionConfig(seed="another-seed")) != base
    assert _top(ids, dataset_revision="f" * 40) != base
    assert _top(ids, configuration="rc.nocontext") != base
    assert _top(ids, source_split="validation") != base
    assert _top(list(reversed(ids))) == base


def test_ranking_digest_is_canonical_json_of_fields() -> None:
    fields = {
        "algorithm_version": "sha256_ranked_triviaqa_pilot_v1",
        "seed": "secondlook-triviaqa-pilot-v1",
        "dataset_revision": fx.REV,
        "configuration": "unfiltered.nocontext",
        "source_split": "train",
        "question_id": "tc_1",
    }
    import hashlib

    expected = hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    assert tq.ranking_digest(**fields) == expected
    # Unambiguous: moving characters between fields changes the digest.
    shifted = fields | {"seed": fields["seed"] + "t", "source_split": "rain"}
    assert tq.ranking_digest(**shifted) != expected


def test_tie_break_is_question_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tq, "ranking_digest", lambda **_: "0" * 64)
    ranked = tq.rank_question_ids(
        ["c", "a", "b"],
        config=tq.PilotSelectionConfig(),
        dataset_revision=fx.REV,
        configuration="unfiltered.nocontext",
        source_split="train",
    )
    assert [qid for _, qid in ranked] == ["a", "b", "c"]


def test_ordered_and_membership_digests() -> None:
    ids = ["b", "a", "c"]
    assert tq.question_ids_sha256(ids) != tq.question_ids_sha256(sorted(ids))
    assert tq.question_ids_sha256(sorted(ids)) == tq.question_ids_sha256(sorted(reversed(ids)))


def test_only_train_can_enter_the_pilot(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(30), validation=fx.numbered_rows(30, "val"))
    with pytest.raises(tq.TriviaQAError, match="source-train"):
        tq.select_pilot(load(tmp_path, "validation"), CONFIG)
    with pytest.raises(tq.TriviaQAError, match="train split"):
        tq.PilotSelectionConfig(source_split="validation")
    with pytest.raises(tq.TriviaQAError, match="requested"):
        tq.select_pilot(load(tmp_path), tq.PilotSelectionConfig(requested_count=31))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"algorithm_version": "v2"},
        {"seed": ""},
        {"seed": " padded "},
        {"requested_count": 0},
        {"requested_count": True},
    ],
)
def test_selection_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(tq.TriviaQAError):
        tq.PilotSelectionConfig(**kwargs)


def test_selection_record_rejects_tampering(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(30))
    selection = tq.select_pilot(load(tmp_path), CONFIG).selection
    ids = selection.selected_question_ids
    change_sets: list[dict[str, Any]] = [
        {"selected_question_ids": (ids[1], ids[0], *ids[2:])},
        {"membership_sha256": "0" * 64},
        {"ordered_question_ids_sha256": "0" * 64},
        {"selected_question_ids": ids[:-1]},
    ]
    for changes in change_sets:
        with pytest.raises(tq.TriviaQAError):
            replace(selection, **changes)


# --- outputs ------------------------------------------------------------------------------


def build(root: Path) -> tq.PilotOutputs:
    return tq.build_pilot(manifest_path(root), root, CONFIG)


def test_outputs_are_canonical_and_byte_identical(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(40))
    first, second = build(tmp_path), build(tmp_path)
    assert first.jsonl == second.jsonl and first.manifest_bytes == second.manifest_bytes
    lines = first.jsonl.decode("utf-8").split("\n")
    assert lines[-1] == "" and len(lines) == 21
    for rank, line in enumerate(lines[:-1]):
        record = json.loads(line)
        assert tq.canonical_json(record) == line
        assert record["pilot_rank"] == rank
        assert record["example"]["source_split"] == "train"
    assert first.paths.jsonl_relative == f"data/processed/triviaqa/{fx.REV}/pilot_v1.jsonl"


def test_tracked_manifest_has_no_protected_content(tmp_path: Path) -> None:
    rows = [fx.row(f"qid_{i}", f"Question text {i}?", [f"Alias {i}", "@"]) for i in range(40)]
    fx.make_project(tmp_path, rows)
    outputs = build(tmp_path)
    text = outputs.manifest_bytes.decode("utf-8")
    for i in range(40):
        assert f"qid_{i}" not in text and f"Question text {i}?" not in text
        assert f'"Alias {i}"' not in text
    assert "Synthetic Value" not in text and "Synthetic Entity" not in text
    assert str(tmp_path) not in text and str(tmp_path.as_posix()) not in text
    manifest = outputs.manifest
    assert manifest["protected_content_tracked"] is False
    assert manifest["selected_count"] == 20
    assert manifest["pilot_alias_sanitation"]["dropped_alias_count"] == 20
    chosen = outputs.build.examples[0]
    for bad in (
        {"leak": f"id {chosen.question_id} here"},
        {"leak": chosen.question},
        {"leak": chosen.usable_aliases[0]},
        {"path": "C:\\Users\\x"},
    ):
        with pytest.raises(tq.TriviaQAError):
            tq.assert_no_protected_content(manifest | bad, outputs.build.examples)


def test_writing_is_atomic_and_refuses_different_outputs(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(40))
    outputs = build(tmp_path)
    assert tq.write_pilot_outputs(outputs) == {"jsonl": "written", "manifest": "written"}
    assert tq.write_pilot_outputs(outputs) == {"jsonl": "unchanged", "manifest": "unchanged"}
    outputs.paths.jsonl.write_bytes(outputs.jsonl + b"x")
    with pytest.raises(tq.TriviaQAError, match="differs"):
        tq.write_pilot_outputs(outputs)
    assert outputs.paths.jsonl.read_bytes().endswith(b"x")
    assert tq.write_pilot_outputs(outputs, rebuild=True)["jsonl"] == "rebuilt"
    assert outputs.paths.jsonl.read_bytes() == outputs.jsonl
    raw = tmp_path / fx.local_path("train")
    assert raw.is_file()
    leftovers = [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]
    assert not leftovers


def test_failed_write_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(40))
    outputs = build(tmp_path)

    def broken_replace(src: Any, dst: Any) -> None:
        raise OSError("synthetic failure")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError, match="synthetic"):
        tq.write_pilot_outputs(outputs)
    assert not outputs.paths.jsonl.exists()
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]


def test_verify_accepts_crlf_manifest_and_detects_alteration(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(40))
    outputs = build(tmp_path)
    tq.write_pilot_outputs(outputs)
    result = tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)
    assert result["verified"] is True and result["selected_count"] == 20
    manifest = outputs.paths.manifest
    manifest.write_bytes(outputs.manifest_bytes.replace(b"\n", b"\r\n"))
    tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)
    manifest.write_bytes(
        outputs.manifest_bytes.replace(b'"selected_count": 20', b'"selected_count": 21')
    )
    with pytest.raises(tq.TriviaQAError, match="pilot manifest differs"):
        tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)
    manifest.write_bytes(outputs.manifest_bytes)
    jsonl = outputs.paths.jsonl
    jsonl.write_bytes(outputs.jsonl.replace(b"Synthetic question", b"Synthetic Question", 1))
    with pytest.raises(tq.TriviaQAError, match="pilot JSONL differs"):
        tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)
    jsonl.unlink()
    with pytest.raises(tq.TriviaQAError, match="missing"):
        tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)


def test_changed_source_breaks_verification(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(40))
    tq.write_pilot_outputs(build(tmp_path))
    fx.make_project(tmp_path, fx.numbered_rows(41))
    with pytest.raises(tq.TriviaQAError, match="differs"):
        tq.verify_pilot(manifest_path(tmp_path), tmp_path, CONFIG)
