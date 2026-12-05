"""Synthetic TriviaQA-shaped fixtures for tests.

Every row here is invented. Nothing comes from the real dataset, and no fixture
feeds any reported result.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from secondlook.datasets import triviaqa as tq

REV = "0123456789abcdef0123456789abcdef01234567"
COLUMNS_SQL = ", ".join(f"{name} {kind}" for name, kind in tq.EXPECTED_COLUMNS)
EMPTY_PAGES: dict[str, list[str]] = {
    "doc_source": [],
    "filename": [],
    "title": [],
    "wiki_context": [],
}
EMPTY_RESULTS: dict[str, list[Any]] = {
    "description": [],
    "filename": [],
    "rank": [],
    "title": [],
    "url": [],
    "search_context": [],
}

Row = tuple[Any, ...]


def row(
    qid: Any,
    question: Any,
    aliases: list[Any] | None,
    *,
    provided: list[str] | None = None,
    pages: Mapping[str, Any] = EMPTY_PAGES,
    results: Mapping[str, Any] = EMPTY_RESULTS,
    source: str | None = "synthetic-source",
    null_answer: bool = False,
) -> Row:
    answer = None
    if not null_answer:
        answer = {
            "aliases": aliases,
            "normalized_aliases": provided if provided is not None else [],
            "matched_wiki_entity_name": "Synthetic Entity",
            "normalized_matched_wiki_entity_name": "synthetic entity",
            "normalized_value": "synthetic value",
            "type": "WikipediaEntity",
            "value": "Synthetic Value",
        }
    return (question, qid, source, dict(pages), dict(results), answer)


def numbered_rows(count: int, prefix: str = "syn") -> list[Row]:
    return [row(f"{prefix}_{i}", f"Synthetic question {i}?", [f"Answer {i}"]) for i in range(count)]


def write_parquet(path: Path, rows: Sequence[Row], columns_sql: str = COLUMNS_SQL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"CREATE TABLE t ({columns_sql})")
        if rows:
            marks = ", ".join("?" for _ in rows[0])
            con.executemany(f"INSERT INTO t VALUES ({marks})", [list(r) for r in rows])
        con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT parquet)")
    finally:
        con.close()


def local_path(split: str, revision: str = REV) -> str:
    return f"data/raw/triviaqa/{revision}/unfiltered.nocontext/{split}-00000-of-00001.parquet"


def url(split: str, revision: str = REV) -> str:
    return (
        f"https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/{revision}/"
        f"unfiltered.nocontext/{split}-00000-of-00001.parquet"
    )


def source_manifest(root: Path, revision: str = REV) -> dict[str, Any]:
    splits = []
    for split in tq.SOURCE_SPLITS:
        data = (root / local_path(split, revision)).read_bytes()
        splits.append(
            {
                "split": split,
                "url": url(split, revision),
                "local_path": local_path(split, revision),
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "row_count": None,
                "schema": None,
            }
        )
    return {
        "manifest_schema_version": "secondlook.dataset_manifest.v1",
        "dataset_name": "TriviaQA",
        "source_repository": "mandarjoshi/trivia_qa",
        "configuration": "unfiltered.nocontext",
        "source_revision": revision,
        "splits": splits,
    }


def write_manifest(root: Path, manifest: Mapping[str, Any]) -> Path:
    path = root / str(tq.DEFAULT_SOURCE_MANIFEST)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def make_project(
    root: Path,
    train: Sequence[Row],
    validation: Sequence[Row] | None = None,
    test: Sequence[Row] | None = None,
    revision: str = REV,
) -> Path:
    """Write the three synthetic splits and a matching source manifest; return its path."""
    rows = {
        "train": train,
        "validation": validation if validation is not None else numbered_rows(3, "val"),
        "test": test if test is not None else [row("tst_0", "Hidden?", [])],
    }
    for split, split_rows in rows.items():
        write_parquet(root / local_path(split, revision), split_rows)
    return write_manifest(root, source_manifest(root, revision))
