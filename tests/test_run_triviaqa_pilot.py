"""Tests for experiments/run_triviaqa_pilot.py that load no model.

All pilot content is SYNTHETIC; manifests and stores live in temporary directories.
The ``run`` command itself needs the real models and is exercised only by the
approved smoke and pilot runs, not here.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import run_triviaqa_pilot as cli
from secondlook.datasets import triviaqa as tq
from secondlook.evaluation import PilotRecord, summarize
from test_analysis import CONFIG, FINGERPRINT
from test_evaluation import RUN_ID, pilot, run_all, stores  # noqa: F401

REPOSITORY = Path(__file__).resolve().parents[1]


def make_root(tmp_path: Path, count: int = 3) -> tuple[Path, list[str]]:
    ids = [f"synthetic-qid-{i}" for i in range(count)]
    lines = [
        json.dumps(
            {
                "pilot_rank": i,
                "example": {
                    "question_id": qid,
                    "question": f"Synthetic question {i}?",
                    "usable_aliases": [f"Synthetic alias {i}"],
                    "source_split": "train",
                },
            }
        )
        + "\n"
        for i, qid in enumerate(ids)
    ]
    data = "".join(lines).encode("utf-8")
    jsonl = tmp_path / "data" / "processed" / "pilot.jsonl"
    jsonl.parent.mkdir(parents=True)
    jsonl.write_bytes(data)
    manifest = {
        "dataset_name": "synthetic",
        "source_revision": "r",
        "configuration": "c",
        "source_split": "train",
        "selection_algorithm_version": "v",
        "selection_seed": "s",
        "selected_count": count,
        "ordered_question_ids_sha256": tq.question_ids_sha256(ids),
        "membership_sha256": tq.question_ids_sha256(sorted(ids)),
        "adapter_version": "a",
        "protected_content_tracked": False,
        "local_output": {
            "relative_path": "data/processed/pilot.jsonl",
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }
    path = tmp_path / tq.DEFAULT_PILOT_MANIFEST
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, ids


def test_load_verified_pilot_and_limit(tmp_path: Path) -> None:
    root, ids = make_root(tmp_path)
    manifest, records = cli.load_verified_pilot(root, None)
    assert [r.question_id for r in records] == ids
    assert cli.pilot_identity(manifest)["pilot_jsonl_sha256"] == manifest["local_output"]["sha256"]
    assert len(cli.load_verified_pilot(root, 2)[1]) == 2
    with pytest.raises(cli.PilotRunError, match="limit"):
        cli.load_verified_pilot(root, 4)


def test_tampered_pilot_is_rejected(tmp_path: Path) -> None:
    root, _ = make_root(tmp_path)
    jsonl = root / "data" / "processed" / "pilot.jsonl"
    jsonl.write_bytes(jsonl.read_bytes().replace(b"question 1", b"question X"))
    with pytest.raises(cli.PilotRunError, match="does not match"):
        cli.load_verified_pilot(root, None)


def test_cache_digest_changes_when_a_file_appears(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"x")
    before = cli.cache_digest(tmp_path)
    assert before == cli.cache_digest(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"yy")
    after = cli.cache_digest(tmp_path)
    assert after["sha256"] != before["sha256"]
    assert (after["files"], after["bytes"]) == (2, 3)


def synthetic_summary(stores: Any) -> dict[str, Any]:  # noqa: F811
    run_all(stores)
    records = stores[1].records(RUN_ID)
    session = {
        "session_index": 0,
        "exit_status": "completed",
        "records_evaluated": 5,
        "analyses_run": 5,
        "analyses_reused": 0,
        "wall_seconds": 1.0,
        "model_load_seconds": 1.0,
        "peak_rss_bytes": 2**30,
        "peak_vram_allocated_bytes": 2**30,
        "peak_vram_reserved_bytes": 2**30,
        "min_available_ram_bytes": 2**30,
        "hf_cache_digest_before": "d",
        "hf_cache_digest_after": "d",
    }
    return {
        "evaluation_run_id": RUN_ID,
        "run_config": {
            "pilot": {
                "selection_algorithm_version": "v",
                "selection_seed": "s",
                "selected_count": 5,
                "source_split": "train",
                "source_revision": "r",
                "ordered_question_ids_sha256": "o",
                "membership_sha256": "m",
            },
            "analysis_config": CONFIG.to_dict(),
            "execution_fingerprint": FINGERPRINT.to_dict(),
        },
        "metrics": summarize(records),
        "sessions": [session],
        "audit_queue": {"entries": 1, "by_stratum": {"cant_tell": 1}},
        "storage": {"analysis_db_bytes": 1, "evaluation_db_bytes": 1, "audit_queue_bytes": 1},
    }


def test_markdown_is_aggregate_only(stores: Any) -> None:  # noqa: F811
    summary = synthetic_summary(stores)
    document = cli.render_markdown(summary, 10)
    records = stores[1].records(RUN_ID)
    cli.check_no_protected_text(document, pilot(), records)
    assert "| 5 | 4 | 1 | 2 | 2 |" in document
    assert "not truth" in document and "hallucinat" not in document.lower()


@pytest.mark.parametrize(
    "leak",
    ["synthetic-qid-3", "Synthetic question zero?", "Alpha Answer", "Charlie", "C:\\Users\\x"],
)
def test_protected_text_is_detected(stores: Any, leak: str) -> None:  # noqa: F811
    run_all(stores)
    records = stores[1].records(RUN_ID)
    with pytest.raises(cli.PilotRunError):
        cli.check_no_protected_text(f"report {leak} end", pilot(), records)


def test_short_aliases_do_not_trigger_false_positives() -> None:
    record = (PilotRecord(0, "qid-long-1", "Question?", ("Echo", "Paris France"), "train"),)
    cli.check_no_protected_text("Echo of a mean value", record, [])


def test_help_does_not_import_torch() -> None:
    code = (
        "import sys\n"
        "import run_triviaqa_pilot as m\n"
        "for argv in (['--help'], ['run', '--help'], ['report', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
        "assert 'transformers' not in sys.modules, 'transformers imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "preflight" in result.stdout


def test_report_refuses_incomplete_run(tmp_path: Path, stores: Any) -> None:  # noqa: F811
    root, _ = make_root(tmp_path / "root")
    analysis_db = tmp_path / "analyses.duckdb"
    evaluation_db = tmp_path / "evaluations.duckdb"
    from secondlook.evaluation_storage import EvaluationStore

    with EvaluationStore.open(evaluation_db) as ledger:
        ledger.ensure_run("r", {"record_limit": None}, 3)
    code = cli.main(
        [
            "--root",
            str(root),
            "--analysis-db",
            str(analysis_db),
            "--evaluation-db",
            str(evaluation_db),
            "--output-dir",
            str(tmp_path / "out"),
            "report",
        ]
    )
    assert code == 1
    assert not (tmp_path / "out").exists()
