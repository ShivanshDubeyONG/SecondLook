"""Tests for experiments/run_triviaqa_training.py that load no model.

All content is SYNTHETIC: the partition comes from the synthetic Parquet fixtures, the
analyses from the fake analyzer, and every store lives in a temporary project root. The
``run`` command needs the real models and is exercised only by the approved smoke and
full runs, not here.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import run_triviaqa_training as cli
from secondlook import partition_evaluation as pe
from secondlook.correctness import assess_answer_correctness
from secondlook.datasets import partitions as pt
from secondlook.partition_evaluation_storage import (
    SESSION_VALUE_FIELDS,
    PartitionEvaluationStore,
)
from secondlook.storage import AnalysisStore, StorageConfig
from test_analysis import CONFIG, FINGERPRINT
from test_partition_evaluation import fake_analyzer
from test_partitions import config as partition_config
from test_partitions import project

REPOSITORY = Path(__file__).resolve().parents[1]


def completed_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic project with a finished training run in the default store paths."""
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    (root / cli.CACHE_DIR).mkdir()
    (root / cli.OUTPUT_DIR).mkdir(parents=True)
    loaded = pe.load_partition_input(root, pt.TRAINING)
    analyzer, _ = fake_analyzer()
    prefix = loaded.records[: loaded.pilot_prefix_count]
    with AnalysisStore.open(StorageConfig(root / cli.PILOT_ANALYSIS_DB)) as pilot:
        for record in prefix:
            pilot.save(analyzer.analyze(record.question))
    policy = []
    for record in prefix:
        result = analyzer.analyze(record.question).to_dict()
        if result["status"] == "complete":
            assessment = assess_answer_correctness(
                result["primary"]["answer_text"], list(record.usable_aliases)
            )
            policy.append(
                {
                    "ordinal": record.ordinal,
                    "question_id": record.question_id,
                    "policy_label": assessment.label,
                    "binary_target": {"correct": 0, "incorrect": 1}.get(assessment.label),
                    "assessment": assessment.to_dict(),
                }
            )
    data = json.dumps({"records": policy}).encode("utf-8")
    (root / cli.POLICY_ARTIFACT).write_bytes(data)
    monkeypatch.setattr(cli, "POLICY_ARTIFACT_SHA256", hashlib.sha256(data).hexdigest())

    configuration = pe.run_config(
        partition_identity=loaded.identity,
        analysis_config=CONFIG.to_dict(),
        execution_fingerprint=FINGERPRINT.to_dict(),
        experiment_config=pt.frozen_experiment_config(),
        record_limit=None,
    )
    run_id = pe.run_id_for(configuration)
    digest = cli.cache_digest(root / cli.CACHE_DIR)["sha256"]
    with (
        AnalysisStore.open(StorageConfig(root / cli.ANALYSIS_DB)) as store,
        PartitionEvaluationStore.open(root / cli.EVALUATION_DB) as ledger,
    ):
        ledger.ensure_run(run_id, configuration, len(loaded.records))
        session = ledger.start_session(run_id)
        stats = pe.run_partition(
            loaded.records, fake_analyzer()[0], store, ledger, run_id, progress=lambda _: None
        )
        ledger.mark_complete(run_id)
        values: dict[str, Any] = dict.fromkeys(SESSION_VALUE_FIELDS, 0)
        values |= {
            "exit_status": "completed",
            "records_evaluated": stats.evaluated,
            "wall_seconds": 1.0,
            "model_load_seconds": 1.0,
            "hf_cache_digest_before": digest,
            "hf_cache_digest_after": digest,
            "pilot_prefix_status": "passed",
        }
        ledger.end_session(run_id, session, values)
    return root


def cli_main(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def test_report_and_fresh_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = completed_root(tmp_path, monkeypatch)
    assert cli_main(root, "report", "--write-doc") == 0
    summary_path = root / cli.OUTPUT_DIR / "triviaqa_training_v1_summary.json"
    queue_path = root / cli.OUTPUT_DIR / "triviaqa_training_v1_audit_queue.jsonl"
    document = (root / cli.TRACKED_DOC).read_text("utf-8")
    first = (summary_path.read_bytes(), queue_path.read_bytes(), document)
    assert cli_main(root, "report", "--write-doc") == 0
    assert first == (summary_path.read_bytes(), queue_path.read_bytes(), document)
    capsys.readouterr()
    assert cli_main(root, "verify") == 0, capsys.readouterr()
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert all(checks.values()) and checks["pilot_prefix_reproduces"]
    for required in (
        "not** calibration",
        "No model was fitted",
        "no threshold",
        "excluded from binary metrics",
        "pretraining",
        "Agreement between samples is not",
        "calibration and final-test partitions were not touched",
    ):
        assert required in document, required
    loaded = pe.load_partition_input(root, pt.TRAINING)
    for record in loaded.records:
        assert record.question_id not in document and record.question not in document
    assert str(tmp_path) not in document


def test_verify_detects_summary_and_store_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = completed_root(tmp_path, monkeypatch)
    assert cli_main(root, "report", "--write-doc") == 0
    summary_path = root / cli.OUTPUT_DIR / "triviaqa_training_v1_summary.json"
    summary_path.write_bytes(summary_path.read_bytes().replace(b'"records"', b'"recordz"', 1))
    capsys.readouterr()
    assert cli_main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["summary_regenerates_identically"] is False


def test_verify_detects_pilot_prefix_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = completed_root(tmp_path, monkeypatch)
    assert cli_main(root, "report") == 0
    policy_path = root / cli.POLICY_ARTIFACT
    data = json.loads(policy_path.read_text("utf-8"))
    data["records"][0]["binary_target"] = 7
    changed = json.dumps(data).encode("utf-8")
    policy_path.write_bytes(changed)
    monkeypatch.setattr(cli, "POLICY_ARTIFACT_SHA256", hashlib.sha256(changed).hexdigest())
    capsys.readouterr()
    assert cli_main(root, "verify") == 1
    output = capsys.readouterr().out
    assert "policy.binary_target" in output
    assert json.loads(output[output.index("{") :])["checks"]["pilot_prefix_reproduces"] is False


def test_report_refuses_an_incomplete_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    loaded = pe.load_partition_input(root, pt.TRAINING)
    (root / cli.EVALUATION_DB).parent.mkdir(parents=True, exist_ok=True)
    with PartitionEvaluationStore.open(root / cli.EVALUATION_DB) as ledger:
        ledger.ensure_run("r", {"record_limit": None}, len(loaded.records))
    assert cli_main(root, "report") == 1


def test_policy_artifact_hash_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"records": []}), encoding="utf-8")
    with pytest.raises(cli.TrainingRunError, match="SHA-256"):
        cli.load_policy(path)


def test_protected_text_check() -> None:
    record = pe.PartitionInput(
        "training", 0, "syn-qid-7", "Synthetic question?", ("Zorblax Prime",), None, "pilot", 0
    )
    cli.check_no_protected_text("aggregate only", [record], [])
    for document in ("has syn-qid-7", "Synthetic question?", "the Zorblax Prime case", "C:\\x"):
        with pytest.raises(cli.TrainingRunError):
            cli.check_no_protected_text(document, [record], [])
    # a fixed configuration-parameter name is template text even if it is also an alias
    term = pe.PartitionInput(
        "training", 1, "syn-qid-8", "Other question?", ("temperature",), None, "ranked", None
    )
    cli.check_no_protected_text("sampling temperature 0.7", [term], [])
    other = pe.PartitionInput(
        "training", 2, "syn-qid-9", "Third question?", ("Quorvane",), None, "ranked", None
    )
    with pytest.raises(cli.TrainingRunError):
        cli.check_no_protected_text("the Quorvane value", [other], [])


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_database_or_network_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import run_triviaqa_training as m\n"
        "for argv in (['--help'], ['run', '--help'], ['report', '--help'], ['verify', '--help'],"
        " ['preflight', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket', 'psutil',"
        " 'secondlook.analysis', 'secondlook.generation', 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "--clear-stale-lock" in text and "never opened" in text
    assert "--temperature" not in text and "--seed" not in text


def test_network_guard_blocks_and_counts() -> None:
    result = _subprocess(
        "import run_triviaqa_training as m\n"
        "counter = [0]\n"
        "m.install_network_guard(counter)\n"
        "import socket\n"
        "try:\n"
        "    socket.getaddrinfo('localhost', 80)\n"
        "except RuntimeError as e:\n"
        "    assert 'network access blocked' in str(e)\n"
        "assert counter[0] == 1, counter\n"
    )
    assert result.returncode == 0, result.stderr
