"""Tests for experiments/run_triviaqa_calibration.py that load no model.

All content is SYNTHETIC: the partitions come from the synthetic Parquet fixtures, the
analyses from the fake analyzer, and every store lives in a temporary project root. The
``run`` command needs the real models; it is not exercised here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import run_triviaqa_calibration as cli
from run_triviaqa_training import cache_digest
from secondlook import partition_evaluation as pe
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


def completed_root(tmp_path: Path) -> Path:
    """A synthetic project with a finished calibration run in the default store paths."""
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    (root / cli.CACHE_DIR).mkdir()
    (root / cli.OUTPUT_DIR).mkdir(parents=True)
    loaded = cli.load_calibration(root, None, [])
    configuration = pe.run_config(
        partition_identity=loaded.identity,
        analysis_config=CONFIG.to_dict(),
        execution_fingerprint=FINGERPRINT.to_dict(),
        experiment_config=pt.frozen_experiment_config(),
        record_limit=None,
    )
    run_id = pe.run_id_for(configuration)
    digest = cache_digest(root / cli.CACHE_DIR)["sha256"]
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
            "pilot_prefix_status": "not_applicable",
        }
        ledger.end_session(run_id, session, values)
    return root


def cli_main(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def access_log(root: Path) -> list[dict[str, Any]]:
    lines = (root / cli.ACCESS_LOG).read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_runner_names_only_the_calibration_partition() -> None:
    assert cli.PARTITION == pt.CALIBRATION
    assert cli.RUNNER == pe.CALIBRATION_RUNNER == "run_triviaqa_calibration"
    assert "triviaqa_calibration_v1" in str(cli.EVALUATION_DB)
    assert "training" not in str(cli.EVALUATION_DB)


def test_report_and_fresh_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = completed_root(tmp_path)
    assert cli_main(root, "report") == 0
    summary_path = root / cli.OUTPUT_DIR / "triviaqa_calibration_v1_summary.json"
    queue_path = root / cli.OUTPUT_DIR / "triviaqa_calibration_v1_audit_queue.jsonl"
    first = (summary_path.read_bytes(), queue_path.read_bytes())
    assert cli_main(root, "report") == 0
    assert first == (summary_path.read_bytes(), queue_path.read_bytes())
    summary = json.loads(first[0])
    assert summary["run_config"]["partition"]["partition"] == pt.CALIBRATION
    assert not any(k.startswith("pilot") for k in summary["run_config"]["partition"])
    capsys.readouterr()
    assert cli_main(root, "verify") == 0, capsys.readouterr()
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert all(checks.values())
    assert checks["run_is_calibration_without_pilot_prefix"]
    assert checks["only_calibration_files_opened"]


def test_every_command_logs_only_calibration_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = completed_root(tmp_path)
    assert cli_main(root, "report") == 0
    assert cli_main(root, "verify") == 0
    capsys.readouterr()
    entries = access_log(root)
    assert [e["command"] for e in entries] == ["report", "verify"]
    for entry in entries:
        assert entry["partition"] == pt.CALIBRATION
        for name in entry["files_opened"]:
            assert name.endswith(("calibration.jsonl", "triviaqa_partitions_v1.json")), name
            for other in ("training", "final_test", "reserve"):
                assert other not in name


def test_verify_detects_summary_change(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = completed_root(tmp_path)
    assert cli_main(root, "report") == 0
    summary_path = root / cli.OUTPUT_DIR / "triviaqa_calibration_v1_summary.json"
    summary_path.write_bytes(summary_path.read_bytes().replace(b'"metrics"', b'"metricz"', 1))
    capsys.readouterr()
    assert cli_main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["summary_regenerates_identically"] is False


def test_report_refuses_an_incomplete_run(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    loaded = cli.load_calibration(root, None, [])
    (root / cli.EVALUATION_DB).parent.mkdir(parents=True, exist_ok=True)
    with PartitionEvaluationStore.open(root / cli.EVALUATION_DB) as ledger:
        ledger.ensure_run("r", {"record_limit": None}, len(loaded.records))
    assert cli_main(root, "report") == 1


def test_final_test_metadata_never_reads_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = project(tmp_path / "root")
    pt.write_partition_outputs(pt.build_partitions(root, partition_config()))
    manifest_text = (root / pt.DEFAULT_PARTITION_MANIFEST).read_text("utf-8")
    final_name = json.loads(manifest_text)["partitions"][pt.FINAL_TEST]["local_output"][
        "relative_path"
    ]

    original_open = Path.open

    def refuse(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == Path(final_name).name:
            raise AssertionError("the final-test file was opened")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse)  # read_text and read_bytes go through open
    metadata = cli.final_test_metadata(root)
    assert metadata["partition"] == pt.FINAL_TEST
    assert metadata["present"] is True and metadata["size_matches_manifest"] is True
    assert set(metadata) == {
        "partition",
        "present",
        "size_bytes",
        "size_matches_manifest",
        "mtime_ns",
    }


def test_no_command_line_option_selects_another_partition() -> None:
    parser = cli._parser()
    options = {o for action in parser._actions for o in action.option_strings}
    assert not any("partition" in o for o in options)
    for argv in (["--partition", "final_test", "report"], ["report", "--partition", "training"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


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
        "import run_triviaqa_calibration as m\n"
        "for argv in (['--help'], ['run', '--help'], ['report', '--help'], ['verify', '--help'],"
        " ['preflight', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket', 'psutil', 'sklearn',"
        " 'secondlook.analysis', 'secondlook.generation', 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "--clear-stale-lock" in text and "Fits nothing" in text
    assert "--temperature" not in text and "--seed" not in text
