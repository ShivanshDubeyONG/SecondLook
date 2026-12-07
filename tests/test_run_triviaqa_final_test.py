"""Tests for experiments/run_triviaqa_final_test.py on SYNTHETIC data only.

Invented partitions, a fake analyzer (no model), synthetic combiners, calibrators and state
policy, and every store in a temporary project root. The network guard is marked installed
without adding an audit hook to the test process. No number here is a result.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import run_triviaqa_final_test as cli
from secondlook import final_test as ft
from secondlook.datasets import partitions as pt
from secondlook.partition_evaluation_storage import PartitionEvaluationStore
from test_final_test import N, final_name, final_test_root, synthetic_analyzer

REPOSITORY = Path(__file__).resolve().parents[1]


class FakeResources:
    def sample(self) -> None:
        pass

    def line(self) -> str:
        return "synthetic"

    def peaks(self) -> dict[str, int]:
        return {
            "peak_rss_bytes": 0,
            "peak_vram_allocated_bytes": 0,
            "peak_vram_reserved_bytes": 0,
            "min_available_ram_bytes": 0,
        }


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Any]]:
    root, inputs = final_test_root(tmp_path)
    (root / cli.CACHE_DIR).mkdir()

    def guard() -> list[int]:
        ft._GUARD["installed"] = True
        return [0]

    monkeypatch.setattr(cli, "install_guard", guard)
    monkeypatch.setitem(ft._GUARD, "installed", False)
    monkeypatch.setattr(cli, "other_runner_processes", lambda: [])
    monkeypatch.setattr(cli, "load_analyzer", lambda _cache: (synthetic_analyzer(), 0.0))
    monkeypatch.setattr(cli, "Resources", FakeResources)
    monkeypatch.setattr(cli, "EXPECTED_INPUTS", inputs)
    monkeypatch.setattr(cli, "RESAMPLES", 30)
    yield root, inputs


def main(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def access_log(root: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (root / ft.ACCESS_LOG).read_text("utf-8").splitlines()]


def tracked(root: Path) -> list[Path]:
    return [root / ft.TRACKED_DOC, *(root / p for p in ft.FIGURE_FILES)]


def test_runner_names_only_the_final_test() -> None:
    assert cli.PARTITION == pt.FINAL_TEST
    assert cli.RUNNER == "run_triviaqa_final_test"
    assert "triviaqa_final_test_v1" in str(ft.EVALUATION_DB)
    assert str(ft.OUTPUT_DIR) == "artifacts/final_test"


def test_command_line_has_only_the_root_option() -> None:
    parser = cli._parser()
    options = {o for action in parser._actions for o in action.option_strings}
    assert options == {"-h", "--help", "--root"}
    for argv in (
        ["--partition", "calibration", "run"],
        ["run", "--limit", "5"],
        ["run", "--clear-stale-lock"],
        ["report", "--evaluation-db", "x"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_real_inputs_need_the_plan_resample_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "RESAMPLES", 30)
    with pytest.raises(cli.FinalTestRunError, match="2,000"):
        cli._resamples(ft.FROZEN_INPUTS)
    monkeypatch.setattr(cli, "RESAMPLES", None)
    assert cli._resamples(ft.FROZEN_INPUTS) == 2000


def test_run_report_verify(env: tuple[Path, Any], capsys: pytest.CaptureFixture[str]) -> None:
    root, inputs = env
    assert main(root, "run") == 0
    out = capsys.readouterr().out
    run = json.loads(out[out.index("{\n") :])
    assert run["ledger_records_for_run"] == N and run["run_complete"] is True
    assert run["network_attempts"] == 0
    assert not (root / ft.LOCK_FILE).exists()
    assert main(root, "report") == 0
    written = [p.read_bytes() for p in tracked(root)]
    summary = json.loads((root / ft.SUMMARY).read_text("utf-8"))
    assert summary["identity"]["execution_id"] == ft.FROZEN_EXECUTION_ID
    assert summary["identity"]["artifacts"]["state_policy"] == list(inputs.policy)
    assert summary["bootstrap"]["resamples"] == 30
    capsys.readouterr()
    assert main(root, "verify") == 0, capsys.readouterr()
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks and all(checks.values()), checks
    assert main(root, "report") == 0  # identical bytes: write-once is satisfied
    assert [p.read_bytes() for p in tracked(root)] == written
    entries = access_log(root)
    assert [e["command"] for e in entries] == ["run", "report", "verify", "report"]
    allowed = ft.allowed_files(json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text()))
    for entry in entries:
        assert entry["partition"] == pt.FINAL_TEST
        assert set(entry["files_opened"]) <= allowed
        for other in ("training", "calibration.jsonl", "reserve", "test.parquet"):
            assert not any(other in name for name in entry["files_opened"])


def test_rerun_replaces_no_row(env: tuple[Path, Any], capsys: pytest.CaptureFixture[str]) -> None:
    root, _ = env
    assert main(root, "run") == 0
    with PartitionEvaluationStore.open(root / ft.EVALUATION_DB, read_only=True) as ledger:
        (run_id,) = ledger.run_ids()
        before = [e.to_dict() for e in ledger.records(run_id)]
    capsys.readouterr()
    assert main(root, "run") == 0
    out = capsys.readouterr().out
    again = json.loads(out[out.index("{\n") :])
    assert again["skipped_already_committed"] == N and again["evaluated_this_session"] == 0
    with PartitionEvaluationStore.open(root / ft.EVALUATION_DB, read_only=True) as ledger:
        assert ledger.run_ids() == [run_id]
        assert [e.to_dict() for e in ledger.records(run_id)] == before


def test_an_interrupted_run_is_not_reported_and_resumes(
    env: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = env
    from test_partition_evaluation import synthetic_answer

    def interrupting(question: str) -> str:
        if int(question.rsplit(" ", 1)[1].rstrip("?")) >= 10:
            raise KeyboardInterrupt
        return synthetic_answer(question)

    monkeypatch.setattr(cli, "load_analyzer", lambda _c: (synthetic_analyzer(interrupting), 0.0))
    with pytest.raises(KeyboardInterrupt):
        main(root, "run")
    assert not (root / ft.LOCK_FILE).exists()
    assert main(root, "report") == 1
    assert not any(p.exists() for p in tracked(root))
    assert not (root / ft.SUMMARY).exists()
    monkeypatch.setattr(cli, "load_analyzer", lambda _c: (synthetic_analyzer(), 0.0))
    capsys.readouterr()
    assert main(root, "run") == 0
    out = capsys.readouterr().out
    resumed = json.loads(out[out.index("{\n") :])
    assert resumed["skipped_already_committed"] == 10
    assert resumed["evaluated_this_session"] == N - 10
    assert main(root, "report") == 0


def test_report_never_replaces_different_outputs(
    env: tuple[Path, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = env
    assert main(root, "run") == 0
    assert main(root, "report") == 0
    doc = root / ft.TRACKED_DOC
    doc.write_bytes(doc.read_bytes().replace(b"## 3.", b"## 3 .", 1))
    tampered = doc.read_bytes()
    assert main(root, "report") == 1
    assert doc.read_bytes() == tampered
    capsys.readouterr()
    assert main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["summary_scores_report_and_figures_regenerate_byte_identically"] is False


def test_verify_flags_tampered_outputs(
    env: tuple[Path, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = env
    assert main(root, "run") == 0
    assert main(root, "report") == 0
    figure = root / ft.FIGURE_FILES[2]
    figure.write_bytes(figure.read_bytes().replace(b'stroke-width="2"', b'stroke-width="3"', 1))
    capsys.readouterr()
    assert main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["summary_scores_report_and_figures_regenerate_byte_identically"] is False
    assert checks["no_fitting_or_threshold_selection"] is True


def test_a_stale_lock_is_never_removed(
    env: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = env
    lock = root / ft.LOCK_FILE
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"pid": 999_999_999, "host": "synthetic"}), "utf-8")
    assert main(root, "run") == 1
    assert lock.exists()
    assert not (root / ft.EVALUATION_DB).exists()


@pytest.mark.parametrize("problem", ["calibrator_hash", "policy_hash", "manifest", "run"])
def test_wrong_inputs_stop_before_the_final_test_is_opened(
    env: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    root, inputs = env
    if problem == "calibrator_hash":
        inputs = dataclasses.replace(
            inputs, calibrators={**inputs.calibrators, "combined": ("0" * 64, "0" * 64)}
        )
    elif problem == "policy_hash":
        inputs = dataclasses.replace(inputs, policy=(inputs.policy[0], "0" * 64))
    elif problem == "manifest":
        inputs = dataclasses.replace(
            inputs, final_test={**inputs.final_test, "ordered_question_ids_sha256": "0" * 64}
        )
    else:
        (root / ft.EVALUATION_DB).parent.mkdir(parents=True, exist_ok=True)
        with PartitionEvaluationStore.open(root / ft.EVALUATION_DB) as ledger:
            ledger.ensure_run("r" * 64, {"partition": {"partition": pt.CALIBRATION}}, N)
    monkeypatch.setattr(cli, "EXPECTED_INPUTS", inputs)
    name = Path(final_name(root)).name
    original = Path.read_bytes

    def guarded(self: Path) -> bytes:
        if self.name == name:
            raise AssertionError("the final-test file was read")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    for command in ("run", "report", "verify"):
        assert main(root, command) == 1
    assert not (root / ft.ACCESS_LOG).exists()
    assert not (root / ft.LOCK_FILE).exists()


def test_preflight_never_opens_the_final_test_file(
    env: tuple[Path, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = env
    name = Path(final_name(root)).name
    original_open = Path.open

    def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == name:
            raise AssertionError("the final-test file was opened")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(cli, "memory_status", lambda: {"cuda_available": True})
    assert main(root, "preflight") in (0, 1)
    out = capsys.readouterr().out
    report = json.loads(out[: out.rindex("}") + 1])
    assert report["final_test_file_metadata_only"]["size_matches_manifest"] is True
    assert final_name(root) not in report["files_opened"]
    (entry,) = access_log(root)
    assert entry["command"] == "preflight" and final_name(root) not in entry["files_opened"]
    assert not (root / ft.EVALUATION_DB).exists() and not (root / ft.LOCK_FILE).exists()


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_database_fitting_or_network_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import run_triviaqa_final_test as m\n"
        "for argv in (['--help'], ['run', '--help'], ['report', '--help'], ['verify', '--help'],"
        " ['preflight', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket', 'psutil', 'sklearn', 'scipy',"
        " 'secondlook.analysis', 'secondlook.calibration', 'secondlook.final_test'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "Fits nothing" in text and "--clear-stale-lock" not in text
