"""Tests for experiments/select_triviaqa_combiner.py.

Everything is SYNTHETIC and lives in a temporary project root: an invented manifest training
entry and a DuckDB ledger of invented records ("synqid..."). The real training ledger, any
partition JSONL and every real result are never opened.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import select_triviaqa_combiner as cli
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook.correctness import POLICY_VERSION
from secondlook.partition_evaluation_storage import PartitionEvaluationStore
from test_combiner_selection import synthetic_ledger

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_ID = "4" * 64


def make_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, partition: str = "training"
) -> Path:
    root = tmp_path / "root"
    evaluations, expectation = synthetic_ledger(RUN_ID, determinate=60, ambiguous=3, cant_tell=1)
    manifest = {
        "partition_config": {"partition_version": "triviaqa_partitions_v1"},
        "partitions": {
            "training": {
                "count": expectation.record_count,
                "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
                "membership_sha256": expectation.membership_sha256,
            }
        },
    }
    (root / cli.PARTITION_MANIFEST).parent.mkdir(parents=True)
    (root / cli.PARTITION_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (root / cli.EVALUATION_DB).parent.mkdir(parents=True)
    config = {
        "partition": {
            "partition": partition,
            "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
            "membership_sha256": expectation.membership_sha256,
        },
        "record_limit": None,
        "correctness_policy_version": POLICY_VERSION,
    }
    with PartitionEvaluationStore.open(root / cli.EVALUATION_DB) as ledger:
        ledger.ensure_run(RUN_ID, config, expectation.record_count)
        for evaluation in evaluations:
            ledger.save_record(evaluation)
        ledger.mark_complete(RUN_ID)
    monkeypatch.setattr(cli, "EXPECTATION", expectation)
    monkeypatch.setattr(cli, "install_network_guard", lambda counter: None)
    return root


def main(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def test_preflight_reads_only_the_training_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    capsys.readouterr()
    assert main(root, "preflight") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["protocol_id"] == cs.FROZEN_PROTOCOL_ID
    assert report["eligible"] == 60
    assert report["label_counts"]["ambiguous"] == 3 and report["label_counts"]["cant_tell"] == 1
    assert not any(report["outputs_present"].values())
    assert not (root / cli.OUTPUT_DIR).exists() and not (root / cli.ARTIFACT_DIR).exists()


def test_run_writes_outputs_and_verify_regenerates_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    computed: list[Any] = []
    real_compute = cli._compute

    def spy(*args: Any) -> Any:
        computed.append(real_compute(*args))
        return computed[-1]

    monkeypatch.setattr(cli, "_compute", spy)
    assert main(root, "run") == 0
    summary = (root / cli.SUMMARY).read_text("utf-8")
    oof = (root / cli.OUT_OF_FOLD).read_text("utf-8").splitlines()
    assert len(oof) == 60 and json.loads(oof[0])["question_id"].startswith("synqid")
    ids = [json.loads(line)["question_id"] for line in oof]
    for method in cb.METHODS:
        data = (root / cli.ARTIFACT_DIR / f"{method}.json").read_bytes()
        artifact = cb.load_artifact(data, expected_protocol_id=cs.FROZEN_PROTOCOL_ID)
        text = data.decode("utf-8")
        assert artifact["training_run_id"] == RUN_ID
        assert not any(qid in text for qid in ids) and str(tmp_path) not in text
    assert not any(qid in summary for qid in ids) and str(tmp_path) not in summary
    assert json.loads(summary)["decision"]["selected_method"] in cb.METHODS

    capsys.readouterr()
    assert main(root, "verify") == 1  # the tracked report does not exist yet
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert [k for k, ok in checks.items() if not ok] == [
        f"{cli.TRACKED_DOC} regenerates identically"
    ]
    assert main(root, "report") == 0 and not (root / cli.TRACKED_DOC).exists()
    assert main(root, "report", "--write-doc") == 0
    report = (root / cli.TRACKED_DOC).read_text("utf-8")
    assert not any(qid in report for qid in ids) and str(tmp_path) not in report
    assert "uncalibrated" in report and "no state threshold was chosen" in report
    selected = json.loads(summary)["decision"]["selected_method"]
    assert f"Selected deployment candidate: `{selected}`" in report

    capsys.readouterr()
    assert main(root, "verify") == 0, capsys.readouterr()  # another independent computation
    assert len(computed) == 3 and computed[0][1] == computed[2][1]

    # A hand-edited report is detected.
    (root / cli.TRACKED_DOC).write_text(report + "edited\n", encoding="utf-8")
    capsys.readouterr()
    assert main(root, "verify") == 1
    (root / cli.TRACKED_DOC).write_text(report, encoding="utf-8")

    # Write semantics reuse the computed result instead of refitting.
    monkeypatch.setattr(cli, "_compute", lambda *args: computed[0])
    assert main(root, "run") == 0  # identical outputs: nothing is replaced

    path = root / cli.ARTIFACT_DIR / "combined.json"
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"selected_c":', b'"selected_c": ', 1))
    capsys.readouterr()
    assert main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["combined artifact is valid"] is False
    assert main(root, "run") == 1  # a different existing output is never replaced
    assert path.read_bytes() != original


def test_report_reason_restates_the_frozen_rule_for_every_combination() -> None:
    for bits in itertools.product((False, True), repeat=len(cs.PAIRS)):
        improves = dict(zip(cs.PAIRS, bits, strict=True))
        selected = cs.select_method(improves)
        decision = {
            "improves": {f"{a}>{b}": v for (a, b), v in improves.items()},
            "selected_method": selected,
        }
        lines = cli._selection_reason(decision, cb.METHODS)
        justified = [cb.SINGLE] + [
            m
            for m in cb.METHODS[1:]
            if any(
                line.startswith(f"- `{m}`") and line.endswith("**justified**.") for line in lines
            )
        ]
        assert justified[-1] == selected
        assert lines[-1] == f"- Selected: the most complex justified method, **`{selected}`**."


def test_calibration_run_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch, partition="calibration")
    assert main(root, "preflight") == 1
    assert "may not be used" in capsys.readouterr().err
    assert main(root, "run") == 1
    assert not (root / cli.OUTPUT_DIR).exists() and not (root / cli.ARTIFACT_DIR).exists()


def test_mismatched_inputs_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    expectation = cli.EXPECTATION
    for change in (
        {"ordered_question_ids_sha256": "0" * 64},
        {"label_counts": {**expectation.label_counts, "ambiguous": 4}},
        {"run_id": "3" * 64},
    ):
        monkeypatch.setattr(
            cli, "EXPECTATION", cs.TrainingExpectation(**(expectation.to_dict() | change))
        )
        assert main(root, "preflight") == 1
    monkeypatch.setattr(cli, "EXPECTATION", expectation)
    (root / cli.EVALUATION_DB).unlink()
    capsys.readouterr()
    assert main(root, "preflight") == 1
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--partition", "calibration", "run"],
        ["run", "--partition", "final_test"],
        ["--evaluation-db", "x.duckdb", "run"],
        ["calibrate"],
    ],
)
def test_no_option_selects_another_partition_or_store(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)
    assert raised.value.code == 2


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_learning_or_database_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import select_triviaqa_combiner as m\n"
        "for argv in (['--help'], ['run', '--help'], ['verify', '--help'],"
        " ['preflight', '--help'], ['report', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'sklearn', 'scipy',"
        " 'secondlook.analysis', 'secondlook.generation', 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "never opened" in text and "--partition" not in text


def test_outputs_are_ignored_or_tracked_as_designed() -> None:
    def ignored(path: Any) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(path)], cwd=REPOSITORY, check=False
        )
        return result.returncode == 0

    assert ignored(cli.SUMMARY) and ignored(cli.OUT_OF_FOLD)
    assert not ignored(cli.ARTIFACT_DIR / "combined.json")
