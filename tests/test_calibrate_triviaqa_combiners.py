"""Tests for experiments/calibrate_triviaqa_combiners.py.

Everything is SYNTHETIC and lives in a temporary project root: an invented manifest
calibration entry, a DuckDB ledger of invented records, and four combiners fitted on invented
data. The real ledgers, partition files, combiners and model stores are never opened, and no
real calibrator or threshold is produced.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import calibrate_triviaqa_combiners as cli
from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import state_policy as sp
from secondlook.correctness import POLICY_VERSION
from secondlook.datasets import partitions as pt
from secondlook.partition_evaluation_storage import PartitionEvaluationStore
from test_calibration import CAL_RUN, calibration_ledger, synthetic_combiners

REPOSITORY = Path(__file__).resolve().parents[1]


def make_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, partition: str = pt.CALIBRATION
) -> Path:
    root = tmp_path / "root"
    evaluations, expectation = calibration_ledger()
    manifest = {
        "partition_config": {"partition_version": pt.PARTITION_VERSION},
        "partitions": {
            pt.CALIBRATION: {
                "count": expectation.record_count,
                "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
                "membership_sha256": expectation.membership_sha256,
                "local_output": {"sha256": expectation.jsonl_sha256},
            }
        },
    }
    (root / cli.PARTITION_MANIFEST).parent.mkdir(parents=True)
    (root / cli.PARTITION_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    files, hashes = synthetic_combiners()
    (root / cli.COMBINER_DIR).mkdir(parents=True)
    for method, data in files.items():
        (root / cli.COMBINER_DIR / f"{method}.json").write_bytes(data)
    (root / cli.EVALUATION_DB).parent.mkdir(parents=True)
    config = {
        "partition": {
            "partition": partition,
            "expected_count": expectation.record_count,
            "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
            "membership_sha256": expectation.membership_sha256,
            "jsonl_sha256": expectation.jsonl_sha256,
        },
        "record_limit": None,
        "correctness_policy_version": POLICY_VERSION,
    }
    with PartitionEvaluationStore.open(root / cli.EVALUATION_DB) as ledger:
        ledger.ensure_run(CAL_RUN, config, expectation.record_count)
        for evaluation in evaluations:
            ledger.save_record(evaluation)
        ledger.mark_complete(CAL_RUN)
    monkeypatch.setattr(cli, "EXPECTATION", expectation)
    monkeypatch.setattr(cli, "COMBINER_HASHES", hashes)
    monkeypatch.setattr(cli, "RESAMPLES", 5)
    monkeypatch.setattr(cli, "install_network_guard", lambda counter: None)
    return root


def main(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def outputs(root: Path) -> list[Path]:
    paths = [cli.SUMMARY, cli.SCORES, cli.POLICY_FILE]
    paths += [cli.CALIBRATOR_DIR / f"{m}.json" for m in cal.CALIBRATED_METHODS]
    return [root / p for p in paths]


def test_preflight_fits_nothing_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    capsys.readouterr()
    assert main(root, "preflight") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["protocol_id"] == cal.FROZEN_PROTOCOL_ID
    assert report["calibration_run_id"] == CAL_RUN
    assert not any(report["outputs_present"].values())
    assert not any(p.exists() for p in outputs(root))


def test_run_verify_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    assert main(root, "run") == 0
    assert all(p.is_file() for p in outputs(root))
    ids = [json.loads(line)["question_id"] for line in (root / cli.SCORES).read_text().splitlines()]
    assert ids
    for path in outputs(root):
        data = path.read_bytes()
        assert b"\r\n" not in data and data.endswith(b"\n")
        if path != root / cli.SCORES:
            text = data.decode("utf-8")
            assert not any(qid in text for qid in ids) and str(tmp_path) not in text
    token_bytes = (root / cli.CALIBRATOR_DIR / f"{cb.TOKEN}.json").read_bytes()
    token = cal.load_calibrator_artifact(
        token_bytes,
        expected_protocol_id=cal.FROZEN_PROTOCOL_ID,
        frozen_combiners=cli.COMBINER_HASHES,
    )
    assert token["calibration_run_id"] == CAL_RUN
    policy = json.loads((root / cli.POLICY_FILE).read_text("utf-8"))
    assert (
        policy["method"] == cb.TOKEN
        and policy["calibrator_artifact_sha256"] == token["artifact_sha256"]
    )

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
    lowered = report.lower()
    for phrase in ("hallucination", "fact-check", "verified"):
        assert phrase not in lowered
    assert lowered.count("guarantee") == lowered.count("not guaranteed")
    assert "agreement between samples is not correctness" in lowered
    for state in sp.STATES:
        assert sp.UI_LABELS[state] in report
    capsys.readouterr()
    assert main(root, "verify") == 0, capsys.readouterr().out
    # a CRLF copy of the Markdown report is accepted; the JSON artifacts are not
    doc = root / cli.TRACKED_DOC
    doc.write_bytes(doc.read_bytes().replace(b"\n", b"\r\n"))
    assert main(root, "verify") == 0


def test_run_never_replaces_different_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_root(tmp_path, monkeypatch)
    assert main(root, "run") == 0
    before = {p: p.read_bytes() for p in outputs(root)}
    assert main(root, "run") == 0  # identical outputs: nothing to do
    assert before == {p: p.read_bytes() for p in outputs(root)}
    policy = root / cli.POLICY_FILE
    policy.write_bytes(policy.read_bytes().replace(b"\n", b"\r\n"))
    assert main(root, "run") == 1
    assert policy.read_bytes() != before[policy]


def test_verify_detects_a_tampered_calibrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path, monkeypatch)
    assert main(root, "run") == 0
    assert main(root, "report", "--write-doc") == 0
    path = root / cli.CALIBRATOR_DIR / f"{cb.TOKEN}.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    capsys.readouterr()
    assert main(root, "verify") == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks[f"{cli.CALIBRATOR_DIR / (cb.TOKEN + '.json')} regenerates identically"] is False
    assert checks["calibrators and state policy load and link"] is False


@pytest.mark.parametrize("partition", [pt.TRAINING, pt.FINAL_TEST, "reserve"])
def test_a_ledger_from_another_partition_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partition: str
) -> None:
    root = make_root(tmp_path, monkeypatch, partition=partition)
    assert main(root, "preflight") == 1
    assert main(root, "run") == 1
    assert not any(p.exists() for p in outputs(root))


def test_changed_combiner_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path, monkeypatch)
    path = root / cli.COMBINER_DIR / f"{cb.SEMANTIC}.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert main(root, "run") == 1
    assert not any(p.exists() for p in outputs(root))


def test_the_default_combiner_hashes_are_d39(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "COMBINER_HASHES", None)
    monkeypatch.setattr(cli, "RESAMPLES", None)
    monkeypatch.setattr(cli, "EXPECTATION", None)
    assert cli._combiner_hashes() is cal.FROZEN_COMBINERS
    assert cli._resamples() == 2000
    assert cli._expectation() is cal.CALIBRATION_EXPECTATION


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_fitting_model_or_database_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import calibrate_triviaqa_combiners as m\n"
        "for argv in (['--help'], ['run', '--help'], ['report', '--help'], ['verify', '--help'],"
        " ['preflight', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('sklearn', 'torch', 'transformers', 'duckdb',"
        " 'secondlook.analysis', 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    assert "never opened" in " ".join(result.stdout.split())
