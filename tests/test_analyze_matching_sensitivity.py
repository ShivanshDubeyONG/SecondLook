"""Tests for experiments/analyze_matching_sensitivity.py that load no model.

Every question, alias, answer, analysis and judgement here is SYNTHETIC. The pilot,
ledger, analysis store, audit selection, decisions and provenance are built in temporary
directories with the helpers of ``test_audit_triviaqa_labels``. Nothing here feeds
reported results.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import analyze_matching_sensitivity as cli
import run_triviaqa_pilot as pilot_cli
from secondlook import matching_sensitivity as ms
from secondlook.evaluation import PilotRecord, run_records
from secondlook.evaluation_storage import EvaluationStore
from secondlook.storage import AnalysisStore, StorageConfig
from test_audit_triviaqa_labels import (
    IDS,
    PROTECTED,
    QUESTIONS,
    RUN_ID,
    SYNTHETIC,
    Session,
    _analyzer,
    _write_pilot,
)
from test_audit_triviaqa_labels import run as audit_run

REPOSITORY = Path(__file__).resolve().parents[1]
GROUPS = ("1-2=Assistant-A", "3-6=Assistant-B")


def _provenance(decisions_sha256: str, selection_id: str, **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "synthetic",
        "audit_selection_id": selection_id,
        "review_mode": "llm_assisted_exploratory",
        "reviewers_by_position": [
            {"positions": "1-2", "reviewer": "Assistant-A"},
            {"positions": "3-6", "reviewer": "Assistant-B"},
        ],
        "human_ground_truth": False,
        "ground_truth_statement": "synthetic",
        "external_verification_used": False,
        "external_verification_statement": "synthetic",
        "decisions_file_sha256": decisions_sha256,
        "completed_at_utc": "2026-01-01T00:00:00Z",
    } | changes


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    return build_env(tmp_path)


def build_env(tmp_path: Path) -> dict[str, Any]:
    """Synthetic pilot, ledger, completed audit and provenance; returns CLI arguments."""
    root = tmp_path / "root"
    manifest = _write_pilot(root)
    out = tmp_path / "out"
    out.mkdir()
    records = tuple(
        PilotRecord(i, IDS[i], QUESTIONS[i], aliases, "train")
        for i, (aliases, _, _) in enumerate(SYNTHETIC)
    )
    with (
        AnalysisStore.open(StorageConfig(out / "analyses.duckdb")) as store,
        EvaluationStore.open(out / "evaluations.duckdb") as ledger,
    ):
        ledger.ensure_run(
            RUN_ID,
            {"pilot": pilot_cli.pilot_identity(manifest), "record_limit": None, "synthetic": True},
            len(records),
        )
        run_records(records, _analyzer(), store, ledger, RUN_ID, progress=lambda _: None)
    common = ["--root", str(root), "--evaluation-db", str(out / "evaluations.duckdb")]
    files = [
        "--selection",
        str(out / "selection.jsonl"),
        "--decisions",
        str(out / "decisions.jsonl"),
    ]
    audit_args = [*common, "--analysis-db", str(out / "analyses.duckdb"), *files]
    audit_args += ["--summary", str(out / "summary.json")]
    audit_args += ["--legacy-queue", str(out / "absent.jsonl")]
    assert audit_run(audit_args, "build-selection")[0] == 0
    answers = [a for _ in range(6) for a in ("acceptable", "", "", "y")]
    code, session = audit_run(audit_args, "start", session=Session(answers))
    assert code == 0 and "All 6 items have a decision" in session.text
    decisions_sha = hashlib.sha256((out / "decisions.jsonl").read_bytes()).hexdigest()
    selection_id = json.loads((out / "selection.jsonl").read_text().splitlines()[0])[
        "audit_selection_id"
    ]
    (out / "provenance.json").write_text(
        json.dumps(_provenance(decisions_sha, selection_id)), encoding="utf-8"
    )
    args = [
        *common,
        *files,
        "--provenance",
        str(out / "provenance.json"),
        "--artifact",
        str(out / "sensitivity.json"),
        "--doc",
        str(out / "MATCHING_SENSITIVITY.md"),
        "--expected-run-id",
        RUN_ID,
        "--expected-selection-id",
        selection_id,
        "--expected-decisions-sha256",
        decisions_sha,
        "--expected-records",
        str(len(SYNTHETIC)),
        "--expected-decisions",
        "6",
    ]
    for group in GROUPS:
        args += ["--expected-reviewer-group", group]
    return {"out": out, "args": args, "decisions_sha": decisions_sha, "selection": selection_id}


def run(args: list[str], *command: str) -> tuple[int, str]:
    lines: list[str] = []
    code = cli.main([*args, *command], out=lines.append)
    return code, "\n".join(lines)


def test_run_verify_and_determinism(env: dict[str, Any]) -> None:
    out, args = env["out"], env["args"]
    code, text = run(args, "run", "--write-doc")
    assert code == 0, text
    report = json.loads(text)
    artifact = (out / "sensitivity.json").read_bytes()
    doc = (out / "MATCHING_SENSITIVITY.md").read_bytes()
    assert report["artifact_sha256"] == hashlib.sha256(artifact).hexdigest()
    assert report["candidate_rule_selected"] is None
    assert report["labelled_correct"] == {
        ms.EXACT: 2,
        ms.FORWARD: 3,
        ms.SYMMETRIC: 3,
        ms.GUARDED: 3,
    }
    assert report["audit_agreement"] == {ms.EXACT: 2, ms.FORWARD: 3, ms.SYMMETRIC: 3, ms.GUARDED: 3}
    assert run(args, "run", "--write-doc")[0] == 0
    assert (out / "sensitivity.json").read_bytes() == artifact
    assert (out / "MATCHING_SENSITIVITY.md").read_bytes() == doc
    code, text = run(args, "verify")
    assert code == 0 and all(json.loads(text)["checks"].values())
    aggregate = json.loads(artifact)["aggregate"]
    assert aggregate["inputs"]["cant_tell_records"] == 1
    assert aggregate["full_pilot"][ms.FORWARD]["changed_from_exact"] == 1
    groups = aggregate["audit_comparison"][ms.EXACT]["by_reviewer_group"]
    assert list(groups) == ["positions_1-2_Assistant-A", "positions_3-6_Assistant-B"]


def test_tracked_report_contains_no_protected_content(env: dict[str, Any]) -> None:
    out, args = env["out"], env["args"]
    assert run(args, "run", "--write-doc")[0] == 0
    text = (out / "MATCHING_SENSITIVITY.md").read_text(encoding="utf-8")
    for protected in PROTECTED:
        assert protected not in text
    assert str(out) not in text and "LLM-assisted exploratory review" in text
    # the ignored artifact is allowed to hold IDs and rule results
    assert IDS[0] in (out / "sensitivity.json").read_text(encoding="utf-8")


def test_verify_detects_a_changed_artifact(env: dict[str, Any]) -> None:
    out, args = env["out"], env["args"]
    assert run(args, "run")[0] == 0
    code, text = run(args, "verify")
    assert code == 1 and json.loads(text)["checks"]["report_matches_recomputation"] is False
    assert run(args, "run", "--write-doc")[0] == 0
    path = out / "sensitivity.json"
    path.write_bytes(path.read_bytes().replace(b'"matched": true', b'"matched": false', 1))
    assert run(args, "verify")[0] == 1


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--expected-run-id", "other-run"),
        ("--expected-selection-id", "0" * 64),
        ("--expected-decisions-sha256", "0" * 64),
        ("--expected-records", "500"),
        ("--expected-decisions", "80"),
        ("--expected-reviewer-group", "1-6=Assistant-A"),
    ],
)
def test_identity_or_hash_mismatch_stops(env: dict[str, Any], flag: str, value: str) -> None:
    args = list(env["args"])
    if flag == "--expected-reviewer-group":
        args = [a for a in args if a not in GROUPS and a != flag]
    else:
        args[args.index(flag) + 1] = value
    args += [flag, value] if flag == "--expected-reviewer-group" else []
    code, text = run(args, "run")
    assert code == 1 and text.startswith("error:")
    assert not (env["out"] / "sensitivity.json").exists()


@pytest.mark.parametrize(
    "change",
    [{"human_ground_truth": True}, {"external_verification_used": True}, {"review_mode": "human"}],
)
def test_invalid_provenance_stops(env: dict[str, Any], change: dict[str, Any]) -> None:
    out = env["out"]
    (out / "provenance.json").write_text(
        json.dumps(_provenance(env["decisions_sha"], env["selection"], **change)),
        encoding="utf-8",
    )
    code, text = run(env["args"], "run")
    assert code == 1 and "provenance" in text


def test_changed_decisions_stop(env: dict[str, Any]) -> None:
    path = env["out"] / "decisions.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    code, text = run(env["args"], "run")
    assert code == 1 and "hash" in text


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_or_database_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import analyze_matching_sensitivity as m\n"
        "for argv in (['--help'], ['run', '--help'], ['verify', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    assert "--write-doc" in result.stdout and "verify" in result.stdout


def test_run_imports_no_model_libraries_and_opens_no_socket(env: dict[str, Any]) -> None:
    result = _subprocess(
        "import sys\n"
        "def hook(event, args):\n"
        "    if event.startswith('socket.'):\n"
        "        raise RuntimeError('network access: ' + event)\n"
        "sys.addaudithook(hook)\n"
        "import analyze_matching_sensitivity as m\n"
        f"assert m.main({env['args']!r} + ['run']) == 0\n"
        "for name in ('torch', 'transformers'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr + result.stdout
