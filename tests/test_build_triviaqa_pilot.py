"""Tests for experiments/build_triviaqa_pilot.py on synthetic fixtures (no network, no model)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import build_triviaqa_pilot as cli
import triviaqa_fixtures as fx
from secondlook.datasets import triviaqa as tq

ROOT = Path(__file__).resolve().parents[1]
DEAD_PROXY = "http://127.0.0.1:9"


def run(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HTTPS_PROXY": DEAD_PROXY, "HTTP_PROXY": DEAD_PROXY, "NO_PROXY": ""}
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False, env=env
    )


def test_imports_load_no_model_or_duckdb() -> None:
    done = run(
        "import sys; sys.path[:0] = ['src', 'experiments'];"
        "import secondlook.datasets.triviaqa, build_triviaqa_pilot;"
        "heavy = {'torch', 'transformers', 'tokenizers', 'duckdb', 'urllib.request'};"
        "loaded = sorted(heavy & set(sys.modules));"
        "assert not loaded, loaded"
    )
    assert done.returncode == 0, done.stderr


def test_help_works_offline_from_another_directory(tmp_path: Path) -> None:
    env = {**os.environ, "HTTPS_PROXY": DEAD_PROXY, "HTTP_PROXY": DEAD_PROXY, "NO_PROXY": ""}
    done = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "build_triviaqa_pilot.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    for command in ("validate-source", "build", "verify"):
        assert command in done.stdout


def test_cli_build_verify_and_tamper(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [fx.row(f"cli_{i}", f"CLI question {i}?", [f"Alias {i}"]) for i in range(520)]
    fx.make_project(tmp_path, rows)
    root = ["--root", str(tmp_path)]

    assert cli.main([*root, "validate-source"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["train"]["usable_record_count"] == 520
    assert summary["test"]["rows_with_any_alias"] == 0
    assert summary["validation"]["role"] == "reserved_final_test_pool"

    assert cli.main([*root, "build"]) == 0
    built = json.loads(capsys.readouterr().out)
    assert built["outputs"] == {"jsonl": "written", "manifest": "written"}
    assert built["selected_count"] == 500
    out = capsys.readouterr().out
    assert "CLI question" not in out and "Alias" not in out

    assert cli.main([*root, "build"]) == 0
    assert json.loads(capsys.readouterr().out)["outputs"]["jsonl"] == "unchanged"
    assert cli.main([*root, "verify"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    jsonl = tmp_path / f"data/processed/triviaqa/{fx.REV}/pilot_v1.jsonl"
    assert len(jsonl.read_bytes().splitlines()) == 500
    jsonl.write_bytes(jsonl.read_bytes().replace(b"CLI question", b"CLI Question", 1))
    assert cli.main([*root, "verify"]) == 1
    assert cli.main([*root, "build"]) == 1
    assert "differs" in capsys.readouterr().err
    assert cli.main([*root, "build", "--rebuild"]) == 0
    assert cli.main([*root, "verify"]) == 0


def test_cli_refuses_test_split_with_aliases(tmp_path: Path) -> None:
    fx.make_project(tmp_path, fx.numbered_rows(3), test=[fx.row("t", "T?", ["Leaked"])])
    assert cli.main(["--root", str(tmp_path), "validate-source"]) == 1


def test_cli_has_no_sql_or_url_options(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli._parser()
    text = parser.format_help()
    for command in ("validate-source", "build", "verify"):
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--help"])
        text += capsys.readouterr().out
    assert "--rebuild" in text
    for word in ("--sql", "--url", "--revision", "--query"):
        assert word not in text
    assert (
        tq.DEFAULT_SOURCE_MANIFEST.as_posix() == "data/manifests/triviaqa_unfiltered_nocontext.json"
    )
