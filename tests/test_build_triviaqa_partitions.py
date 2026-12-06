"""Tests for experiments/build_triviaqa_partitions.py on SYNTHETIC Parquet fixtures.

No real TriviaQA data, model, network or cache is used. Nothing here feeds reported results.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import build_triviaqa_partitions as cli
from secondlook.datasets import partitions as pt
from test_partitions import config, project

REPOSITORY = Path(__file__).resolve().parents[1]


def run(root: Path, *command: str) -> tuple[int, str]:
    lines: list[str] = []
    code = cli.main(["--root", str(root), *command], out=lines.append, config=config())
    return code, "\n".join(lines)


def test_build_verify_summarize_and_rebuild(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    code, text = run(root, "build")
    assert code == 0, text
    built = json.loads(text)
    assert set(built["outputs"].values()) == {"written"}
    assert built["counts"] == {"training": 8, "calibration": 6, "reserve": 16, "final_test": 5}
    stored = {n: (root / built["files"][n]["relative_path"]).read_bytes() for n in built["files"]}
    manifest = (root / pt.DEFAULT_PARTITION_MANIFEST).read_bytes()

    code, text = run(root, "verify")
    assert code == 0 and json.loads(text)["verified"] is True
    code, text = run(root, "summarize")
    assert code == 0, text
    summary = json.loads(text)
    assert set(summary["stored_files"].values()) == {"matches manifest"}
    assert summary["inference_status"]["final_test"].startswith("no inference")

    code, text = run(root, "build", "--rebuild")
    assert code == 0 and set(json.loads(text)["outputs"].values()) == {"unchanged"}
    for name, data in stored.items():
        assert (root / built["files"][name]["relative_path"]).read_bytes() == data
    assert (root / pt.DEFAULT_PARTITION_MANIFEST).read_bytes() == manifest
    for text in (json.dumps(built), json.dumps(summary)):
        assert "trn_" not in text and "val_" not in text and "Synthetic" not in text


def test_mismatch_is_refused_without_rebuild(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    assert run(root, "build")[0] == 0
    path = root / pt.partition_relative_path(
        json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text("utf-8"))["source_revision"],
        "final_test",
    )
    original = path.read_bytes()
    path.write_bytes(original.replace(b"Value", b"Valve", 1))
    code, text = run(root, "verify")
    assert code == 1 and text.startswith("error: PartitionError")
    code, text = run(root, "summarize")
    assert code == 1 and "mismatch" in json.loads(text)["stored_files"]["final_test"]
    code, text = run(root, "build")
    assert code == 1 and "--rebuild" in text
    assert path.read_bytes() != original
    code, text = run(root, "build", "--rebuild")
    assert code == 0 and json.loads(text)["outputs"]["final_test"] == "rebuilt"
    assert path.read_bytes() == original


def test_missing_pilot_is_an_error(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    (root / "data/manifests/triviaqa_pilot_v1.json").unlink()
    code, text = run(root, "build")
    assert code == 1 and text.startswith("error:")
    assert not (root / pt.DEFAULT_PARTITION_MANIFEST).exists()


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_loads_no_model_database_or_network_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import build_triviaqa_partitions as m\n"
        "for argv in (['--help'], ['build', '--help'], ['verify', '--help'],"
        " ['summarize', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket', 'secondlook.generation',"
        " 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "--rebuild" in text and "source test is never read" in text


def test_build_opens_no_socket_and_loads_no_model(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    result = _subprocess(
        "import sys\n"
        "def hook(event, args):\n"
        "    if event.startswith('socket.'):\n"
        "        raise RuntimeError('network access: ' + event)\n"
        "sys.addaudithook(hook)\n"
        f"sys.path.insert(0, {str(REPOSITORY / 'tests')!r})\n"
        "import build_triviaqa_partitions as m\n"
        "from test_partitions import config\n"
        f"root = {str(root)!r}\n"
        "for command in (['build'], ['verify'], ['summarize']):\n"
        "    assert m.main(['--root', root, *command], config=config()) == 0, command\n"
        "for name in ('torch', 'transformers', 'secondlook.generation', 'secondlook.nli'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr + result.stdout
