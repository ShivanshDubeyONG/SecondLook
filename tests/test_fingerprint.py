"""Tests for secondlook.fingerprint and its role in the analysis ID.

All fingerprints here are SYNTHETIC except the CPU capture test, which reads
the local runtime without loading any model.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from secondlook.analysis import AnalysisConfig, analysis_id_payload, compute_analysis_id
from secondlook.fingerprint import (
    ANALYSIS_PIPELINE_VERSION,
    DeviceFingerprint,
    ExecutionFingerprint,
    FingerprintError,
    capture_execution_fingerprint,
)
from secondlook.generation import PrimaryGenerationConfig
from secondlook.nli import NLIConfig
from test_analysis import FINGERPRINT, QUESTION, build, complete, make_samples

ROOT = Path(__file__).resolve().parents[1]
CUDA_CONFIG = AnalysisConfig(
    primary=PrimaryGenerationConfig(device="cuda:0"), nli=NLIConfig(device="cuda:0")
)
CUDA_FINGERPRINT = dataclasses.replace(
    FINGERPRINT,
    cuda_runtime="13.2",
    devices=(DeviceFingerprint("cuda:0", "Test GPU 8GB", "8.9"),),
)


def cuda_id(fingerprint: ExecutionFingerprint) -> str:
    return compute_analysis_id(CUDA_CONFIG, QUESTION, fingerprint)


# --- analysis ID ---------------------------------------------------------------------------


def test_same_inputs_give_same_id() -> None:
    copy = ExecutionFingerprint.from_dict(CUDA_FINGERPRINT.to_dict())
    assert copy == CUDA_FINGERPRINT and copy is not CUDA_FINGERPRINT
    assert cuda_id(copy) == cuda_id(CUDA_FINGERPRINT)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("analysis_pipeline_version", "analysis_pipeline_v2"),
        ("python_implementation", "PyPy"),
        ("python_version", "3.11.10"),
        ("os_name", "OtherOS"),
        ("os_release", "2"),
        ("machine", "arm64"),
        ("torch_version", "0.0.1+test"),
        ("transformers_version", "0.0.1+test"),
        ("tokenizers_version", "0.0.1+test"),
        ("cuda_runtime", "12.8"),
    ],
)
def test_changing_a_runtime_field_changes_id(field: str, value: str) -> None:
    changes: dict[str, Any] = {field: value}
    changed = dataclasses.replace(CUDA_FINGERPRINT, **changes)
    assert cuda_id(changed) != cuda_id(CUDA_FINGERPRINT)


@pytest.mark.parametrize(
    "device",
    [
        DeviceFingerprint("cuda:0", "Other GPU 8GB", "8.9"),
        DeviceFingerprint("cuda:0", "Test GPU 8GB", "8.6"),
    ],
    ids=["gpu-name", "compute-capability"],
)
def test_changing_gpu_changes_id(device: DeviceFingerprint) -> None:
    changed = dataclasses.replace(CUDA_FINGERPRINT, devices=(device,))
    assert cuda_id(changed) != cuda_id(CUDA_FINGERPRINT)


def test_pipeline_version_is_hashed_explicitly() -> None:
    payload = analysis_id_payload(CUDA_CONFIG, QUESTION, CUDA_FINGERPRINT)
    assert payload["analysis_pipeline_version"] == ANALYSIS_PIPELINE_VERSION
    assert payload["execution_fingerprint"] == CUDA_FINGERPRINT.to_dict()
    assert set(payload) == {
        "analysis_schema_version",
        "analysis_pipeline_version",
        "question",
        "prompt",
        "config",
        "execution_fingerprint",
    }


def test_outputs_and_timings_do_not_affect_id() -> None:
    a = complete(build()[0].analyze(QUESTION))
    b = complete(build(samples=make_samples(["A", "B", "C", "D", "E"]))[0].analyze(QUESTION))
    assert a.samples != b.samples and a.clustering != b.clustering
    assert a.analysis_id == b.analysis_id
    ticks = iter(x * 0.25 for x in range(1000))
    c = complete(build(timer=lambda: next(ticks))[0].analyze(QUESTION))
    assert c.timings != a.timings and c.analysis_id == a.analysis_id


def test_no_local_path_in_fingerprint_or_id_payload() -> None:
    real = capture_execution_fingerprint(["cpu"])
    text = json.dumps(analysis_id_payload(AnalysisConfig(), QUESTION, real))
    for marker in ("hf_cache", "Users", "home", ".venv", "site-packages", "\\\\", ":/"):
        assert marker not in text
    assert str(ROOT) not in text and str(Path.home()) not in text


# --- validation and serialization -----------------------------------------------------------


def test_serialization_round_trip() -> None:
    for fp in (FINGERPRINT, CUDA_FINGERPRINT):
        data = json.loads(json.dumps(fp.to_dict(), allow_nan=False))
        assert ExecutionFingerprint.from_dict(data) == fp
    assert list(CUDA_FINGERPRINT.to_dict()["devices"][0]) == [
        "device",
        "gpu_name",
        "gpu_compute_capability",
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"python_version": ""},
        {"torch_version": " 2.0"},
        {"os_release": "C:\\Windows"},
        {"machine": "x86/64"},
        {"transformers_version": "4\n5"},
        {"tokenizers_version": None},
        {"cuda_runtime": ""},
        {"devices": ()},
        {"devices": [DeviceFingerprint("cpu")]},
        {"devices": (DeviceFingerprint("cpu"), DeviceFingerprint("cpu"))},
        {"devices": (DeviceFingerprint("cuda:0", "G", "8.9"), DeviceFingerprint("cpu"))},
        {"devices": (DeviceFingerprint("cuda:0", "G", "8.9"),)},  # no CUDA runtime
    ],
)
def test_invalid_fingerprint(changes: dict[str, Any]) -> None:
    with pytest.raises(FingerprintError):
        dataclasses.replace(FINGERPRINT, **changes)


@pytest.mark.parametrize(
    ("device", "name", "capability"),
    [
        ("cpu", "GPU", None),
        ("cpu", None, "8.9"),
        ("cuda:0", None, "8.9"),
        ("cuda:0", "GPU", None),
        ("cuda:0", "GPU", "eight"),
        ("cuda", "GPU", "8.9"),
        ("cuda:01", "GPU", "8.9"),
        ("mps", None, None),
    ],
)
def test_device_consistency(device: str, name: str | None, capability: str | None) -> None:
    with pytest.raises(FingerprintError):
        DeviceFingerprint(device, name, capability)


def test_mixed_cpu_and_cuda_devices_are_sorted() -> None:
    fp = dataclasses.replace(
        CUDA_FINGERPRINT,
        devices=(DeviceFingerprint("cpu"), DeviceFingerprint("cuda:0", "G", "8.9")),
    )
    assert fp.device_names == {"cpu", "cuda:0"}


def test_from_dict_rejects_unknown_keys() -> None:
    data = {**FINGERPRINT.to_dict(), "git_commit": "abc"}
    with pytest.raises(FingerprintError, match="unexpected keys"):
        ExecutionFingerprint.from_dict(data)


# --- production capture --------------------------------------------------------------------------


def test_capture_cpu_reads_local_runtime() -> None:
    fp = capture_execution_fingerprint(["cpu", "cpu"])
    assert fp.analysis_pipeline_version == ANALYSIS_PIPELINE_VERSION
    assert fp.python_version == platform.python_version()
    assert fp.python_implementation == platform.python_implementation()
    assert fp.torch_version == str(torch.__version__)
    assert fp.cuda_runtime == torch.version.cuda
    assert fp.devices == (DeviceFingerprint("cpu"),)


def test_capture_cuda_uses_device_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"Fake GPU {i}")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 9))
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    fp = capture_execution_fingerprint(["cuda:0", "cpu"])
    assert fp.devices == (
        DeviceFingerprint("cpu"),
        DeviceFingerprint("cuda:0", "Fake GPU 0", "8.9"),
    )
    assert fp.cuda_runtime == "13.2"


@pytest.mark.parametrize(("available", "count"), [(False, 0), (True, 1)])
def test_capture_rejects_unavailable_cuda(
    monkeypatch: pytest.MonkeyPatch, available: bool, count: int
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    with pytest.raises(FingerprintError, match="not available"):
        capture_execution_fingerprint(["cuda:1"])


def test_capture_rejects_unindexed_device() -> None:
    with pytest.raises(FingerprintError, match="cuda:<index>"):
        capture_execution_fingerprint(["cuda"])


def test_importing_fingerprint_and_analysis_does_not_import_transformers() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import secondlook.fingerprint, secondlook.analysis;"
        "secondlook.fingerprint.capture_execution_fingerprint(['cpu']);"
        "assert 'transformers' not in sys.modules, 'transformers was imported'"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
