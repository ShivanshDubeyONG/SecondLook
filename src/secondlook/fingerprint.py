"""Execution fingerprint: the runtime that produced an analysis (``docs/DECISIONS.md`` D27).

The fingerprint records what configuration alone cannot: the manually
versioned analysis pipeline, the Python, library and CUDA runtime versions,
the operating system, and the GPU behind every CUDA device the analysis
requested. It is part of the analysis ID, so a result computed in a different
environment gets a different ID.

``ANALYSIS_PIPELINE_VERSION`` must be incremented whenever a code change can
alter generated answers, token statistics, NLI scores, clustering or the
serialized scientific output without otherwise changing the configuration.
The Git commit is deliberately not used: Git may be unavailable where the
package runs, and a dirty working tree makes a commit hash unreliable.

Importing this module imports neither torch nor transformers; the production
helper :func:`capture_execution_fingerprint` imports torch when called and
reads library versions from installed package metadata.
"""

from __future__ import annotations

import platform
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata
from typing import Any

__all__ = [
    "ANALYSIS_PIPELINE_VERSION",
    "DeviceFingerprint",
    "ExecutionFingerprint",
    "FingerprintError",
    "capture_execution_fingerprint",
]

# Increment on any code change that can alter scientific output without a config change.
ANALYSIS_PIPELINE_VERSION = "analysis_pipeline_v1"

_CUDA_DEVICE = re.compile(r"cuda:(0|[1-9][0-9]*)")
_CAPABILITY = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


class FingerprintError(ValueError):
    """A fingerprint field is missing, malformed or inconsistent."""


def _text(name: str, value: object) -> str:
    """A non-empty single-line identifier that cannot be a filesystem path."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise FingerprintError(f"{name} must be a non-empty string without outer whitespace")
    if any(c in value for c in "/\\") or not value.isprintable():
        raise FingerprintError(f"{name} must not contain path separators or control characters")
    return value


def _is_cuda(device: str) -> bool:
    return _CUDA_DEVICE.fullmatch(device) is not None


@dataclass(frozen=True, slots=True)
class DeviceFingerprint:
    """One requested device. GPU fields are set exactly when the device is CUDA."""

    device: str
    gpu_name: str | None = None
    gpu_compute_capability: str | None = None

    def __post_init__(self) -> None:
        _text("device", self.device)
        if self.device == "cpu":
            if self.gpu_name is not None or self.gpu_compute_capability is not None:
                raise FingerprintError("a cpu device must not have GPU fields")
            return
        if not _is_cuda(self.device):
            raise FingerprintError(f"device must be 'cpu' or 'cuda:<index>', got {self.device!r}")
        _text("gpu_name", self.gpu_name)
        capability = _text("gpu_compute_capability", self.gpu_compute_capability)
        if not _CAPABILITY.fullmatch(capability):
            raise FingerprintError(
                f"gpu_compute_capability must look like '8.9', got {capability!r}"
            )

    @property
    def is_cuda(self) -> bool:
        return _is_cuda(self.device)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "gpu_name": self.gpu_name,
            "gpu_compute_capability": self.gpu_compute_capability,
        }


@dataclass(frozen=True, slots=True)
class ExecutionFingerprint:
    """Runtime identity of one analysis; every field is part of the analysis ID.

    ``cuda_runtime`` is the CUDA version torch was built with (``torch.version.cuda``),
    ``None`` only for a CPU-only torch build. ``devices`` holds each distinct
    requested device once, sorted by name.
    """

    analysis_pipeline_version: str
    python_implementation: str
    python_version: str
    os_name: str
    os_release: str
    machine: str
    torch_version: str
    transformers_version: str
    tokenizers_version: str
    cuda_runtime: str | None
    devices: tuple[DeviceFingerprint, ...]

    def __post_init__(self) -> None:
        for name in (
            "analysis_pipeline_version",
            "python_implementation",
            "python_version",
            "os_name",
            "os_release",
            "machine",
            "torch_version",
            "transformers_version",
            "tokenizers_version",
        ):
            _text(name, getattr(self, name))
        if self.cuda_runtime is not None:
            _text("cuda_runtime", self.cuda_runtime)
        if not isinstance(self.devices, tuple) or not self.devices:
            raise FingerprintError("devices must be a non-empty tuple")
        if not all(isinstance(d, DeviceFingerprint) for d in self.devices):
            raise FingerprintError("devices must contain DeviceFingerprint records")
        names = [d.device for d in self.devices]
        if names != sorted(set(names)):
            raise FingerprintError("devices must be unique and sorted by device name")
        if any(d.is_cuda for d in self.devices) and self.cuda_runtime is None:
            raise FingerprintError("a CUDA device requires a CUDA runtime version")

    @property
    def device_names(self) -> frozenset[str]:
        return frozenset(d.device for d in self.devices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_pipeline_version": self.analysis_pipeline_version,
            "python_implementation": self.python_implementation,
            "python_version": self.python_version,
            "os_name": self.os_name,
            "os_release": self.os_release,
            "machine": self.machine,
            "torch_version": self.torch_version,
            "transformers_version": self.transformers_version,
            "tokenizers_version": self.tokenizers_version,
            "cuda_runtime": self.cuda_runtime,
            "devices": [d.to_dict() for d in self.devices],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionFingerprint:
        """Rebuild and re-validate a fingerprint from :meth:`to_dict` output."""
        if not isinstance(data, Mapping) or set(data) != set(cls.__dataclass_fields__):
            raise FingerprintError("fingerprint dict has missing or unexpected keys")
        devices = data["devices"]
        if not isinstance(devices, list) or not all(isinstance(d, Mapping) for d in devices):
            raise FingerprintError("devices must be a list of objects")
        if any(set(d) != set(DeviceFingerprint.__dataclass_fields__) for d in devices):
            raise FingerprintError("device dict has missing or unexpected keys")
        fields = {k: v for k, v in data.items() if k != "devices"}
        return cls(**fields, devices=tuple(DeviceFingerprint(**d) for d in devices))


def capture_execution_fingerprint(
    devices: Iterable[str], *, pipeline_version: str = ANALYSIS_PIPELINE_VERSION
) -> ExecutionFingerprint:
    """Inspect the local runtime for the given requested devices.

    Raises :class:`FingerprintError` if a requested CUDA device is not
    available; callers load the models first, so the loaders' own CUDA failure
    behaviour is unchanged.
    """
    import torch  # deferred: importing this module must stay lightweight

    records = []
    for device in sorted(set(devices)):
        if device == "cpu":
            records.append(DeviceFingerprint(device))
            continue
        if not _is_cuda(device):
            raise FingerprintError(f"device must be 'cpu' or 'cuda:<index>', got {device!r}")
        index = int(device.split(":", 1)[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise FingerprintError(f"{device} was requested but is not available")
        major, minor = torch.cuda.get_device_capability(index)
        records.append(
            DeviceFingerprint(device, torch.cuda.get_device_name(index), f"{major}.{minor}")
        )
    return ExecutionFingerprint(
        analysis_pipeline_version=pipeline_version,
        python_implementation=platform.python_implementation(),
        python_version=platform.python_version(),
        os_name=platform.system(),
        os_release=platform.release(),
        machine=platform.machine(),
        torch_version=str(torch.__version__),
        transformers_version=metadata.version("transformers"),
        tokenizers_version=metadata.version("tokenizers"),
        cuda_runtime=torch.version.cuda,
        devices=tuple(records),
    )
