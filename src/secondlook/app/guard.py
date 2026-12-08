"""Offline environment and a loopback-only network guard for the local server process.

The experiment runners' guard (``secondlook.final_test.install_network_guard``) blocks every
socket event, including ``bind``, so the server cannot use it. This guard allows sockets on
loopback addresses only, which is what serving on ``127.0.0.1`` needs, and refuses every other
connection, name lookup, bind or HTTP request. Audit hooks cannot be removed, so it is
installed only by the server entry point and the smoke script, never on import.
"""

from __future__ import annotations

import ipaddress
import os
import sys
from typing import Any, Final
from urllib.parse import urlsplit

OFFLINE_ENVIRONMENT: Final = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "OTEL_SDK_DISABLED": "true",
    "FASTAPI_OTEL_AUTO_CONFIGURE": "false",
}
LOOPBACK_NAMES: Final = frozenset({"localhost"})
_ADDRESS_EVENTS: Final = frozenset(
    {"socket.bind", "socket.connect", "socket.sendto", "socket.sendmsg"}
)
_NAME_EVENTS: Final = frozenset(
    {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex"}
)

_STATE: dict[str, Any] = {"installed": False, "blocked": 0}


class NetworkBlockedError(PermissionError):
    """A non-loopback network operation was refused."""


def apply_offline_environment(environ: dict[str, str] | None = None) -> None:
    """Force offline model loading and disable library telemetry for this process."""
    target = os.environ if environ is None else environ
    for name, value in OFFLINE_ENVIRONMENT.items():
        target[name] = value


def is_loopback(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    name = host.strip().strip("[]").split("%", 1)[0].lower()
    if name in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def allowed(event: str, args: tuple[Any, ...]) -> bool:
    """Whether the audit event may proceed. Unrelated events always may."""
    if event in _ADDRESS_EVENTS:
        address = args[1] if len(args) > 1 else None
        if address is None or isinstance(address, str | bytes):
            return True  # an already connected socket, or a local (AF_UNIX) path
        return isinstance(address, tuple) and bool(address) and is_loopback(address[0])
    if event in _NAME_EVENTS:
        host = args[0] if args else None
        return host is None or is_loopback(host)
    if event == "socket.gethostbyaddr":
        return bool(args) and is_loopback(args[0])
    if event == "http.client.connect":
        return len(args) > 1 and is_loopback(args[1])
    if event == "urllib.Request":
        return bool(args) and is_loopback(urlsplit(str(args[0])).hostname)
    return True


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if not allowed(event, args):
        _STATE["blocked"] += 1
        raise NetworkBlockedError(f"non-loopback network access refused: {event}")


def install_loopback_guard() -> None:
    """Install the guard once for this process. It cannot be removed."""
    if not _STATE["installed"]:
        sys.addaudithook(_hook)
        _STATE["installed"] = True


def guard_installed() -> bool:
    return bool(_STATE["installed"])


def blocked_attempts() -> int:
    return int(_STATE["blocked"])
