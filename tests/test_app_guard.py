"""Offline environment, loopback-only network guard, settings and the server entry point.

The audit hook cannot be removed once installed, so every test that installs it runs in a
subprocess. No test makes a real non-loopback connection: the guard refuses each attempt before
any packet or DNS query is sent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from secondlook.app import guard
from secondlook.app.settings import (
    DEFAULT_DATABASE,
    DEFAULT_MODEL_CACHE,
    AppSettings,
    SettingsError,
    check_bind_host,
)

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _run(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-c", textwrap.dedent(code), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={"PYTHONPATH": str(ROOT / "src"), "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},
    )


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.8.9.10", "::1", "[::1]", "localhost", "LOCALHOST", b"127.0.0.1"],
)
def test_loopback_hosts(host: object) -> None:
    assert guard.is_loopback(host)


@pytest.mark.parametrize(
    "host",
    [
        "0.0.0.0",
        "::",
        "10.0.0.1",
        "192.168.1.2",
        "example.com",
        "",
        None,
        2130706433,
        "127.0.0.1.nip.io",
    ],
)
def test_non_loopback_hosts(host: object) -> None:
    assert not guard.is_loopback(host)


@pytest.mark.parametrize(
    ("event", "args", "expected"),
    [
        ("socket.bind", (None, ("127.0.0.1", 8765)), True),
        ("socket.bind", (None, ("0.0.0.0", 8765)), False),
        ("socket.bind", (None, ("::", 8765, 0, 0)), False),
        ("socket.connect", (None, ("127.0.0.1", 50000)), True),
        ("socket.connect", (None, ("93.184.215.14", 443)), False),
        ("socket.sendto", (None, ("8.8.8.8", 53)), False),
        ("socket.getaddrinfo", ("localhost", 8765, 0, 0, 0), True),
        ("socket.getaddrinfo", ("huggingface.co", 443, 0, 0, 0), False),
        ("socket.gethostbyname", ("example.com",), False),
        ("socket.gethostbyaddr", ("8.8.8.8",), False),
        ("socket.gethostbyaddr", ("127.0.0.1",), True),
        ("http.client.connect", (None, "huggingface.co", 443), False),
        ("http.client.connect", (None, "127.0.0.1", 8765), True),
        ("urllib.Request", ("https://huggingface.co/x", None, {}, "GET"), False),
        ("urllib.Request", ("http://127.0.0.1:8765/v1/health", None, {}, "GET"), True),
        ("open", ("file.txt", "r", 0), True),
    ],
)
def test_allowed(event: str, args: tuple[object, ...], expected: bool) -> None:
    assert guard.allowed(event, args) is expected


def test_offline_environment_applied_to_mapping() -> None:
    env = {"HF_HUB_OFFLINE": "0", "OTHER": "kept"}
    guard.apply_offline_environment(env)
    assert env["OTHER"] == "kept"
    for name, value in guard.OFFLINE_ENVIRONMENT.items():
        assert env[name] == value
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["OTEL_SDK_DISABLED"] == "true"


def test_guard_not_installed_on_import() -> None:
    result = _run(
        """
        import secondlook.app.server, secondlook.app.guard as g
        print(g.guard_installed())
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_guard_in_subprocess() -> None:
    result = _run(
        """
        import json, socket, urllib.request, http.client
        from secondlook.app import guard
        guard.install_loopback_guard()
        guard.install_loopback_guard()  # idempotent
        out = {}

        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(server.getsockname(), timeout=5)
        conn, _ = server.accept()
        client.sendall(b"ok")
        out["loopback"] = conn.recv(2).decode()
        for s in (client, conn, server):
            s.close()

        def refused(fn):
            try:
                fn()
            except guard.NetworkBlockedError:
                return True
            return False

        out["dns"] = refused(lambda: socket.getaddrinfo("example.com", 443))
        out["bind_any"] = refused(lambda: socket.socket().bind(("0.0.0.0", 0)))
        out["connect"] = refused(
            lambda: socket.socket().connect(("93.184.215.14", 443))
        )
        out["urllib"] = refused(
            lambda: urllib.request.urlopen("https://huggingface.co/", timeout=1)
        )
        out["http_client"] = refused(
            lambda: http.client.HTTPSConnection("huggingface.co", timeout=1).connect()
        )
        out["blocked"] = guard.blocked_attempts()
        out["installed"] = guard.guard_installed()
        print(json.dumps(out))
        """
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out == {
        "loopback": "ok",
        "dns": True,
        "bind_any": True,
        "connect": True,
        "urllib": True,
        "http_client": True,
        "blocked": out["blocked"],
        "installed": True,
    }
    assert out["blocked"] >= 5


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "example.com"])
def test_entry_point_refuses_non_loopback_host(host: str) -> None:
    result = _run("from secondlook.app.__main__ import main; main()", "--host", host)
    assert result.returncode == 2
    assert "loopback only" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("port", ["0", "70000"])
def test_entry_point_refuses_bad_port(port: str) -> None:
    result = _run("from secondlook.app.__main__ import main; main()", "--port", port)
    assert result.returncode == 2
    assert "port must be between" in result.stderr


def test_entry_point_rejects_bad_history_limit_without_traceback() -> None:
    code = """
    import os
    os.environ["SECONDLOOK_HISTORY_LIMIT"] = "many"
    from secondlook.app.__main__ import main
    main()
    """
    result = _run(code)
    assert result.returncode == 2
    assert "SECONDLOOK_HISTORY_LIMIT" in result.stderr
    assert "Traceback" not in result.stderr


def test_entry_point_help() -> None:
    result = _run("from secondlook.app.__main__ import main; main()", "--help")
    assert result.returncode == 0
    assert "not a truth detector" in result.stdout


def test_check_bind_host() -> None:
    assert check_bind_host("127.0.0.1") == "127.0.0.1"
    assert check_bind_host("localhost") == "localhost"
    with pytest.raises(SettingsError):
        check_bind_host("0.0.0.0")


def test_settings_defaults(tmp_path: Path) -> None:
    settings = AppSettings.from_environment({}, project_root=tmp_path)
    root = tmp_path.resolve()
    assert settings.database_path == root / DEFAULT_DATABASE
    assert settings.model_cache == root / DEFAULT_MODEL_CACHE
    assert settings.history_limit == 200


def test_settings_overrides(tmp_path: Path) -> None:
    absolute = tmp_path / "elsewhere" / "h.duckdb"
    settings = AppSettings.from_environment(
        {
            "SECONDLOOK_APP_DB": str(absolute),
            "SECONDLOOK_MODEL_CACHE": "cache_dir",
            "SECONDLOOK_HISTORY_LIMIT": "7",
        },
        project_root=tmp_path,
    )
    assert settings.database_path == absolute
    assert settings.model_cache == tmp_path.resolve() / "cache_dir"
    assert settings.history_limit == 7


@pytest.mark.parametrize("limit", ["0", "-1", "10001", "1.5", "many"])
def test_settings_invalid_history_limit(tmp_path: Path, limit: str) -> None:
    with pytest.raises(SettingsError):
        AppSettings.from_environment({"SECONDLOOK_HISTORY_LIMIT": limit}, project_root=tmp_path)
