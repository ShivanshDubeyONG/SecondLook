"""Same-origin frontend serving: the built page at ``/``, plain files outside ``/v1``, the API
untouched. Every frontend directory here is a temporary synthetic build written by the test
(placeholder markup, not the real frontend); no developer build is needed and no model loads."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi.testclient import TestClient

import app_fixtures as af
from secondlook.app import server as server_module
from secondlook.app.settings import AppSettings

INDEX = b'<!DOCTYPE html><html><script src="/theme-init.js"></script></html>'
SCRIPT = b"console.log('synthetic test bundle');"
STYLE = b"body { color: black; }"
# A synthetic figure, standing in for the Results page's copied SVG figures (D48).
FIGURE = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>'
OPENAPI_FIXTURE = af.ROOT / "tests" / "fixtures" / "app_openapi_v1.json"


def synthetic_build(root: Path) -> Path:
    dist = root / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_bytes(INDEX)
    (dist / "theme-init.js").write_bytes(SCRIPT)
    (dist / "assets" / "index-test.js").write_bytes(SCRIPT)
    (dist / "assets" / "index-test.css").write_bytes(STYLE)
    (dist / "assets" / "figure-test.svg").write_bytes(FIGURE)
    (dist / "notes.md").write_bytes(b"not a served type")
    (dist / ".hidden.js").write_bytes(SCRIPT)
    (root / "secret.txt").write_bytes(b"outside the build")
    return dist


@contextmanager
def frontend_client(tmp_path: Path, dist: Path | None) -> Iterator[TestClient]:
    settings = dataclasses.replace(af.settings(tmp_path), frontend_dist=dist)
    app = server_module.create_app(settings=settings, runtime=af.runtime(af.FakeAnalyzer()))
    with TestClient(app, base_url=af.BASE_URL, raise_server_exceptions=False) as client:
        yield client


def error_code(response: object) -> str:
    code: str = response.json()["error"]["code"]  # type: ignore[attr-defined]
    return code


def assert_secured(response: object) -> None:
    headers = response.headers  # type: ignore[attr-defined]
    assert headers["content-security-policy"] == server_module.CONTENT_SECURITY_POLICY
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in headers
    assert "server" not in headers


def test_root_serves_the_built_page_with_the_security_headers(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.content == INDEX
        assert page.headers["content-type"] == "text/html; charset=utf-8"
        assert_secured(page)
        assert client.get("/index.html").content == INDEX


def test_assets_are_served_with_their_types(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        script = client.get("/assets/index-test.js")
        style = client.get("/assets/index-test.css")
        theme = client.get("/theme-init.js")
        figure = client.get("/assets/figure-test.svg")
    assert script.status_code == 200 and script.content == SCRIPT
    assert script.headers["content-type"] == "text/javascript; charset=utf-8"
    assert style.status_code == 200 and style.content == STYLE
    assert style.headers["content-type"] == "text/css; charset=utf-8"
    assert theme.status_code == 200
    assert figure.status_code == 200 and figure.content == FIGURE
    assert figure.headers["content-type"] == "image/svg+xml"
    for response in (script, style, theme, figure):
        assert_secured(response)


def test_head_returns_headers_without_a_body(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        head = client.head("/")
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(INDEX))


def test_the_api_is_never_served_from_disk(tmp_path: Path) -> None:
    dist = synthetic_build(tmp_path)
    (dist / "v1").mkdir()
    (dist / "v1" / "health.json").write_bytes(b'{"from": "disk"}')
    with frontend_client(tmp_path, dist) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200 and health.json()["status"] == "alive"
        for response in (
            client.get("/v1/nowhere"),
            client.get("/v1"),
            client.get("/v1/health.json"),
            client.post("/v1/nowhere", json={}),
            client.delete("/v1/nowhere"),
        ):
            assert response.status_code == 404
            assert error_code(response) == "not_found"
            assert response.headers["content-type"].startswith("application/json")
            assert INDEX not in response.content
            assert_secured(response)
        openapi = client.get("/v1/openapi.json").json()
    assert openapi == json.loads(OPENAPI_FIXTURE.read_text(encoding="utf-8"))


def test_unknown_paths_are_json_404s_not_the_page(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        for path in (
            "/history",
            "/assets/missing.js",
            "/notes.md",
            "/.hidden.js",
            "/assets",
            "/docs",
            "/redoc",
            "/v1x",
        ):
            response = client.get(path)
            assert response.status_code == 404, path
            assert error_code(response) == "not_found", path
            assert INDEX not in response.content, path


def test_paths_cannot_leave_the_build_directory(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        for path in (
            "/..%2fsecret.txt",
            "/%2e%2e/secret.txt",
            "/assets/..%2f..%2fsecret.txt",
            "/assets%5c..%5c..%5csecret.txt",
            "/C:%5cWindows%5cwin.ini",
            "/index.html%00.js",
        ):
            response = client.get(path)
            assert response.status_code == 404, path
            assert b"outside the build" not in response.content, path


def test_only_get_and_head_reach_the_page(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        for response in (
            client.post("/", json={}),
            client.put("/assets/index-test.js", content=b"x"),
            client.delete("/"),
        ):
            assert response.status_code in (405, 415)
            assert_secured(response)
        assert error_code(client.delete("/")) == "method_not_allowed"


def test_the_page_keeps_the_trusted_host_check(tmp_path: Path) -> None:
    with frontend_client(tmp_path, synthetic_build(tmp_path)) as client:
        response = client.get("/", headers={"Host": "evil.example"})
    assert response.status_code == 400
    assert error_code(response) == "invalid_host"
    assert INDEX not in response.content


def test_a_missing_build_runs_api_only_and_says_so(tmp_path: Path) -> None:
    with frontend_client(tmp_path, tmp_path / "not_built") as client:
        page = client.get("/")
        assert page.status_code == 404
        assert error_code(page) == "frontend_not_built"
        assert "npm run build" in page.json()["error"]["message"]
        assert_secured(page)
        assert error_code(client.get("/assets/index-test.js")) == "not_found"
        assert client.get("/v1/health").status_code == 200


def test_no_configured_build_leaves_the_api_unchanged(tmp_path: Path) -> None:
    with frontend_client(tmp_path, None) as client:
        assert error_code(client.get("/")) == "not_found"
        assert client.get("/v1/health").status_code == 200


def test_the_default_build_directory_is_frontend_dist(tmp_path: Path) -> None:
    default = AppSettings.from_environment({}, project_root=tmp_path)
    assert default.frontend_dist == tmp_path.resolve() / "frontend" / "dist"
    custom = AppSettings.from_environment(
        {"SECONDLOOK_FRONTEND_DIST": "elsewhere/build"}, project_root=tmp_path
    )
    assert custom.frontend_dist == tmp_path.resolve() / "elsewhere" / "build"


def test_the_launcher_builds_with_npm_cmd_not_the_powershell_shim() -> None:
    # npm 10's npm.ps1 rebuilds its arguments from the calling statement; inside the launcher's
    # try block that turned "npm run build" into "npm pm run build" (D52). The launcher must call
    # npm.cmd directly.
    launcher = (af.ROOT / "scripts" / "start_secondlook.ps1").read_text(encoding="utf-8")
    code = "\n".join(line for line in launcher.splitlines() if not line.lstrip().startswith("#"))
    assert "& npm.cmd run build" in code
    assert "& npm run build" not in code
