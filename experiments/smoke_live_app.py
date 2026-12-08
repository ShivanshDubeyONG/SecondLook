"""Opt-in real-model smoke test of the local application (Phase 7A). Not part of pytest.

Serves the real application (production model and risk-artifact loaders, Uvicorn, one worker)
on a free ``127.0.0.1`` port in this process, waits for readiness, and drives it over HTTP:
health, ready, about, one saved analysis of a question written for this smoke test (not a
TriviaQA record), a concurrent request (expected 409), history list / get / delete, and checks
that no response contains a local path. The history database is created in a temporary
directory and deleted afterwards; no experiment database or dataset file is opened.

Runs offline: the offline environment is set and the loopback-only network guard installed
before anything else is imported. The model cache listing (names, sizes, modification times) is
compared before and after to show nothing was downloaded or rewritten.

    .venv\\Scripts\\python.exe experiments\\smoke_live_app.py

Loads Qwen2.5-1.5B-Instruct and the NLI cross-encoder onto the GPU (about 6 GiB reserved).
Prints one aggregate JSON report and exits 0 only if every check passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secondlook.app import guard  # noqa: E402

guard.apply_offline_environment()
guard.install_loopback_guard()

import http.client  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

SMOKE_QUESTION = "Which planet in our solar system has the shortest orbital period around the Sun?"
READY_TIMEOUT_SECONDS = 900.0
HEADERS = {"Host": "127.0.0.1", "Content-Type": "application/json"}


def _cache_listing(cache: Path) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(cache).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(cache.rglob("*"))
        if path.is_file()
    }


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _request(
    port: int, method: str, path: str, body: Any = None, timeout: float = 600.0
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        conn.request(method, path, body=payload, headers=HEADERS)
        response = conn.getresponse()
        text = response.read().decode("utf-8")
        headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, headers, text
    finally:
        conn.close()


def main() -> int:
    import torch
    import uvicorn

    from secondlook.app.runtime import (
        AnalyzerRuntime,
        production_analyzer_loader,
        production_artifact_loader,
    )
    from secondlook.app.schemas import About, AppResult, HistoryList, Ready
    from secondlook.app.server import SECURITY_HEADERS, create_app
    from secondlook.app.settings import DEFAULT_MODEL_CACHE, AppSettings

    cache = ROOT / DEFAULT_MODEL_CACHE
    cache_before = _cache_listing(cache)
    workdir = Path(tempfile.mkdtemp(prefix="secondlook_smoke_"))
    settings = AppSettings(
        project_root=ROOT, database_path=workdir / "app.duckdb", model_cache=cache
    )
    runtime = AnalyzerRuntime(
        load_artifacts=production_artifact_loader(settings.project_root),
        load_analyzer=production_analyzer_loader(settings.model_cache),
    )
    app = create_app(settings=settings, runtime=runtime)
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            workers=1,
            proxy_headers=False,
            server_header=False,
            access_log=False,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, name="smoke-server", daemon=True)
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {"question": SMOKE_QUESTION}
    texts: list[str] = []
    try:
        thread.start()
        started = time.monotonic()
        while not server.started:
            if time.monotonic() - started > 60 or not thread.is_alive():
                raise RuntimeError("server did not start")
            time.sleep(0.1)

        status, headers, text = _request(port, "GET", "/v1/health")
        texts.append(text)
        checks["health_200"] = status == 200
        checks["security_headers"] = all(
            headers.get(name.decode("ascii")) == value.decode("ascii")
            for name, value in SECURITY_HEADERS
        )
        checks["no_server_header"] = "server" not in headers

        while True:
            status, _, text = _request(port, "GET", "/v1/ready")
            ready = Ready.model_validate_json(text)
            if ready.status != "loading":
                break
            if time.monotonic() - started > READY_TIMEOUT_SECONDS:
                raise RuntimeError("models did not finish loading")
            time.sleep(1.0)
        texts.append(text)
        report["load_seconds"] = round(time.monotonic() - started, 1)
        report["ready"] = ready.model_dump(mode="json")
        checks["ready"] = status == 200 and ready.status == "ready"
        if not checks["ready"]:
            raise RuntimeError("application is not ready")

        status, _, text = _request(port, "GET", "/v1/about")
        texts.append(text)
        about = About.model_validate_json(text)
        checks["about_200"] = status == 200

        outcome: dict[str, Any] = {}

        def analyze() -> None:
            outcome["response"] = _request(
                port, "POST", "/v1/analyze", {"question": SMOKE_QUESTION, "save": True}
            )

        worker = threading.Thread(target=analyze, name="smoke-analyze")
        analysis_started = time.monotonic()
        worker.start()
        time.sleep(2.0)
        busy_status, _, busy_text = _request(
            port, "POST", "/v1/analyze", {"question": SMOKE_QUESTION}
        )
        texts.append(busy_text)
        checks["concurrent_409"] = (
            busy_status == 409 and json.loads(busy_text)["error"]["code"] == "analyzer_busy"
        )
        worker.join()
        report["request_seconds"] = round(time.monotonic() - analysis_started, 1)
        status, _, text = outcome["response"]
        texts.append(text)
        checks["analyze_200"] = status == 200
        result = AppResult.model_validate_json(text)
        checks["result_schema"] = True
        checks["saved"] = result.saved and result.record_id is not None
        checks["risk_artifacts_match_about"] = (
            result.versions.risk_artifacts.model_dump() == about.risk_artifacts.model_dump()
        )
        report["result"] = {
            "analysis_status": result.analysis_status,
            "risk_state": result.state.risk_state,
            "ui_label": result.state.ui_label,
            "reason_code": result.assessment.reason_code,
            "answer": result.answer.text if result.answer else None,
            "estimated_risk_of_incorrect_answer": (
                result.risk.estimated_risk_of_incorrect_answer if result.risk else None
            ),
            "z": result.risk.z if result.risk else None,
            "dominant_cluster_share": (result.risk.dominant_cluster_share if result.risk else None),
            "sample_answers": [sample.text for sample in result.samples or []],
            "cluster_sizes": (
                [cluster.size for cluster in result.semantic.clusters] if result.semantic else None
            ),
            "primary_relationship": (
                result.semantic.primary_relationship.primary_relationship
                if result.semantic
                else None
            ),
            "timings_seconds": result.timings.model_dump(mode="json"),
        }

        status, _, text = _request(port, "GET", "/v1/history")
        texts.append(text)
        history = HistoryList.model_validate_json(text)
        checks["history_lists_record"] = status == 200 and [
            item.record_id for item in history.records
        ] == [result.record_id]

        status, _, text = _request(port, "GET", f"/v1/history/{result.record_id}")
        texts.append(text)
        checks["history_replay_identical"] = status == 200 and json.loads(text) == json.loads(
            outcome["response"][2]
        )

        status, _, _ = _request(port, "DELETE", f"/v1/history/{result.record_id}")
        checks["history_delete_204"] = status == 204
        status, _, text = _request(port, "GET", f"/v1/history/{result.record_id}")
        checks["deleted_record_404"] = status == 404

        forbidden = [str(ROOT), str(workdir), ROOT.as_posix(), "hf_cache", "\\Users\\", "/Users/"]
        checks["no_paths_in_responses"] = not any(
            marker.lower() in body.lower() for body in texts for marker in forbidden
        )
        if torch.cuda.is_available():
            report["cuda_max_memory_reserved_gib"] = round(
                torch.cuda.max_memory_reserved() / 2**30, 2
            )
    except Exception as exc:
        checks["completed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    else:
        checks["completed"] = True
    finally:
        server.should_exit = True
        thread.join(timeout=300)
        checks["server_stopped"] = not thread.is_alive()
        shutil.rmtree(workdir, ignore_errors=True)

    checks["model_cache_unchanged"] = _cache_listing(cache) == cache_before
    report["network_attempts_blocked"] = guard.blocked_attempts()
    checks["no_network_attempts"] = guard.blocked_attempts() == 0
    report["checks"] = checks
    report["smoke"] = "OK" if all(checks.values()) else "FAILED"
    print(json.dumps(report, indent=2))
    return 0 if report["smoke"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
