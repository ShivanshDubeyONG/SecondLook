"""End-to-end tests of the local API with SYNTHETIC fake analyzers (no model is ever loaded).

The risk artifacts are the real tracked D39/D41 files; the analyses are synthetic and only
exercise the code (``tests/app_fixtures.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest
from fastapi.testclient import TestClient

import app_fixtures as af
from secondlook import live_risk as lr
from secondlook import state_policy as sp
from secondlook.app import about as about_module
from secondlook.app import runtime as runtime_module
from secondlook.app import server as server_module
from secondlook.app.runtime import LoadFailure
from secondlook.app.schemas import About, AppResult, HistoryList, Ready
from secondlook.app.store import AppHistoryStore, AppStoreError
from secondlook.generation import GenerationError

Q = "Which planet is closest to the Sun?"
JSON = {"Content-Type": "application/json"}
FIXTURE = af.ROOT / "tests" / "fixtures" / "app_openapi_v1.json"


def post(client: TestClient, body: Any, **kwargs: Any) -> Any:
    return client.post("/v1/analyze", content=json.dumps(body), headers=JSON, **kwargs)


def error_code(response: Any) -> str:
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}
    code: str = body["error"]["code"]
    return code


# --- health, readiness, lazy loading -----------------------------------------------------------


def test_health_answers_while_models_are_still_loading(tmp_path: Path) -> None:
    gate = threading.Event()

    def slow_loader() -> af.FakeAnalyzer:
        gate.wait(30)
        return af.FakeAnalyzer()

    with af.client(tmp_path, slow_loader, wait=False) as (client, rt):
        response = client.get("/v1/health")
        assert response.status_code == 200
        assert response.json() == {"status": "alive", "app_version": "0.1.0"}
        ready = client.get("/v1/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "loading" and ready.json()["reason_code"] is None
        assert error_code(post(client, {"question": Q})) == "not_ready"
        gate.set()
        assert rt.wait_until_settled(30)
        ready = client.get("/v1/ready")
        assert ready.status_code == 200
        assert Ready.model_validate(ready.json()).status == "ready"


def test_creating_the_app_loads_nothing(tmp_path: Path) -> None:
    calls: list[str] = []
    rt = runtime_module.AnalyzerRuntime(
        load_artifacts=lambda: calls.append("artifacts") or af.real_artifacts(),  # type: ignore[func-returns-value]
        load_analyzer=lambda: calls.append("models") or af.FakeAnalyzer(),  # type: ignore[func-returns-value]
    )
    server_module.create_app(settings=af.settings(tmp_path), runtime=rt)
    assert calls == []
    assert rt.status().status == "loading"
    assert not (tmp_path / "history").exists()


def test_importing_the_server_loads_no_model_or_cuda() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from secondlook.app import server, runtime, settings;"
        "s = settings.AppSettings.from_environment();"
        "rt = runtime.AnalyzerRuntime(load_artifacts=runtime.production_artifact_loader("
        "s.project_root), load_analyzer=runtime.production_analyzer_loader(s.model_cache));"
        "server.create_app(settings=s, runtime=rt);"
        "import torch;"
        "assert 'transformers' not in sys.modules, 'transformers imported';"
        "assert not torch.cuda.is_initialized(), 'CUDA initialized'"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=af.ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("artifacts_fail", "analyzer_error", "reason", "components"),
    [
        (True, None, "risk_artifacts_invalid", ("unavailable", "unavailable")),
        (
            False,
            LoadFailure("models_not_cached", "x"),
            "models_not_cached",
            ("ready", "unavailable"),
        ),
        (
            False,
            LoadFailure("frozen_config_mismatch", "x"),
            "frozen_config_mismatch",
            ("ready", "unavailable"),
        ),
        (False, OSError("C:\\models\\secret"), "model_load_failed", ("ready", "unavailable")),
    ],
)
def test_unavailable_reasons(
    tmp_path: Path,
    artifacts_fail: bool,
    analyzer_error: BaseException | None,
    reason: str,
    components: tuple[str, str],
) -> None:
    loaded: list[str] = []

    def load_artifacts() -> lr.RiskArtifacts:
        if artifacts_fail:
            raise lr.LiveRiskError("the combiner file differs from the frozen D39 file")
        return af.real_artifacts()

    def load_analyzer() -> af.FakeAnalyzer:
        loaded.append("models")
        assert analyzer_error is not None
        raise analyzer_error

    rt = runtime_module.AnalyzerRuntime(load_artifacts=load_artifacts, load_analyzer=load_analyzer)
    with af.client(tmp_path, runtime=rt) as (client, _):
        response = client.get("/v1/ready")
        body = response.json()
        assert response.status_code == 503
        assert (body["status"], body["reason_code"]) == ("unavailable", reason)
        assert (body["components"]["risk_artifacts"], body["components"]["models"]) == components
        assert body["message"] == runtime_module.MESSAGES[reason]
        assert "secret" not in response.text
        assert error_code(post(client, {"question": Q})) == "not_ready"
        assert client.get("/v1/health").status_code == 200
    assert loaded == ([] if artifacts_fail else ["models"])


def test_production_loader_refuses_a_missing_model_cache(tmp_path: Path) -> None:
    load = runtime_module.production_analyzer_loader(tmp_path / "empty_cache")
    with pytest.raises(LoadFailure) as raised:
        load()
    assert raised.value.reason_code == "models_not_cached"


def test_production_loader_loads_from_the_hub_folder_of_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine loaders take the hub folder, as the experiment runners pass it (D45)."""
    from secondlook.analysis import SecondLookAnalyzer
    from secondlook.datasets.partitions import frozen_experiment_config

    frozen = frozen_experiment_config()
    for section in ("primary_generation", "nli"):
        model = frozen[section]["model_id"].replace("/", "--")
        (tmp_path / "hub" / f"models--{model}" / "snapshots" / frozen[section]["revision"]).mkdir(
            parents=True
        )
    seen: list[Path] = []

    def fake_load(config: object, cache_dir: Path) -> str:
        seen.append(Path(cache_dir))
        return "analyzer"

    monkeypatch.setattr(SecondLookAnalyzer, "load", staticmethod(fake_load))
    loaded: object = runtime_module.production_analyzer_loader(tmp_path)()
    assert loaded == "analyzer"
    assert seen == [tmp_path / "hub"]


def test_production_loader_refuses_a_changed_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from secondlook import partition_evaluation as pe

    monkeypatch.setattr(pe, "frozen_config_mismatches", lambda frozen, live: ["sampling.seed"])
    with pytest.raises(LoadFailure) as raised:
        runtime_module.production_analyzer_loader(tmp_path)()
    assert raised.value.reason_code == "frozen_config_mismatch"


# --- about and wording ------------------------------------------------------------------------


def test_about_is_static_versioned_and_valid(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        body = client.get("/v1/about").json()
    about = About.model_validate(body)
    assert body == about_module.about()
    assert about.risk_artifacts.model_dump() == af.real_artifacts().identity()
    assert [s.ui_label for s in about.states] == [sp.UI_LABELS[s] for s in sp.STATES]
    assert about.max_question_length == 500 and about.history_retention_limit == 200
    assert about.experiment.primary_generation.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert about.honesty.token_caption == (
        "Local uncertainty indicator—not a calibrated sentence correctness probability."
    )


def test_evaluation_context_matches_the_d43_report() -> None:
    report = (af.ROOT / "docs" / "FINAL_TEST_RESULTS.md").read_bytes()
    assert hashlib.sha256(report).hexdigest() == about_module.FINAL_TEST_REPORT_SHA256
    text = report.decode("utf-8")
    context = about_module.evaluation_context()
    assert f"{context['records']:,} records" in text or str(context["records"]) in text
    for state, row in context["states"].items():
        low, high = row["error_rate_ci95"]
        pattern = (
            rf"\| {state}: {re.escape(sp.UI_LABELS[state])} \| {row['records']} \| [0-9.]+ \| "
            rf"{row['correct']} \| {row['incorrect']} \| {row['ambiguous']} \| 0 \| \d+ \| "
            rf"{row['observed_error_rate']:.4f} \| \[{low:.4f}, {high:.4f}\] \|"
        )
        assert re.search(pattern, text), state
        if row["bound"] is not None:
            side = "upper" if state == sp.CONSISTENT else "lower"
            assert f"{side} {row['bound']:.4f}" in text
            target = "<= 0.25" if state == sp.CONSISTENT else ">= 0.9"
            assert (
                f"- {state}: one-sided {side} bound (alpha 0.025) {target}: "
                f"bound {row['bound']:.4f}, **met**"
            ) in text
    assert sum(r["records"] for r in context["states"].values()) == context["records"]
    determinate = sum(r["correct"] + r["incorrect"] for r in context["states"].values())
    assert determinate == context["determinate"]


def test_observations_are_generated_from_the_counts() -> None:
    states = about_module.evaluation_context()["states"]
    assert states[sp.CONSISTENT]["observation"] == (
        "About 18% of labelled answers in this group (227 of 1,240) were labelled incorrect."
    )
    assert states[sp.UNCERTAIN]["observation"] == (
        "About 56% of labelled answers in this group (1,849 of 3,328) were labelled incorrect. "
        "This is an observation, not a promise."
    )
    assert states[sp.HIGH_RISK]["observation"] == (
        "About 9% of labelled answers in this group (592 of 6,440) were labelled correct."
    )
    # D53: the provenance is served once, as the source, never repeated inside an observation.
    assert "TriviaQA final test" in about_module.evaluation_context()["source"]
    for state in states.values():
        assert not re.search(r"final test|TriviaQA test", state["observation"], re.IGNORECASE)


def served_strings() -> list[str]:
    strings: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            strings.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(about_module.about())
    strings += list(server_module.MESSAGES.values()) + list(runtime_module.MESSAGES.values())
    strings += [about_module.RISK_FAILURE_MESSAGE, *sp.UI_LABELS.values()]
    return strings


PROHIBITED = re.compile(
    r"\bverified\b|\btrue\b|\bfalse\b|\bsafe\b|fact[- ]?check|hallucinat|guarantee"
    r"|confidence that|alternative facts|\bproven\b",
    re.IGNORECASE,
)


def test_no_served_string_claims_truth_or_safety() -> None:
    offenders = [s for s in served_strings() if PROHIBITED.search(s)]
    assert offenders == []


def test_served_wording_is_frozen_in_ui_behaviour() -> None:
    doc = (af.ROOT / "docs" / "UI_BEHAVIOUR.md").read_text(encoding="utf-8")
    about = about_module.about()
    honesty = about["honesty"]
    frozen = [
        honesty["tagline"],
        honesty["risk_label"],
        honesty["risk_help"],
        honesty["token_caption"],
        honesty["alternatives_label"],
        honesty["agreement_note"],
        *honesty["limitations"],
        *(s["description"] for s in about["states"]),
        *(s["observation"] for s in about["evaluation_context"]["states"].values()),
        about_module.RISK_FAILURE_MESSAGE,
        runtime_module.MESSAGES[None],
        server_module.MESSAGES["analyzer_busy"],
        server_module.MESSAGES["history_unavailable"],
    ]
    missing = [s for s in frozen if f'"{s}"' not in doc]
    assert missing == []


# --- analysis ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pieces", "samples", "state", "relationship"),
    [
        (af.CONFIDENT, af.AGREE, "consistent", "in_largest_cluster"),
        (af.CONFIDENT, af.SPLIT, "uncertain", "in_largest_cluster"),
        (af.DOUBTFUL, af.AGREE, "high_risk", "no_equivalent_sample"),
    ],
)
def test_assessed_states(
    tmp_path: Path, pieces: Any, samples: Any, state: str, relationship: str
) -> None:
    inner = af.analyzer(pieces, samples)
    with af.client(tmp_path, af.FakeAnalyzer(inner)) as (client, rt):
        response = post(client, {"question": Q})
        assert rt.status().busy is False
    assert response.status_code == 200
    result = AppResult.model_validate(response.json())
    expected = lr.score_analysis(af.real_artifacts(), inner.analyze(Q).to_dict())
    assert expected is not None
    assert result.state.risk_state == state == expected.risk_state
    assert result.state.ui_label == sp.UI_LABELS[state]
    assert result.risk is not None
    assert result.risk.z == expected.z
    assert result.risk.estimated_risk_of_incorrect_answer == expected.probability
    assert result.analysis_status == "complete" and result.assessment.assessed
    assert (result.saved, result.record_id) == (False, None)
    assert result.question == Q and result.answer is not None and result.samples is not None
    assert result.semantic is not None
    assert result.semantic.primary_relationship.primary_relationship == relationship
    assert result.versions.risk_artifacts.model_dump() == af.real_artifacts().identity()


def test_curated_result_omits_internal_detail(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        text = post(client, {"question": Q}).text
    body = json.loads(text)
    assert set(body) == set(AppResult.model_fields)
    for internal in ("prompt_token_ids", "prompt_text", "token_ids", "os_release", "pairs"):
        assert f'"{internal}"' not in text
    assert "execution_fingerprint" not in text


def test_tokens_spans_alternatives_and_missing_offsets(tmp_path: Path) -> None:
    with af.client(tmp_path, af.FakeAnalyzer(af.analyzer(af.DOUBTFUL))) as (client, _):
        answer = post(client, {"question": Q}).json()["answer"]
    assert answer["text"] == "Venus maybe"
    spans = [(t["char_start"], t["char_end"]) for t in answer["tokens"]]
    assert spans == [(0, 2), (2, 3), (3, 5), (5, 11), (None, None)]
    assert answer["tokens"][-1]["is_special_token"] is True
    assert answer["tokens"][0]["top_alternatives"][1]["token_text"] == "alt"
    assert answer["is_truncated"] is False
    with af.client(tmp_path, af.FakeAnalyzer(af.analyzer(offsets=False))) as (client, _):
        answer = post(client, {"question": Q}).json()["answer"]
    assert answer["character_offsets_available"] is False
    assert answer["character_offsets_unavailable_reason"] == "reencoded_ids_mismatch"
    assert all(t["char_start"] is None for t in answer["tokens"])


@pytest.mark.parametrize(
    ("build", "reason", "stage"),
    [
        (
            {"primary": GenerationError("C:\\leak")},
            "primary_generation_failed",
            "primary_generation",
        ),
        ({"samples": RuntimeError("boom")}, "sampling_failed", "sampling"),
    ],
)
def test_pipeline_failure_is_cant_tell(
    tmp_path: Path, build: dict[str, Any], reason: str, stage: str
) -> None:
    with af.client(tmp_path, af.FakeAnalyzer(af.analyzer(**build))) as (client, rt):
        response = post(client, {"question": Q})
        assert rt.status().busy is False
    assert response.status_code == 200
    result = AppResult.model_validate(response.json())
    assert result.analysis_status == "cant_tell"
    assert result.state.risk_state == "not_assessed" and result.state.ui_label == "Can't tell"
    assert result.risk is None and result.semantic is None
    assert (result.assessment.not_assessed_reason, result.assessment.reason_code) == (
        "pipeline_failure",
        reason,
    )
    assert result.assessment.failed_stage == stage
    assert "leak" not in response.text


def test_risk_failure_keeps_the_engine_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any) -> Any:
        raise lr.LiveRiskError("dominant_cluster_share differs from the cluster sizes")

    monkeypatch.setattr(lr, "score_analysis", fail)
    with af.client(tmp_path) as (client, rt):
        response = post(client, {"question": Q, "save": True})
        assert rt.status().busy is False
        replay = client.get(f"/v1/history/{response.json()['record_id']}").json()
    result = AppResult.model_validate(response.json())
    assert result.analysis_status == "complete"
    assert result.state.risk_state == "not_assessed" and result.risk is None
    assert (result.assessment.not_assessed_reason, result.assessment.reason_code) == (
        "risk_failure",
        "risk_failure",
    )
    assert result.answer is not None and result.semantic is not None
    assert replay == response.json()


def test_engine_bug_is_internal_error_and_releases_the_lock(tmp_path: Path) -> None:
    fake = af.FakeAnalyzer()
    fake.bug = af.engine_bug()
    with af.client(tmp_path, fake) as (client, rt):
        response = post(client, {"question": Q})
        assert response.status_code == 500
        assert error_code(response) == "internal_error"
        assert "secret" not in response.text and "Traceback" not in response.text
        for name, value in server_module.SECURITY_HEADERS:
            assert response.headers[name.decode()] == value.decode()
        assert rt.status().busy is False
        fake.bug = None
        assert post(client, {"question": Q}).status_code == 200


def test_second_request_while_busy_gets_409(tmp_path: Path) -> None:
    fake = af.FakeAnalyzer(block=True)
    with af.client(tmp_path, fake) as (client, rt):
        first: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: first.update(r=post(client, {"question": Q})))
        thread.start()
        assert fake.entered.wait(10)
        busy = post(client, {"question": Q})
        assert busy.status_code == 409 and error_code(busy) == "analyzer_busy"
        ready = client.get("/v1/ready").json()
        assert ready["busy"] is True and ready["status"] == "ready"
        assert client.get("/v1/history").status_code == 200  # history lock is independent
        fake.release.set()
        thread.join(30)
        assert first["r"].status_code == 200
        assert rt.status().busy is False
        assert post(client, {"question": Q}).status_code == 200
    assert len(fake.calls) == 2


def test_shutdown_waits_for_a_running_analysis(tmp_path: Path) -> None:
    fake = af.FakeAnalyzer(block=True)
    rt = af.runtime(fake)
    rt.start()
    assert rt.wait_until_settled(30)
    done: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: done.update(outcome=rt.analyze(Q)))
    thread.start()
    assert fake.entered.wait(10)
    assert rt.close(timeout=0.2) is False
    fake.release.set()
    thread.join(30)
    assert done["outcome"].risk is not None
    assert rt.close(timeout=5) is True
    with pytest.raises(runtime_module.NotReady):
        rt.analyze(Q)


# --- request validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"question": ""}, "question_empty"),
        ({"question": "   \u3000 "}, "question_empty"),
        ({"question": "x" * 501}, "question_too_long"),
        ({"question": "Who?\x00"}, "question_invalid_characters"),
        ({"question": "Line one\nline two"}, "question_invalid_characters"),
        ({"question": 42}, "invalid_request"),
        ({"question": Q, "save": "true"}, "invalid_request"),
        ({"question": Q, "extra": 1}, "invalid_request"),
        ({}, "invalid_request"),
        ([Q], "invalid_request"),
    ],
)
def test_question_and_body_validation(tmp_path: Path, body: Any, code: str) -> None:
    fake = af.FakeAnalyzer()
    with af.client(tmp_path, fake) as (client, _):
        response = post(client, body)
    assert response.status_code == 422 and error_code(response) == code
    assert fake.calls == []


def test_boundary_question_length_and_exact_text(tmp_path: Path) -> None:
    fake = af.FakeAnalyzer()
    question = " " + "é" * 498 + "?"
    with af.client(tmp_path, fake) as (client, _):
        response = post(client, {"question": question})
    assert response.status_code == 200
    assert fake.calls == [question] and response.json()["question"] == question


def test_lone_surrogate_and_invalid_json(tmp_path: Path) -> None:
    fake = af.FakeAnalyzer()
    with af.client(tmp_path, fake) as (client, _):
        surrogate = client.post("/v1/analyze", content=b'{"question": "\\ud800?"}', headers=JSON)
        broken = client.post("/v1/analyze", content=b'{"question": ', headers=JSON)
    assert surrogate.status_code == 422
    assert error_code(surrogate) == "question_invalid_characters"
    assert broken.status_code == 400 and error_code(broken) == "invalid_json"
    assert fake.calls == []


@pytest.mark.parametrize(
    ("headers", "content", "status", "code"),
    [
        ({}, b'{"question": "x"}', 415, "unsupported_media_type"),
        ({"Content-Type": "text/plain"}, b'{"question": "x"}', 415, "unsupported_media_type"),
        (
            {"Content-Type": "application/x-www-form-urlencoded"},
            b"question=x",
            415,
            "unsupported_media_type",
        ),
        (JSON, b'{"question": "' + b"x" * 20_000 + b'"}', 413, "request_too_large"),
    ],
)
def test_post_content_rules(
    tmp_path: Path, headers: dict[str, str], content: bytes, status: int, code: str
) -> None:
    fake = af.FakeAnalyzer()
    with af.client(tmp_path, fake) as (client, _):
        response = client.post("/v1/analyze", content=content, headers=headers)
    assert response.status_code == status and error_code(response) == code
    assert fake.calls == []


def test_charset_parameter_is_accepted_and_length_is_required(tmp_path: Path) -> None:
    def chunks() -> Iterator[bytes]:
        yield json.dumps({"question": Q}).encode()

    with af.client(tmp_path) as (client, _):
        ok = client.post(
            "/v1/analyze",
            content=json.dumps({"question": Q}),
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
        chunked = client.post("/v1/analyze", content=chunks(), headers=JSON)
    assert ok.status_code == 200
    assert chunked.status_code == 411 and error_code(chunked) == "length_required"


# --- local web protections --------------------------------------------------------------------


@pytest.mark.parametrize(
    "host", ["evil.example", "127.0.0.1.evil.example", "192.168.1.5:8765", "[::1]:8765", ""]
)
def test_untrusted_host_is_refused(tmp_path: Path, host: str) -> None:
    fake = af.FakeAnalyzer()
    with af.client(tmp_path, fake) as (client, _):
        for response in (
            client.get("/v1/health", headers={"Host": host}),
            client.post(
                "/v1/analyze", content=json.dumps({"question": Q}), headers={**JSON, "Host": host}
            ),
        ):
            assert response.status_code == 400 and error_code(response) == "invalid_host"
    assert fake.calls == []


@pytest.mark.parametrize("host", ["localhost:8765", "LOCALHOST", "127.0.0.1"])
def test_trusted_hosts(tmp_path: Path, host: str) -> None:
    with af.client(tmp_path) as (client, _):
        assert client.get("/v1/health", headers={"Host": host}).status_code == 200


def test_no_cors_and_preflight_is_not_answered(tmp_path: Path) -> None:
    origin = {"Origin": "https://evil.example"}
    with af.client(tmp_path) as (client, _):
        responses = [
            client.options(
                "/v1/analyze",
                headers={**origin, "Access-Control-Request-Method": "POST"},
            ),
            client.get("/v1/about", headers=origin),
            client.post(
                "/v1/analyze", content=json.dumps({"question": Q}), headers={**JSON, **origin}
            ),
        ]
    assert responses[0].status_code == 405
    for response in responses:
        assert not any(k.lower().startswith("access-control-") for k in response.headers)


def test_security_headers_on_every_response(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        responses = [
            client.get("/v1/health"),
            client.get("/v1/ready"),
            client.get("/v1/nowhere"),
            client.get("/v1/health", headers={"Host": "evil.example"}),
            client.post("/v1/analyze", content=b"x"),
            client.get("/v1/openapi.json"),
            client.delete("/v1/history"),
        ]
    for response in responses:
        headers = response.headers
        assert headers["content-security-policy"] == server_module.CONTENT_SECURITY_POLICY
        assert "default-src 'self'" in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["referrer-policy"] == "no-referrer"
        assert headers["x-frame-options"] == "DENY"
        assert headers["cache-control"] == "no-store"
        assert "server" not in headers


def test_unknown_routes_methods_and_cdn_docs(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        assert error_code(client.get("/v1/nowhere")) == "not_found"
        assert error_code(client.get("/docs")) == "not_found"
        assert error_code(client.get("/redoc")) == "not_found"
        wrong = client.put("/v1/health")
        assert wrong.status_code == 405 and error_code(wrong) == "method_not_allowed"


def test_fastapi_telemetry_is_off_and_no_sdk_is_installed() -> None:
    import importlib.util

    assert server_module.TELEMETRY_OFF == {
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
        "auto_configure": False,
    }
    for module in ("opentelemetry.sdk", "opentelemetry.exporter"):
        assert importlib.util.find_spec(module.split(".")[0]) is not None
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError:
            spec = None
        assert spec is None, module


# --- history ----------------------------------------------------------------------------------


def test_saving_is_opt_in(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        post(client, {"question": Q})
        post(client, {"question": Q, "save": False})
        assert client.get("/v1/history").json()["records"] == []


def test_save_list_replay_and_delete(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        first = post(client, {"question": Q, "save": True}).json()
        second = post(client, {"question": Q, "save": True}).json()
        assert first["saved"] is True and re.fullmatch(r"[0-9a-f]{32}", first["record_id"])
        assert first["record_id"] != second["record_id"]
        assert first["analysis_id"] == second["analysis_id"]
        listing = HistoryList.model_validate(client.get("/v1/history").json())
        assert [r.record_id for r in listing.records] == [second["record_id"], first["record_id"]]
        summary = listing.records[0]
        assert summary.question == Q and summary.answer_text == "Mercury"
        assert summary.risk_state == "consistent"
        assert (
            summary.estimated_risk_of_incorrect_answer
            == (second["risk"]["estimated_risk_of_incorrect_answer"])
        )
        assert set(client.get("/v1/history").json()["records"][0]) == set(
            HistoryList.model_fields["records"].annotation.__args__[0].model_fields  # type: ignore[union-attr]
        )
        assert client.get(f"/v1/history/{first['record_id']}").json() == first
        assert client.delete(f"/v1/history/{first['record_id']}").status_code == 204
        assert error_code(client.get(f"/v1/history/{first['record_id']}")) == "not_found"
        assert error_code(client.delete(f"/v1/history/{first['record_id']}")) == "not_found"
        confirm = client.delete("/v1/history")
        assert confirm.status_code == 400 and error_code(confirm) == "confirmation_required"
        wrong = client.delete("/v1/history?confirm=yes")
        assert error_code(wrong) == "confirmation_required"
        assert client.delete("/v1/history?confirm=delete-all").json() == {"deleted": 1}
        assert client.get("/v1/history").json()["records"] == []


def test_history_retention_limit(tmp_path: Path) -> None:
    with af.client(tmp_path, history_limit=3) as (client, _):
        ids = [post(client, {"question": Q, "save": True}).json()["record_id"] for _ in range(5)]
        listing = client.get("/v1/history?limit=3").json()
        assert listing["retention_limit"] == 3
        assert [r["record_id"] for r in listing["records"]] == ids[:1:-1]
        assert error_code(client.get("/v1/history?limit=4")) == "invalid_request"


@pytest.mark.parametrize("query", ["limit=0", "limit=201", "limit=abc", "limit=1.5"])
def test_history_limit_validation(tmp_path: Path, query: str) -> None:
    with af.client(tmp_path) as (client, _):
        response = client.get(f"/v1/history?{query}")
    assert response.status_code == 422 and error_code(response) == "invalid_request"


@pytest.mark.parametrize("record_id", ["abc", "A" * 32, "g" * 32, "0" * 31, "0" * 33])
def test_record_id_validation(tmp_path: Path, record_id: str) -> None:
    with af.client(tmp_path) as (client, _):
        for response in (
            client.get(f"/v1/history/{record_id}"),
            client.delete(f"/v1/history/{record_id}"),
        ):
            assert response.status_code == 422 and error_code(response) == "invalid_record_id"


def test_history_unavailable(tmp_path: Path) -> None:
    def broken() -> AppHistoryStore:
        raise AppStoreError("the existing database is not a SecondLook history store")

    fake = af.FakeAnalyzer()
    with af.client(tmp_path, fake, open_store=broken) as (client, _):
        assert client.get("/v1/ready").json()["components"]["history"] == "unavailable"
        assert client.get("/v1/ready").status_code == 200
        assert error_code(client.get("/v1/history")) == "history_unavailable"
        saving = post(client, {"question": Q, "save": True})
        assert saving.status_code == 503 and error_code(saving) == "history_unavailable"
        assert fake.calls == []
        assert post(client, {"question": Q}).status_code == 200


def test_history_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: AppHistoryStore, result: Any) -> None:
        raise AppStoreError("the result could not be saved: IOException")

    monkeypatch.setattr(AppHistoryStore, "save", fail)
    with af.client(tmp_path) as (client, rt):
        response = post(client, {"question": Q, "save": True})
        assert rt.status().busy is False
    assert response.status_code == 500 and error_code(response) == "history_write_failed"


def test_corrupt_history_row_is_an_internal_error(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        record_id = post(client, {"question": Q, "save": True}).json()["record_id"]
    connection = duckdb.connect(str(tmp_path / "history" / "app.duckdb"))
    connection.execute("UPDATE app_history SET result_sha256 = ?", ["0" * 64])
    connection.close()
    with af.client(tmp_path) as (client, _):
        assert error_code(client.get(f"/v1/history/{record_id}")) == "internal_error"
        assert error_code(client.get("/v1/history")) == "internal_error"


# --- no paths, no experiment stores, engine independence -----------------------------------------


def test_no_local_path_in_any_response(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        record_id = post(client, {"question": Q, "save": True}).json()["record_id"]
        texts = [
            client.get("/v1/health").text,
            client.get("/v1/ready").text,
            client.get("/v1/about").text,
            post(client, {"question": Q, "save": True}).text,
            client.get("/v1/history").text,
            client.get(f"/v1/history/{record_id}").text,
            client.get("/v1/openapi.json").text,
            client.get("/v1/nowhere").text,
        ]
    needles = [
        str(af.ROOT),
        str(af.ROOT).replace("\\", "/"),
        str(tmp_path),
        "hf_cache",
        ".duckdb",
        "artifacts/",
        "data/combiners",
        ":\\\\",
    ]
    for text in texts:
        for needle in needles:
            assert needle.lower() not in text.lower(), needle


def test_only_the_app_database_is_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    real_connect = duckdb.connect

    def recording(database: str = ":memory:", *args: Any, **kwargs: Any) -> Any:
        opened.append(str(Path(database).resolve()))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", recording)
    with af.client(tmp_path) as (client, _):
        record_id = post(client, {"question": Q, "save": True}).json()["record_id"]
        client.get("/v1/history")
        client.get(f"/v1/history/{record_id}")
        client.delete("/v1/history?confirm=delete-all")
    assert opened and set(opened) == {str((tmp_path / "history" / "app.duckdb").resolve())}


def test_engine_modules_import_no_web_framework() -> None:
    pattern = re.compile(r"^\s*(from|import)\s+(fastapi|starlette|uvicorn|pydantic|httpx)\b", re.M)
    engine = [
        p
        for p in (af.ROOT / "src" / "secondlook").rglob("*.py")
        if "app" not in p.relative_to(af.ROOT / "src" / "secondlook").parts
    ]
    assert engine
    assert [p.name for p in engine if pattern.search(p.read_text(encoding="utf-8"))] == []
    app_files = list((af.ROOT / "src" / "secondlook" / "app").glob("*.py"))
    web = [
        p.name
        for p in app_files
        if re.search(
            r"^\s*(from|import)\s+(fastapi|starlette)\b", p.read_text(encoding="utf-8"), re.M
        )
    ]
    assert web == ["server.py"]


# --- contract -----------------------------------------------------------------------------------


def openapi_document(tmp_path: Path) -> dict[str, Any]:
    with af.client(tmp_path) as (client, _):
        document: dict[str, Any] = client.get("/v1/openapi.json").json()
    return document


def test_routes_match_the_contract(tmp_path: Path) -> None:
    paths = openapi_document(tmp_path)["paths"]
    assert {(path, method) for path, item in paths.items() for method in item} == {
        ("/v1/health", "get"),
        ("/v1/ready", "get"),
        ("/v1/about", "get"),
        ("/v1/analyze", "post"),
        ("/v1/history", "get"),
        ("/v1/history", "delete"),
        ("/v1/history/{record_id}", "get"),
        ("/v1/history/{record_id}", "delete"),
    }
    contract = (af.ROOT / "docs" / "API_CONTRACT.md").read_text(encoding="utf-8")
    for code in server_module.MESSAGES:
        assert f"`{code}`" in contract, code


def test_openapi_snapshot(tmp_path: Path) -> None:
    """The generated schema is frozen; regenerate the fixture only with a new decision."""
    document = openapi_document(tmp_path)
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert document == expected


def test_timings_are_reported(tmp_path: Path) -> None:
    with af.client(tmp_path) as (client, _):
        started = time.perf_counter()
        timings = post(client, {"question": Q}).json()["timings"]
        assert time.perf_counter() - started < 30
    assert set(timings) == {
        "primary_generation_seconds",
        "sampling_seconds",
        "nli_seconds",
        "clustering_seconds",
        "total_seconds",
    }
    assert all(isinstance(v, float) for v in timings.values())
