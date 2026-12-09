"""The local HTTP API (``docs/API_CONTRACT.md``). The only module that imports FastAPI.

Route handlers validate input, call the runtime, the result builder and the history store, and
map known failures to stable error codes. They contain no scientific calculation: risk comes
from ``secondlook.live_risk`` through the runtime.

Outside ``/v1`` the same origin serves the built frontend (``frontend/dist``) as plain files,
behind the same trusted-host check and security headers. ``/v1`` is never served from disk.
"""

from __future__ import annotations

import logging
import re
import unicodedata
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.telemetry import TelemetryConfig
from starlette.exceptions import HTTPException as StarletteHTTPException

from secondlook.app import APP_VERSION
from secondlook.app import about as about_module
from secondlook.app.result import build_app_result, utc_timestamp
from secondlook.app.runtime import AnalyzerBusy, AnalyzerRuntime, NotReady
from secondlook.app.schemas import (
    About,
    AnalyzeRequest,
    AppResult,
    DeleteAll,
    ErrorResponse,
    Health,
    HistoryList,
    HistorySummary,
    Ready,
)
from secondlook.app.settings import AppSettings
from secondlook.app.store import AppHistoryStore, AppStoreError

LOGGER = logging.getLogger("secondlook.app")

MAX_BODY_BYTES: Final = 16_384
DEFAULT_HISTORY_PAGE: Final = 50
SHUTDOWN_WAIT_SECONDS: Final = 120.0
CONTENT_SECURITY_POLICY: Final = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS: Final = (
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode("ascii")),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    (b"cache-control", b"no-store"),
)
_DROPPED_HEADERS: Final = frozenset({b"server"} | {name for name, _ in SECURITY_HEADERS})
_TRUSTED_HOST: Final = re.compile(r"(127\.0\.0\.1|localhost)(:\d{1,5})?", re.IGNORECASE)
_JSON_TYPE: Final = re.compile(r"application/json\s*(;\s*charset\s*=\s*\"?utf-8\"?\s*)?", re.I)
_RECORD_ID: Final = re.compile(r"[0-9a-f]{32}")
DELETE_ALL_CONFIRMATION: Final = "delete-all"
# Every telemetry option of FastAPI's native OpenTelemetry support, off.
TELEMETRY_OFF: Final[TelemetryConfig] = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}

MESSAGES: Final = {
    "invalid_json": "The request body is not valid JSON.",
    "invalid_host": "This server only answers requests addressed to 127.0.0.1 or localhost.",
    "confirmation_required": "Deleting all saved results needs confirm=delete-all.",
    "not_found": "Nothing was found here.",
    "method_not_allowed": "This method is not allowed here.",
    "analyzer_busy": "Another analysis is running. Try again when it finishes.",
    "length_required": "The request must state its Content-Length.",
    "request_too_large": f"The request body is larger than {MAX_BODY_BYTES} bytes.",
    "unsupported_media_type": "The request body must be application/json.",
    "invalid_request": "The request does not match the API schema.",
    "question_empty": "The question is empty.",
    "question_too_long": (
        f"The question is longer than {about_module.MAX_QUESTION_LENGTH} characters."
    ),
    "question_invalid_characters": "The question contains control or invalid characters.",
    "invalid_record_id": "The record ID must be 32 lowercase hexadecimal characters.",
    "internal_error": "An unexpected error occurred. Details are in the local server log.",
    "history_write_failed": "The analysis ran, but saving it to local history failed.",
    "not_ready": "The models are not ready. Check /v1/ready.",
    "history_unavailable": "Local history is unavailable. You can still analyze without saving.",
    "frontend_not_built": (
        "The SecondLook page has not been built, so only the API is available. Build it with "
        "npm run build in the frontend folder, or start SecondLook with "
        "scripts/start_secondlook.ps1."
    ),
}
# Static frontend files are served only with these types (``nosniff`` is always set).
FRONTEND_TYPES: Final = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".woff2": "font/woff2",
}


class ApiError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def error_response(status: int, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": MESSAGES[code]}}
    )


def check_question(question: str) -> None:
    """The contract's question rules. The question itself is never altered."""
    if any(unicodedata.category(ch) in ("Cc", "Cs") for ch in question):
        raise ApiError(422, "question_invalid_characters")
    if not question.strip():
        raise ApiError(422, "question_empty")
    if len(question) > about_module.MAX_QUESTION_LENGTH:
        raise ApiError(422, "question_too_long")


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorResponse} for code in codes}


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class LocalOnlyMiddleware:
    """Trusted host, JSON-only bounded POST bodies and security headers on every response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def send_secured(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                kept = message.get("headers", [])
                headers = [(k, v) for k, v in kept if k.lower() not in _DROPPED_HEADERS]
                message = {**message, "headers": [*headers, *SECURITY_HEADERS]}
            await send(message)

        headers: dict[bytes, list[bytes]] = {}
        for name, value in scope.get("headers", []):
            headers.setdefault(name.lower(), []).append(value)
        hosts = headers.get(b"host", [])
        if len(hosts) != 1 or not _TRUSTED_HOST.fullmatch(hosts[0].decode("latin-1").strip()):
            await error_response(400, "invalid_host")(scope, receive, send_secured)
            return
        if scope.get("method") == "POST":
            code = None
            types = headers.get(b"content-type", [])
            lengths = headers.get(b"content-length", [])
            if len(types) != 1 or not _JSON_TYPE.fullmatch(types[0].decode("latin-1").strip()):
                code, status = "unsupported_media_type", 415
            elif len(lengths) != 1 or not lengths[0].strip().isdigit():
                code, status = "length_required", 411
            elif int(lengths[0]) > MAX_BODY_BYTES:
                code, status = "request_too_large", 413
            if code is not None:
                await error_response(status, code)(scope, receive, send_secured)
                return
        try:
            await self.app(scope, receive, send_secured)
        except Exception as exc:
            # Starlette sends unhandled-exception responses from its outermost middleware, which
            # would bypass the security headers; answer here instead, with no detail.
            if started:
                raise
            LOGGER.error("internal error: %s", type(exc).__name__)
            await error_response(500, "internal_error")(scope, receive, send_secured)


def is_api_path(path: str) -> bool:
    return path == "/v1" or path.startswith("/v1/")


def frontend_index(dist: Path | None) -> Path | None:
    """The built page, or None when there is no build (API-only mode)."""
    if dist is None:
        return None
    index = dist / "index.html"
    return index if index.is_file() else None


class FrontendFiles:
    """Serves the built frontend for GET and HEAD outside ``/v1``: ``/`` is ``index.html`` and
    every other path is an exact file under the build directory with a known type. There is no
    fallback page, so an unknown path is a JSON 404 and nothing under ``/v1`` ever reaches here.
    With no build directory configured, every request passes straight to the API."""

    def __init__(self, app: ASGIApp, dist: Path | None) -> None:
        self.app = app
        self.dist = dist

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.dist is None or is_api_path(scope["path"]):
            await self.app(scope, receive, send)
            return
        method = scope["method"]
        if method not in ("GET", "HEAD"):
            await error_response(405, "method_not_allowed")(scope, receive, send)
            return
        path = "/index.html" if scope["path"] == "/" else scope["path"]
        target = await run_in_threadpool(self.resolve, path)
        if target is None:
            missing = path == "/index.html" and frontend_index(self.dist) is None
            await error_response(404, "frontend_not_built" if missing else "not_found")(
                scope, receive, send
            )
            return
        body = await run_in_threadpool(target.read_bytes)
        headers = {
            "content-type": FRONTEND_TYPES[target.suffix.lower()],
            "content-length": str(len(body)),
        }
        await Response(content=b"" if method == "HEAD" else body, headers=headers)(
            scope, receive, send
        )

    def resolve(self, path: str) -> Path | None:
        if self.dist is None:
            return None
        relative = path.lstrip("/")
        parts = relative.split("/")
        if not relative or any(
            part in ("", ".", "..") or part.startswith(".") or any(c in part for c in "\\:\x00")
            for part in parts
        ):
            return None
        if PurePosixPath(relative).suffix.lower() not in FRONTEND_TYPES:
            return None
        root = self.dist.resolve()
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            return None
        return candidate


@dataclass
class _History:
    store: AppHistoryStore | None = None


def _validate_stored(data: Any) -> dict[str, Any]:
    validated: dict[str, Any] = AppResult.model_validate(data).model_dump(mode="json")
    return validated


def default_store_opener(settings: AppSettings) -> Callable[[], AppHistoryStore]:
    def open_store() -> AppHistoryStore:
        return AppHistoryStore.open(
            settings.database_path,
            project_root=settings.project_root,
            validate=_validate_stored,
            retention_limit=settings.history_limit,
        )

    return open_store


def create_app(
    *,
    settings: AppSettings,
    runtime: AnalyzerRuntime,
    open_store: Callable[[], AppHistoryStore] | None = None,
) -> FastAPI:
    """The application. Nothing is loaded until its lifespan starts."""
    history = _History()
    opener = open_store or default_store_opener(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            history.store = opener()
        except (AppStoreError, OSError) as exc:
            LOGGER.error("local history is unavailable: %s", exc)
            history.store = None
        if settings.frontend_dist is not None and frontend_index(settings.frontend_dist) is None:
            LOGGER.warning(
                "no built frontend found; serving the API only. Build it with npm run build "
                "in the frontend folder, or use scripts/start_secondlook.ps1"
            )
        runtime.start()
        try:
            yield
        finally:
            finished = await run_in_threadpool(runtime.close, SHUTDOWN_WAIT_SECONDS)
            if not finished:
                LOGGER.warning("an analysis was still running at shutdown")
            if history.store is not None:
                history.store.close()
                history.store = None

    app = FastAPI(
        title="SecondLook local API",
        version=APP_VERSION,
        summary="Local uncertainty signal, not a truth detector.",
        docs_url=None,
        redoc_url=None,
        openapi_url="/v1/openapi.json",
        lifespan=lifespan,
        telemetry=TELEMETRY_OFF,
    )
    # Added first, so it runs inside LocalOnlyMiddleware: the host check and security headers
    # cover the static files too.
    app.add_middleware(FrontendFiles, dist=settings.frontend_dist)
    app.add_middleware(LocalOnlyMiddleware)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status, exc.code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        if any(error.get("type") == "json_invalid" for error in exc.errors()):
            return error_response(400, "invalid_json")
        return error_response(422, "invalid_request")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return error_response(404, "not_found")
        if exc.status_code == 405:
            return error_response(405, "method_not_allowed")
        LOGGER.error("unexpected HTTP error status %s", exc.status_code)
        return error_response(500, "internal_error")

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        LOGGER.error("internal error: %s", type(exc).__name__)
        return error_response(500, "internal_error")

    def store_or_unavailable() -> AppHistoryStore:
        if history.store is None:
            raise ApiError(503, "history_unavailable")
        return history.store

    def stored(call: Callable[[], Any]) -> Any:
        try:
            return call()
        except AppStoreError as exc:
            LOGGER.error("history store failure: %s", exc)
            raise ApiError(500, "internal_error") from exc

    @app.get("/v1/health", response_model=Health)
    def health() -> Health:
        return Health(status="alive", app_version=APP_VERSION)

    @app.get("/v1/ready", response_model=Ready, responses={503: {"model": Ready}})
    def ready() -> JSONResponse:
        status = runtime.status()
        body = Ready.model_validate(
            {
                "status": status.status,
                "busy": status.busy,
                "reason_code": status.reason_code,
                "message": status.message,
                "components": {
                    "risk_artifacts": status.risk_artifacts,
                    "models": status.models,
                    "history": "ready" if history.store is not None else "unavailable",
                },
            }
        )
        return JSONResponse(
            status_code=200 if status.status == "ready" else 503,
            content=body.model_dump(mode="json"),
        )

    @app.get("/v1/about", response_model=About)
    def about() -> About:
        return About.model_validate(about_module.about(settings.history_limit))

    @app.post(
        "/v1/analyze",
        response_model=AppResult,
        responses=_errors(400, 409, 411, 413, 415, 422, 500, 503),
    )
    def analyze(body: AnalyzeRequest) -> AppResult:
        check_question(body.question)
        store = store_or_unavailable() if body.save else None
        try:
            outcome = runtime.analyze(body.question)
        except NotReady as exc:
            raise ApiError(503, "not_ready") from exc
        except AnalyzerBusy as exc:
            raise ApiError(409, "analyzer_busy") from exc
        result = build_app_result(
            outcome.analysis,
            outcome.risk,
            risk_failed=outcome.risk_failed,
            artifacts=runtime.artifacts,
            record_id=uuid.uuid4().hex if store is not None else None,
            created_at=utc_timestamp(),
        )
        if store is not None:
            try:
                store.save(result.model_dump(mode="json"))
            except AppStoreError as exc:
                LOGGER.error("saving to history failed: %s", exc)
                raise ApiError(500, "history_write_failed") from exc
        return result

    @app.get("/v1/history", response_model=HistoryList, responses=_errors(422, 500, 503))
    def list_history(limit: int = DEFAULT_HISTORY_PAGE) -> HistoryList:
        store = store_or_unavailable()
        if not 1 <= limit <= store.retention_limit:
            raise ApiError(422, "invalid_request")
        records = []
        for data in stored(lambda: store.recent(limit)):
            risk, answer = data["risk"], data["answer"]
            records.append(
                HistorySummary(
                    record_id=data["record_id"],
                    created_at=data["created_at"],
                    question=data["question"],
                    answer_text=None if answer is None else answer["text"],
                    analysis_status=data["analysis_status"],
                    risk_state=data["state"]["risk_state"],
                    ui_label=data["state"]["ui_label"],
                    estimated_risk_of_incorrect_answer=(
                        None if risk is None else risk["estimated_risk_of_incorrect_answer"]
                    ),
                )
            )
        return HistoryList(
            schema_version="secondlook.app_history.v1",
            retention_limit=store.retention_limit,
            records=records,
        )

    def checked_record_id(record_id: str) -> str:
        if not _RECORD_ID.fullmatch(record_id):
            raise ApiError(422, "invalid_record_id")
        return record_id

    @app.get(
        "/v1/history/{record_id}", response_model=AppResult, responses=_errors(404, 422, 500, 503)
    )
    def get_history(record_id: str) -> AppResult:
        checked = checked_record_id(record_id)
        store = store_or_unavailable()
        data = stored(lambda: store.get(checked))
        if data is None:
            raise ApiError(404, "not_found")
        return AppResult.model_validate(data)

    @app.delete("/v1/history/{record_id}", status_code=204, responses=_errors(404, 422, 500, 503))
    def delete_history(record_id: str) -> Response:
        checked = checked_record_id(record_id)
        store = store_or_unavailable()
        if not stored(lambda: store.delete(checked)):
            raise ApiError(404, "not_found")
        return Response(status_code=204)

    @app.delete("/v1/history", response_model=DeleteAll, responses=_errors(400, 500, 503))
    def delete_all_history(confirm: str | None = None) -> DeleteAll:
        if confirm != DELETE_ALL_CONFIRMATION:
            raise ApiError(400, "confirmation_required")
        store = store_or_unavailable()
        return DeleteAll(deleted=stored(store.delete_all))

    return app
