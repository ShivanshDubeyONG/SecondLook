"""Model lifecycle and the single-analysis GPU lock (``docs/API_CONTRACT.md`` section 1).

Loading runs in one background thread started by :meth:`AnalyzerRuntime.start`, never on
import: first the frozen risk artifacts, then (only if those pass) the analyzer. Readiness
reports ``loading``, ``ready`` or ``unavailable`` with a stable reason code.

At most one analysis runs at a time. :meth:`AnalyzerRuntime.analyze` takes the lock without
waiting and raises :class:`AnalyzerBusy` if another analysis holds it; nothing is queued. There
is no timeout and no cancellation: a running generation is never abandoned while it continues on
the GPU. The lock is released after success and after any failure.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from secondlook import live_risk as lr

LOGGER = logging.getLogger("secondlook.app")

LOADING: Final = "loading"
READY: Final = "ready"
UNAVAILABLE: Final = "unavailable"

RISK_ARTIFACTS_INVALID: Final = "risk_artifacts_invalid"
FROZEN_CONFIG_MISMATCH: Final = "frozen_config_mismatch"
MODELS_NOT_CACHED: Final = "models_not_cached"
MODEL_LOAD_FAILED: Final = "model_load_failed"

MESSAGES: Final[Mapping[str | None, str]] = {
    None: "Models are loading. This can take a minute.",
    "ready": "Ready.",
    RISK_ARTIFACTS_INVALID: (
        "The frozen risk model failed its integrity check, so no analysis can run."
    ),
    FROZEN_CONFIG_MISMATCH: (
        "The analysis configuration differs from the frozen experiment configuration, so no "
        "analysis can run."
    ),
    MODELS_NOT_CACHED: (
        "The pinned models are not in the local model cache. Nothing is downloaded automatically."
    ),
    MODEL_LOAD_FAILED: "The models could not be loaded. See the local server log.",
}


class Analyzer(Protocol):
    """What the runtime needs from ``SecondLookAnalyzer``; tests pass synthetic fakes."""

    def analyze(self, question: str) -> Any: ...


class LoadFailure(Exception):
    """Loading failed for a known reason; ``reason_code`` is served by ``/v1/ready``."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code


class NotReady(Exception):
    pass


class AnalyzerBusy(Exception):
    pass


@dataclass(frozen=True, slots=True)
class RuntimeStatus:
    status: str
    busy: bool
    reason_code: str | None
    message: str
    risk_artifacts: str
    models: str


@dataclass(frozen=True, slots=True)
class AnalysisOutcome:
    """The engine's serialization and its live risk; ``risk_failed`` marks ``risk_failure``."""

    analysis: dict[str, Any]
    risk: lr.LiveRisk | None
    risk_failed: bool


class AnalyzerRuntime:
    def __init__(
        self,
        *,
        load_artifacts: Callable[[], lr.RiskArtifacts],
        load_analyzer: Callable[[], Analyzer],
    ) -> None:
        self._load_artifacts = load_artifacts
        self._load_analyzer = load_analyzer
        self._state_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._components = {"risk_artifacts": LOADING, "models": LOADING}
        self._reason: str | None = None
        self._artifacts: lr.RiskArtifacts | None = None
        self._analyzer: Analyzer | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    # --- loading ---------------------------------------------------------------------------

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._load, name="secondlook-model-loader", daemon=True
            )
        self._thread.start()

    def wait_until_settled(self, timeout: float | None = None) -> bool:
        """Wait for loading to end (ready or unavailable). For tests and the smoke script."""
        thread = self._thread
        if thread is None:
            return False
        thread.join(timeout)
        return not thread.is_alive()

    def _fail(self, component: str, reason: str, exc: BaseException) -> None:
        LOGGER.error("loading failed (%s): %s: %s", reason, type(exc).__name__, exc)
        with self._state_lock:
            self._components[component] = UNAVAILABLE
            if component == "risk_artifacts":
                self._components["models"] = UNAVAILABLE
            self._reason = reason

    def _load(self) -> None:
        try:
            artifacts = self._load_artifacts()
        except Exception as exc:
            self._fail("risk_artifacts", RISK_ARTIFACTS_INVALID, exc)
            return
        with self._state_lock:
            self._artifacts = artifacts
            self._components["risk_artifacts"] = READY
        try:
            analyzer = self._load_analyzer()
        except LoadFailure as exc:
            self._fail("models", exc.reason_code, exc)
            return
        except Exception as exc:
            self._fail("models", MODEL_LOAD_FAILED, exc)
            return
        with self._state_lock:
            if self._closed:
                return
            self._analyzer = analyzer
            self._components["models"] = READY
        LOGGER.info("models and frozen risk artifacts are ready")

    # --- status ----------------------------------------------------------------------------

    def status(self) -> RuntimeStatus:
        with self._state_lock:
            components = dict(self._components)
            reason = self._reason
        values = set(components.values())
        if UNAVAILABLE in values:
            status = UNAVAILABLE
        elif values == {READY}:
            status = READY
        else:
            status = LOADING
        message = (
            MESSAGES[reason]
            if status == UNAVAILABLE
            else MESSAGES["ready" if status == READY else None]
        )
        return RuntimeStatus(
            status=status,
            busy=self._gpu_lock.locked(),
            reason_code=reason if status == UNAVAILABLE else None,
            message=message,
            risk_artifacts=components["risk_artifacts"],
            models=components["models"],
        )

    @property
    def artifacts(self) -> lr.RiskArtifacts:
        with self._state_lock:
            if self._artifacts is None:
                raise NotReady("the frozen risk artifacts are not loaded")
            return self._artifacts

    # --- analysis --------------------------------------------------------------------------

    def analyze(self, question: str) -> AnalysisOutcome:
        """Run one analysis under the GPU lock. Engine bugs (``AnalysisError``) propagate."""
        with self._state_lock:
            analyzer, artifacts = self._analyzer, self._artifacts
        if analyzer is None or artifacts is None or self._closed:
            raise NotReady("the analyzer is not ready")
        if not self._gpu_lock.acquire(blocking=False):
            raise AnalyzerBusy("another analysis is running")
        try:
            result = analyzer.analyze(question)
            analysis: dict[str, Any] = result.to_dict()
            try:
                risk = lr.score_analysis(artifacts, analysis)
            except lr.LiveRiskError as exc:
                LOGGER.error("live risk could not be computed: %s", exc)
                return AnalysisOutcome(analysis=analysis, risk=None, risk_failed=True)
            return AnalysisOutcome(analysis=analysis, risk=risk, risk_failed=False)
        finally:
            self._gpu_lock.release()

    # --- shutdown --------------------------------------------------------------------------

    def close(self, timeout: float = 120.0) -> bool:
        """Stop serving analyses, wait for a running one, release the models.

        Returns ``False`` if an analysis was still running after ``timeout`` seconds; the
        models are then left for process exit to release.
        """
        with self._state_lock:
            self._closed = True
        acquired = self._gpu_lock.acquire(timeout=timeout)
        try:
            with self._state_lock:
                self._analyzer = None
            if acquired:
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            if acquired:
                self._gpu_lock.release()
        return acquired


# --- production loaders ---------------------------------------------------------------------


def models_cached(cache_dir: Path) -> dict[str, bool]:
    """Whether each pinned model's snapshot folder exists in the local cache."""
    from secondlook.datasets.partitions import frozen_experiment_config

    frozen = frozen_experiment_config()
    cached = {}
    for section in ("primary_generation", "nli"):
        model_id, revision = frozen[section]["model_id"], frozen[section]["revision"]
        folder = cache_dir / "hub" / ("models--" + model_id.replace("/", "--"))
        cached[model_id] = (folder / "snapshots" / revision).is_dir()
    return cached


def production_artifact_loader(project_root: Path) -> Callable[[], lr.RiskArtifacts]:
    def load() -> lr.RiskArtifacts:
        return lr.load_risk_artifacts(project_root)

    return load


def production_analyzer_loader(cache_dir: Path) -> Callable[[], Analyzer]:
    """Load both pinned models offline after checking the frozen configuration and cache."""

    def load() -> Analyzer:
        from secondlook import partition_evaluation as pe
        from secondlook.analysis import AnalysisConfig, SecondLookAnalyzer
        from secondlook.datasets.partitions import frozen_experiment_config

        config = AnalysisConfig()
        mismatches = pe.frozen_config_mismatches(
            frozen_experiment_config(), pe.live_experiment_values(config)
        )
        if mismatches:
            raise LoadFailure(FROZEN_CONFIG_MISMATCH, f"differs: {mismatches}")
        missing = [name for name, ok in models_cached(cache_dir).items() if not ok]
        if missing:
            raise LoadFailure(MODELS_NOT_CACHED, f"not cached: {missing}")
        # The loaders take the hub folder itself, as the experiment runners pass it.
        return SecondLookAnalyzer.load(config, cache_dir / "hub")

    return load
