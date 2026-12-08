"""SYNTHETIC analyses, fake analyzers and app factories for the application tests.

Every analysis here comes from the real ``SecondLookAnalyzer`` driven by hand-built components
(``tests/test_analysis.py``): no model, tokenizer, CUDA device or model cache is touched. The
token probabilities are chosen only to reach each answer state. None of this is a real result
and none of it may feed reported numbers.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import test_analysis as ta
from secondlook import live_risk as lr
from secondlook.analysis import AnalysisError, SecondLookAnalyzer
from secondlook.app.runtime import AnalyzerRuntime
from secondlook.app.server import create_app
from secondlook.app.settings import AppSettings
from secondlook.features import compute_basic_token_features
from secondlook.generation import GeneratedAnswer, GeneratedToken
from secondlook.token_stats import TokenAlternative, TokenStatistic

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8765"
_ARTIFACTS: list[lr.RiskArtifacts] = []


def real_artifacts() -> lr.RiskArtifacts:
    """The tracked frozen artifacts, loaded once per test process."""
    if not _ARTIFACTS:
        _ARTIFACTS.append(lr.load_risk_artifacts(ROOT))
    return _ARTIFACTS[0]


def statistic(token_id: int, text: str, p: float, entropy: float) -> TokenStatistic:
    alternative = 1.0 - p
    return TokenStatistic(
        token_id=token_id,
        token_text=text,
        selected_probability=p,
        selected_log_probability=math.log(p),
        surprisal=-math.log(p),
        entropy=entropy,
        top_alternatives=(
            TokenAlternative(token_id, text, p, math.log(p), False),
            TokenAlternative(token_id + 500, "alt", alternative, math.log(alternative), False),
        ),
        is_special_token=False,
        vocab_tail_probability_mass=0.0,
    )


def eos() -> TokenStatistic:
    return TokenStatistic(
        token_id=ta.EOS,
        token_text="<eos>",
        selected_probability=0.99,
        selected_log_probability=math.log(0.99),
        surprisal=-math.log(0.99),
        entropy=0.05,
        top_alternatives=(),
        is_special_token=True,
        vocab_tail_probability_mass=0.0,
    )


def make_primary(
    question: str,
    pieces: Sequence[tuple[str, float, float]],
    *,
    offsets: bool = True,
    stopped_on_eos: bool = True,
) -> GeneratedAnswer:
    """A primary answer from (token text, selected probability, entropy) pieces."""
    config = ta.CONFIG.primary
    record = config.prompt.build(question)
    stats = [statistic(i + 10, text, p, h) for i, (text, p, h) in enumerate(pieces)]
    if stopped_on_eos:
        stats.append(eos())
    tokens = []
    position = 0
    for i, stat in enumerate(stats):
        if offsets and not stat.is_special_token:
            end = position + len(stat.token_text)
            tokens.append(GeneratedToken(i, stat, position, end))
            position = end
        else:
            tokens.append(GeneratedToken(i, stat, None, None))
    return GeneratedAnswer(
        question=question,
        prompt=record,
        prompt_text=ta.render(record),
        prompt_token_ids=(1, 2, 3),
        answer_text="".join(text for text, _, _ in pieces),
        stopped_on_eos=stopped_on_eos,
        tokens=tuple(tokens),
        character_offsets_available=offsets,
        character_offsets_unavailable_reason=None if offsets else "reencoded_ids_mismatch",
        basic_token_features=compute_basic_token_features(stats, stopped_on_eos=stopped_on_eos),
        config=config,
        decoding_parameters=config.decoding_parameters(),
        model=ta.METADATA,
        generation_seconds=0.5,
        token_statistics_seconds=0.01,
    )


# Pieces chosen to reach each state with the real frozen artifacts (checked in tests).
CONFIDENT = (("Mercury", 0.995, 0.03),)
DOUBTFUL = (("Ve", 0.08, 3.2), ("n", 0.2, 2.9), ("us", 0.15, 3.0), (" maybe", 0.1, 3.4))
AGREE = ("Mercury",) * 5
SPLIT = ("Mercury", "Mercury", "Mercury", "Venus", "Venus")


def analyzer(
    pieces: Sequence[tuple[str, float, float]] = CONFIDENT,
    samples: Sequence[str] | BaseException = AGREE,
    *,
    offsets: bool = True,
    **build: Any,
) -> SecondLookAnalyzer:
    primary = build.pop("primary", lambda question: make_primary(question, pieces, offsets=offsets))
    sampled: Any = samples  # an exception is raised by the fake sampler
    if not isinstance(samples, BaseException):
        texts = samples
        sampled = build.pop("samples", lambda question: ta.make_samples(texts, question=question))
    built, _, _ = ta.build(primary=primary, samples=sampled, **build)
    return built


class FakeAnalyzer:
    """Wraps a synthetic analyzer; can block inside ``analyze`` or raise an engine bug."""

    def __init__(self, inner: SecondLookAnalyzer | None = None, *, block: bool = False) -> None:
        self.inner = inner or analyzer()
        self.calls: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = block
        self.bug: BaseException | None = None

    def analyze(self, question: str) -> Any:
        self.calls.append(question)
        self.entered.set()
        if self.block and not self.release.wait(timeout=30):
            raise AssertionError("the test never released the fake analyzer")
        if self.bug is not None:
            raise self.bug
        return self.inner.analyze(question)


def engine_bug() -> AnalysisError:
    return AnalysisError("synthetic internal invariant failure at C:\\secret\\path")


def settings(tmp_path: Path, history_limit: int = 200) -> AppSettings:
    return AppSettings(
        project_root=ROOT,
        database_path=tmp_path / "history" / "app.duckdb",
        model_cache=tmp_path / "no_models_here",
        history_limit=history_limit,
    )


def runtime(
    fake: FakeAnalyzer | Callable[[], Any],
    *,
    load_artifacts: Callable[[], lr.RiskArtifacts] = real_artifacts,
) -> AnalyzerRuntime:
    loader = fake if callable(fake) and not isinstance(fake, FakeAnalyzer) else lambda: fake
    return AnalyzerRuntime(load_artifacts=load_artifacts, load_analyzer=loader)


@contextmanager
def client(
    tmp_path: Path,
    fake: FakeAnalyzer | Callable[[], Any] | None = None,
    *,
    wait: bool = True,
    history_limit: int = 200,
    **create: Any,
) -> Iterator[tuple[TestClient, AnalyzerRuntime]]:
    rt = create.pop("runtime", None) or runtime(fake if fake is not None else FakeAnalyzer())
    app = create_app(settings=settings(tmp_path, history_limit), runtime=rt, **create)
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as test_client:
        if wait:
            assert rt.wait_until_settled(timeout=60)
        yield test_client, rt
