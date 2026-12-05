"""Tests for secondlook.analysis with injected SYNTHETIC components.

Primary answers and sample sets are hand-built records; the NLI scorer is the
real NLIScorer with a fake CPU model; clustering is the real implementation.
Nothing imports transformers, loads a model or touches hf_cache. Synthetic
values never feed reported results.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import secondlook.analysis as analysis_module
from secondlook.analysis import (
    ANALYSIS_SCHEMA_VERSION,
    AnalysisConfig,
    AnalysisError,
    AnalysisTimings,
    CannotAnalyze,
    CompleteAnalysis,
    SecondLookAnalyzer,
    compute_analysis_id,
)
from secondlook.clustering import SemanticClusteringError, cluster_samples
from secondlook.features import compute_basic_token_features
from secondlook.fingerprint import (
    ANALYSIS_PIPELINE_VERSION,
    DeviceFingerprint,
    ExecutionFingerprint,
)
from secondlook.generation import (
    QWEN_MODEL_NAME,
    QWEN_REVISION,
    EmptyAnswerError,
    GeneratedAnswer,
    GeneratedToken,
    GenerationError,
    ModelMetadata,
    PrimaryGenerationConfig,
)
from secondlook.nli import DirectedScoringResult, NLIAnswer, NLIConfig, NLIError, NLIScorer
from secondlook.prompting import PROMPT_SYSTEM_MESSAGES, PromptConfig, PromptRecord
from secondlook.sampling import SampledAnswer, SampleSet, SamplingConfig
from secondlook.token_stats import TokenStatistic

QUESTION = "Who wrote Hamlet?"
EOS = 99
CONFIG = AnalysisConfig(
    primary=PrimaryGenerationConfig(device="cpu"),
    sampling=SamplingConfig(),
    nli=NLIConfig(device="cpu", batch_size=8),
)
METADATA = ModelMetadata(
    model_name=QWEN_MODEL_NAME,
    revision=QWEN_REVISION,
    device="cpu",
    dtype="bfloat16",
    model_vocab_size=200,
    tokenizer_size=150,
    eos_token_ids=(EOS,),
    pad_token_id=EOS,
    transformers_version="fake",
    torch_version="fake",
)
SAMPLE_IDS = [f"sample-{i}" for i in range(5)]
# SYNTHETIC runtime identity for tests; never inspected from the real machine.
FINGERPRINT = ExecutionFingerprint(
    analysis_pipeline_version=ANALYSIS_PIPELINE_VERSION,
    python_implementation="CPython",
    python_version="3.11.9",
    os_name="TestOS",
    os_release="1",
    machine="test64",
    torch_version="0.0.0+test",
    transformers_version="0.0.0+test",
    tokenizers_version="0.0.0+test",
    cuda_runtime=None,
    devices=(DeviceFingerprint("cpu"),),
)


# --- synthetic component outputs ---------------------------------------------------------


def render(record: PromptRecord) -> str:
    return f"<system>{record.system_message}</system><user>{record.user_message}</user>"


def stat(token_id: int, text: str, *, special: bool = False, p: float = 0.9) -> TokenStatistic:
    return TokenStatistic(
        token_id=token_id,
        token_text=text,
        selected_probability=p,
        selected_log_probability=math.log(p),
        surprisal=-math.log(p),
        entropy=0.3,
        top_alternatives=(),
        is_special_token=special,
        vocab_tail_probability_mass=0.0,
    )


def make_primary(
    question: str = QUESTION,
    text: str = "William Shakespeare",
    *,
    config: PrimaryGenerationConfig = CONFIG.primary,
    metadata: ModelMetadata = METADATA,
) -> GeneratedAnswer:
    record = config.prompt.build(question)
    statistics = [stat(1, text), stat(EOS, "<eos>", special=True)]
    return GeneratedAnswer(
        question=question,
        prompt=record,
        prompt_text=render(record),
        prompt_token_ids=(1, 2, 3),
        answer_text=text,
        stopped_on_eos=True,
        tokens=tuple(GeneratedToken(i, s, None, None) for i, s in enumerate(statistics)),
        character_offsets_available=False,
        character_offsets_unavailable_reason="reencoded_ids_mismatch",
        basic_token_features=compute_basic_token_features(statistics, stopped_on_eos=True),
        config=config,
        decoding_parameters=config.decoding_parameters(),
        model=metadata,
        generation_seconds=0.5,
        token_statistics_seconds=0.01,
    )


def make_samples(
    texts: Sequence[str] = ("William Shakespeare",) * 5,
    question: str = QUESTION,
    *,
    sampling: SamplingConfig = CONFIG.sampling,
    metadata: ModelMetadata = METADATA,
    prompt_text: Callable[[PromptRecord], str] = render,
) -> SampleSet:
    record = CONFIG.primary.prompt.build(question)
    return SampleSet(
        question=question,
        prompt=record,
        prompt_text=prompt_text(record),
        prompt_token_ids=(1, 2, 3),
        samples=tuple(SampledAnswer(i, (i + 1, EOS), t, True) for i, t in enumerate(texts)),
        config=sampling,
        model=metadata,
        generation_seconds=0.4,
    )


# --- fake components -------------------------------------------------------------------------


class FakeGenerator:
    def __init__(self, events: list[str], output: Any, config: PrimaryGenerationConfig) -> None:
        self.events = events
        self.output = output
        self._config = config
        self.questions: list[str] = []

    @property
    def config(self) -> PrimaryGenerationConfig:
        return self._config

    @property
    def metadata(self) -> ModelMetadata:
        return METADATA

    def generate(self, question: str) -> GeneratedAnswer:
        self.events.append("primary")
        self.questions.append(question)
        if isinstance(self.output, BaseException):
            raise self.output
        result: GeneratedAnswer = self.output(question) if callable(self.output) else self.output
        return result


class PairTokenizer:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def __call__(self, premises: list[str], hypotheses: list[str], **kwargs: Any) -> Any:
        ids = []
        for pair in zip(premises, hypotheses, strict=True):
            self.pairs.append(pair)
            ids.append(len(self.pairs) - 1)
        input_ids = torch.tensor(ids).unsqueeze(1)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


class SameAnswerModel:
    """Entailment exactly when the two answers are identical strings."""

    def __init__(self, tokenizer: PairTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        rows = []
        for pair_id in input_ids[:, 0].tolist():
            premise, hypothesis = self.tokenizer.pairs[pair_id]
            same = premise.split("Answer: ", 1)[1] == hypothesis.split("Answer: ", 1)[1]
            rows.append([-2.0, 3.0, 0.0] if same else [0.0, -1.0, 2.0])
        return SimpleNamespace(logits=torch.tensor(rows))


class RecordingScorer:
    def __init__(
        self,
        events: list[str],
        *,
        fail: BaseException | None = None,
        rewrite: Callable[[list[NLIAnswer]], list[NLIAnswer]] | None = None,
    ) -> None:
        tok = PairTokenizer()
        self.inner = NLIScorer(
            SameAnswerModel(tok),
            tok,
            CONFIG.nli,
            {"contradiction": 0, "entailment": 1, "neutral": 2},
        )
        self.events = events
        self.fail = fail
        self.rewrite = rewrite
        self.calls: list[list[NLIAnswer]] = []

    @property
    def config(self) -> NLIConfig:
        return self.inner.config

    def score_all_directed(self, question: str, answers: list[NLIAnswer]) -> DirectedScoringResult:
        self.events.append("nli")
        self.calls.append(list(answers))
        if self.fail is not None:
            raise self.fail
        return self.inner.score_all_directed(
            question, self.rewrite(answers) if self.rewrite else answers
        )


def counter_timer() -> Callable[[], float]:
    ticks = iter(range(10_000))
    return lambda: float(next(ticks))


def build(
    *,
    primary: Any = None,
    samples: Any = None,
    scorer: RecordingScorer | None = None,
    clusterer: Callable[[DirectedScoringResult], Any] | None = None,
    timer: Callable[[], float] | None = None,
    config: AnalysisConfig = CONFIG,
    fingerprint: ExecutionFingerprint = FINGERPRINT,
) -> tuple[SecondLookAnalyzer, list[str], dict[str, Any]]:
    events: list[str] = []
    spies: dict[str, Any] = {"sampler_calls": [], "cluster_inputs": []}
    generator = FakeGenerator(
        events, primary if primary is not None else make_primary, config.primary
    )
    spies["generator"] = generator

    def sampler(question: str, sampling: SamplingConfig) -> SampleSet:
        events.append("sampling")
        spies["sampler_calls"].append((question, sampling))
        if isinstance(samples, BaseException):
            raise samples
        if callable(samples):
            result: SampleSet = samples(question)
            return result
        return samples if samples is not None else make_samples(question=question)

    def recording_clusterer(nli: DirectedScoringResult) -> Any:
        events.append("clustering")
        spies["cluster_inputs"].append(nli)
        return (clusterer or cluster_samples)(nli)

    scorer = scorer or RecordingScorer(events)
    scorer.events = events
    spies["scorer"] = scorer
    analyzer = SecondLookAnalyzer(
        generator,
        scorer,
        config,
        fingerprint=fingerprint,
        sampler=sampler,
        clusterer=recording_clusterer,
        timer=timer or counter_timer(),
    )
    return analyzer, events, spies


def complete(result: Any) -> CompleteAnalysis:
    assert isinstance(result, CompleteAnalysis), getattr(result, "reason_code", result)
    return result


def cant_tell(result: Any, reason: str) -> CannotAnalyze:
    assert isinstance(result, CannotAnalyze), result
    assert result.reason_code == reason
    assert result.status == "cant_tell"
    return result


# --- successful path ---------------------------------------------------------------------------


def test_stage_order_and_single_calls() -> None:
    analyzer, events, spies = build()
    result = complete(analyzer.analyze(QUESTION))
    assert events == ["primary", "sampling", "nli", "clustering"]
    assert spies["generator"].questions == [QUESTION]
    assert spies["sampler_calls"] == [(QUESTION, CONFIG.sampling)]
    assert len(spies["scorer"].calls) == 1
    assert spies["cluster_inputs"] == [result.nli]
    assert result.status == "complete"


def test_exact_nli_ids_texts_and_thirty_pairs() -> None:
    texts = ["Shakespeare", "William Shakespeare", " Shakespeare ", "Marlowe", "Shakespeare"]
    analyzer, _, spies = build(samples=make_samples(texts))
    result = complete(analyzer.analyze(QUESTION))
    answers = spies["scorer"].calls[0]
    assert [a.answer_id for a in answers] == ["primary", *SAMPLE_IDS]
    assert [a.answer_text for a in answers] == ["William Shakespeare", *texts]  # untrimmed
    assert [a.answer_kind for a in answers] == ["primary"] + ["sample"] * 5
    assert [a.sample_index for a in answers] == [None, 0, 1, 2, 3, 4]
    assert len(result.nli.pairs) == 30
    assert len({(p.source_answer_id, p.target_answer_id) for p in result.nli.pairs}) == 30


def test_primary_is_excluded_from_clusters_and_features() -> None:
    texts = ["Shakespeare", "Shakespeare", "Marlowe", "Shakespeare", "Bacon"]
    analyzer, _, _ = build(samples=make_samples(texts))
    result = complete(analyzer.analyze(QUESTION))
    clusters = [list(c.sample_answer_ids) for c in result.clustering.clusters]
    assert clusters == [["sample-0", "sample-1", "sample-3"], ["sample-2"], ["sample-4"]]
    assert all("primary" not in c for c in clusters)
    f = result.clustering.features
    assert (f.cluster_count, f.dominant_cluster_share, f.sample_count) == (3, 0.6, 5)
    rel = result.clustering.primary_relationship
    assert rel is not None
    assert rel.equivalent_sample_ids == ()  # "William Shakespeare" matches no sample text


def test_component_outputs_are_preserved_not_copied() -> None:
    primary = make_primary()
    samples = make_samples()
    analyzer, _, spies = build(primary=primary, samples=samples)
    result = complete(analyzer.analyze(QUESTION))
    assert result.primary is primary
    assert result.samples is samples
    assert result.nli is spies["cluster_inputs"][0]
    assert result.prompt is primary.prompt
    assert result.model is primary.model


def test_complete_serialization() -> None:
    analyzer, _, _ = build()
    result = complete(analyzer.analyze(QUESTION))
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert list(data) == [
        "schema_version",
        "analysis_id",
        "status",
        "question",
        "config",
        "execution_fingerprint",
        "model",
        "prompt",
        "primary",
        "samples",
        "nli",
        "clustering",
        "timings",
    ]
    assert data["schema_version"] == ANALYSIS_SCHEMA_VERSION
    assert data["status"] == "complete"
    assert data["model"]["revision"] == QWEN_REVISION
    assert data["prompt"]["prompt_version"] == "concise_short_answer_v1"
    assert data["config"]["clustering_algorithm_version"] == "ordered_complete_link_first_fit_v1"
    assert data["clustering"]["features"]["cluster_count"] == 1
    assert len(data["nli"]["pairs"]) == 30
    assert set(data["timings"]) == {
        "primary_generation_seconds",
        "sampling_seconds",
        "nli_seconds",
        "clustering_seconds",
        "total_seconds",
    }
    assert all(isinstance(v, float) and v >= 0 for v in data["timings"].values())


def test_timings_are_recorded_per_stage() -> None:
    analyzer, _, _ = build()
    t = complete(analyzer.analyze(QUESTION)).timings
    # Counter timer: each stage is one tick between its start and end reads.
    assert t.primary_generation_seconds == 1.0
    assert t.sampling_seconds == 1.0
    assert t.nli_seconds == 1.0
    assert t.clustering_seconds == 1.0
    assert t.total_seconds is not None and t.total_seconds > 4.0


# --- analysis ID ------------------------------------------------------------------------------


def test_analysis_id_is_deterministic_and_ignores_timings() -> None:
    a = complete(build(timer=counter_timer())[0].analyze(QUESTION))
    ticks = iter(x * 0.37 for x in range(10_000))
    b = complete(build(timer=lambda: next(ticks))[0].analyze(QUESTION))
    assert a.timings != b.timings
    assert a.analysis_id == b.analysis_id == compute_analysis_id(CONFIG, QUESTION, FINGERPRINT)
    assert len(a.analysis_id) == 64
    assert all(c in "0123456789abcdef" for c in a.analysis_id)


def _changed(**config_changes: Any) -> AnalysisConfig:
    return dataclasses.replace(CONFIG, **config_changes)


@pytest.mark.parametrize(
    ("config", "question"),
    [
        (CONFIG, "Who wrote Macbeth?"),
        (CONFIG, QUESTION + " "),  # exact question, not normalized
        (_changed(sampling=dataclasses.replace(CONFIG.sampling, seed=1)), QUESTION),
        (_changed(primary=dataclasses.replace(CONFIG.primary, revision="1" * 40)), QUESTION),
        (_changed(nli=dataclasses.replace(CONFIG.nli, revision="2" * 40)), QUESTION),
        (_changed(nli=dataclasses.replace(CONFIG.nli, max_length=256)), QUESTION),
    ],
)
def test_analysis_id_changes_with_reproducibility_inputs(
    config: AnalysisConfig, question: str
) -> None:
    assert compute_analysis_id(config, question, FINGERPRINT) != compute_analysis_id(
        CONFIG, QUESTION, FINGERPRINT
    )


def test_analysis_id_changes_with_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(PROMPT_SYSTEM_MESSAGES, "test_prompt_v2", "Answer briefly.")
    prompt = PromptConfig.for_version("test_prompt_v2")
    config = _changed(
        primary=dataclasses.replace(CONFIG.primary, prompt=prompt),
        expected_prompt_version="test_prompt_v2",
    )
    assert compute_analysis_id(config, QUESTION, FINGERPRINT) != compute_analysis_id(
        CONFIG, QUESTION, FINGERPRINT
    )


@pytest.mark.parametrize(
    ("constant", "field_name"),
    [
        ("CLUSTERING_ALGORITHM_VERSION", "clustering_algorithm_version"),
        ("EQUIVALENCE_RULE_VERSION", "equivalence_rule_version"),
    ],
)
def test_analysis_id_changes_with_algorithm_version(
    monkeypatch: pytest.MonkeyPatch, constant: str, field_name: str
) -> None:
    baseline = compute_analysis_id(CONFIG, QUESTION, FINGERPRINT)
    monkeypatch.setattr(analysis_module, constant, "test_version_v2")
    config = _changed(**{field_name: "test_version_v2"})
    assert compute_analysis_id(config, QUESTION, FINGERPRINT) != baseline


# --- failure paths --------------------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "\n", None, 42, b"Who?", "Who\ud800?"])
def test_invalid_question(question: Any) -> None:
    analyzer, events, _ = build()
    result = cant_tell(analyzer.analyze(question), "invalid_question")
    assert events == []
    assert result.analysis_id is None
    assert result.question is None
    assert result.failed_stage == "input"
    assert result.primary is None
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "error",
    [
        GenerationError("logits misaligned at C:/Users/someone/hf_cache"),
        RuntimeError("CUDA out of memory"),
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
    ],
)
def test_primary_exception(error: BaseException) -> None:
    analyzer, events, _ = build(primary=error)
    result = cant_tell(analyzer.analyze(QUESTION), "primary_generation_failed")
    assert events == ["primary"]
    assert result.failed_stage == "primary_generation"
    assert result.analysis_id == compute_analysis_id(CONFIG, QUESTION, FINGERPRINT)
    text = json.dumps(result.to_dict())
    assert "hf_cache" not in text and "Traceback" not in text and "CUDA" not in text
    assert result.timings.primary_generation_seconds is not None
    assert result.timings.sampling_seconds is None


@pytest.mark.parametrize("output", [EmptyAnswerError("no tokens"), make_primary(text="  \n")])
def test_empty_primary_stops_before_sampling(output: Any) -> None:
    analyzer, events, _ = build(primary=output)
    result = cant_tell(analyzer.analyze(QUESTION), "empty_primary_answer")
    assert events == ["primary"]
    assert result.primary is None


def test_sampling_exception() -> None:
    analyzer, events, _ = build(samples=RuntimeError("sampling broke"))
    result = cant_tell(analyzer.analyze(QUESTION), "sampling_failed")
    assert events == ["primary", "sampling"]
    assert result.primary is not None
    assert result.samples is None
    assert result.failed_stage == "sampling"


def test_wrong_sample_count() -> None:
    four = make_samples(("A",) * 4, sampling=dataclasses.replace(CONFIG.sampling, num_samples=4))
    analyzer, events, _ = build(samples=four)
    cant_tell(analyzer.analyze(QUESTION), "wrong_sample_count")
    assert "nli" not in events


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("blank", ["", " ", "\n\t"])
def test_empty_sample_stops_before_nli(index: int, blank: str) -> None:
    texts = ["William Shakespeare"] * 5
    texts[index] = blank
    analyzer, events, spies = build(samples=make_samples(texts))
    result = cant_tell(analyzer.analyze(QUESTION), "empty_sample")
    assert events == ["primary", "sampling"]
    assert spies["scorer"].calls == []
    assert result.message == f"Comparison answer {index} was empty."
    assert result.samples is None and result.nli is None


def test_nli_exception_skips_clustering() -> None:
    scorer = RecordingScorer([], fail=NLIError("bad logits"))
    analyzer, events, spies = build(scorer=scorer)
    result = cant_tell(analyzer.analyze(QUESTION), "nli_scoring_failed")
    assert events == ["primary", "sampling", "nli"]
    assert spies["cluster_inputs"] == []
    assert result.samples is not None and result.nli is None


def test_clustering_exception() -> None:
    def broken(nli: DirectedScoringResult) -> Any:
        raise SemanticClusteringError("bad clusters")

    analyzer, events, _ = build(clusterer=broken)
    result = cant_tell(analyzer.analyze(QUESTION), "clustering_failed")
    assert events == ["primary", "sampling", "nli", "clustering"]
    assert result.nli is not None
    assert "clustering" not in result.to_dict()


# --- incompatible component output -----------------------------------------------------------


def _tamper(obj: Any, **fields: Any) -> Any:
    for name, value in fields.items():
        object.__setattr__(obj, name, value)
    return obj


OTHER_METADATA = dataclasses.replace(METADATA, revision="3" * 40)


@pytest.mark.parametrize(
    ("primary", "samples"),
    [
        (lambda q: make_primary("A different question?"), None),
        (None, lambda q: make_samples(question="A different question?")),
        (None, lambda q: make_samples(prompt_text=lambda r: "X" + render(r))),
        (lambda q: make_primary(metadata=OTHER_METADATA), None),
        (None, lambda q: make_samples(metadata=OTHER_METADATA)),
        (None, lambda q: make_samples(sampling=dataclasses.replace(CONFIG.sampling, seed=9))),
    ],
    ids=[
        "primary-question",
        "sample-question",
        "sample-prompt",
        "primary-revision",
        "sample-revision",
        "sample-config",
    ],
)
def test_incompatible_components(primary: Any, samples: Any) -> None:
    analyzer, events, _ = build(primary=primary, samples=samples)
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")
    assert "nli" not in events


@pytest.mark.parametrize("indices", [[1, 0, 2, 3, 4], [0, 1, 1, 3, 4]])
def test_reordered_or_duplicated_sample_indices(indices: list[int]) -> None:
    samples = make_samples()
    bad = tuple(dataclasses.replace(samples.samples[0], sample_index=i) for i in indices)
    analyzer, events, _ = build(samples=_tamper(samples, samples=bad))
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")
    assert "nli" not in events


@pytest.mark.parametrize(
    "rewrite",
    [
        lambda answers: [dataclasses.replace(answers[0], answer_text="William"), *answers[1:]],
        lambda answers: [
            *answers[:1],
            dataclasses.replace(answers[1], answer_id="s0"),
            *answers[2:],
        ],
        lambda answers: [answers[1], answers[0], *answers[2:]],
    ],
    ids=["text", "id", "order"],
)
def test_malformed_nli_answers(rewrite: Callable[[list[NLIAnswer]], list[NLIAnswer]]) -> None:
    analyzer, events, _ = build(scorer=RecordingScorer([], rewrite=rewrite))
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")
    assert "clustering" not in events


def test_malformed_cluster_membership() -> None:
    def bad_members(nli: DirectedScoringResult) -> Any:
        result = cluster_samples(nli)
        first = result.clusters[0]
        broken = dataclasses.replace(first, sample_answer_ids=("primary", *SAMPLE_IDS), size=6)
        return _tamper(result, clusters=(broken,))

    analyzer, _, _ = build(clusterer=bad_members)
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")


def test_cluster_features_must_match_sizes() -> None:
    def bad_features(nli: DirectedScoringResult) -> Any:
        result = cluster_samples(nli)
        wrong = dataclasses.replace(result.features, cluster_count=2)
        return _tamper(result, features=wrong)

    analyzer, _, _ = build(clusterer=bad_features)
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")


def test_clustering_must_use_the_same_nli_result() -> None:
    other_analyzer, _, _ = build(samples=make_samples(["A", "B", "C", "D", "E"]))
    other = complete(other_analyzer.analyze(QUESTION)).clustering
    analyzer, _, _ = build(clusterer=lambda nli: other)
    cant_tell(analyzer.analyze(QUESTION), "incompatible_component_output")


# --- bugs raise AnalysisError -------------------------------------------------------------------


def test_unexpected_exception_type_is_a_bug() -> None:
    analyzer, _, _ = build(primary=TypeError("wrong argument"))
    with pytest.raises(AnalysisError, match="unexpected TypeError") as info:
        analyzer.analyze(QUESTION)
    assert isinstance(info.value.__cause__, TypeError)


def test_non_finite_timer_is_a_bug() -> None:
    values = iter([0.0, 1.0, math.nan])
    analyzer, _, _ = build(timer=lambda: next(values))
    with pytest.raises(AnalysisError, match="non-finite"):
        analyzer.analyze(QUESTION)


def test_backwards_timer_is_a_bug() -> None:
    values = iter([10.0, 5.0] + [5.0] * 100)
    analyzer, _, _ = build(timer=lambda: next(values))
    with pytest.raises(AnalysisError, match="non-negative"):
        analyzer.analyze(QUESTION)


def test_non_finite_serialized_value_is_a_bug() -> None:
    primary = dataclasses.replace(make_primary(), generation_seconds=math.inf)
    analyzer, _, _ = build(primary=primary)
    with pytest.raises(AnalysisError, match="non-finite number"):
        analyzer.analyze(QUESTION)


def test_analyzer_rejects_mismatched_component_configs() -> None:
    events: list[str] = []
    other = dataclasses.replace(CONFIG.primary, num_alternatives=3)
    with pytest.raises(AnalysisError, match="generator's config"):
        SecondLookAnalyzer(
            FakeGenerator(events, make_primary, other),
            RecordingScorer(events),
            CONFIG,
            fingerprint=FINGERPRINT,
        )
    wrong_nli = _changed(nli=dataclasses.replace(CONFIG.nli, batch_size=4))
    with pytest.raises(AnalysisError, match="NLI scorer's config"):
        SecondLookAnalyzer(
            FakeGenerator(events, make_primary, CONFIG.primary),
            RecordingScorer(events),
            wrong_nli,
            fingerprint=FINGERPRINT,
        )
    with pytest.raises(AnalysisError, match="sampler is required"):
        SecondLookAnalyzer(
            FakeGenerator(events, make_primary, CONFIG.primary),
            RecordingScorer(events),
            CONFIG,
            fingerprint=FINGERPRINT,
        )


def test_inconsistent_complete_analysis_cannot_be_constructed() -> None:
    result = complete(build()[0].analyze(QUESTION))
    with pytest.raises(AnalysisError, match="analysis_id"):
        dataclasses.replace(result, analysis_id="0" * 64)
    with pytest.raises(AnalysisError, match="inconsistent"):
        dataclasses.replace(result, samples=make_samples(["A"] * 5))
    with pytest.raises(AnalysisError, match="every timing"):
        dataclasses.replace(result, timings=AnalysisTimings(total_seconds=1.0))


# --- configuration -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sampling": SamplingConfig(max_new_tokens=16)}, "max_new_tokens differ"),
        (
            {"sampling": SamplingConfig(num_samples=4), "expected_sample_count": 5},
            "num_samples must be 5",
        ),
        ({"expected_sample_count": 6}, "expected_sample_count must be 5"),
        ({"expected_prompt_version": "other_v1"}, "not the expected"),
        ({"equivalence_rule_version": "other_rule"}, "not the implemented"),
        ({"clustering_algorithm_version": "other_algorithm"}, "not the implemented"),
    ],
)
def test_invalid_analysis_config(changes: Mapping[str, Any], message: str) -> None:
    with pytest.raises(AnalysisError, match=message):
        dataclasses.replace(CONFIG, **changes)


def test_default_config_keeps_component_defaults() -> None:
    config = AnalysisConfig()
    assert config.primary == PrimaryGenerationConfig()
    assert config.sampling == SamplingConfig()
    assert config.nli == NLIConfig()
    assert config.to_dict()["expected_sample_count"] == 5


def test_analysis_does_not_import_transformers() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src'); sys.path.insert(0, 'tests');"
        "import test_analysis as t;"
        "r = t.build()[0].analyze(t.QUESTION); assert r.status == 'complete';"
        "assert 'transformers' not in sys.modules, 'transformers was imported'"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


# --- execution fingerprint in results ------------------------------------------------------------


def test_results_carry_the_fingerprint_and_config() -> None:
    done = complete(build()[0].analyze(QUESTION))
    assert done.fingerprint is FINGERPRINT
    assert done.to_dict()["execution_fingerprint"] == FINGERPRINT.to_dict()
    failed = cant_tell(build(samples=RuntimeError("x"))[0].analyze(QUESTION), "sampling_failed")
    data = failed.to_dict()
    assert data["execution_fingerprint"] == FINGERPRINT.to_dict()
    assert data["config"] == CONFIG.to_dict()
    invalid = cant_tell(build()[0].analyze("  "), "invalid_question")
    assert invalid.to_dict()["execution_fingerprint"] == FINGERPRINT.to_dict()


def test_analyzer_rejects_foreign_pipeline_version() -> None:
    other = dataclasses.replace(FINGERPRINT, analysis_pipeline_version="analysis_pipeline_v0")
    with pytest.raises(AnalysisError, match="not the implemented"):
        build(fingerprint=other)


def test_analyzer_rejects_fingerprint_for_other_devices() -> None:
    cuda = dataclasses.replace(
        FINGERPRINT,
        cuda_runtime="13.2",
        devices=(DeviceFingerprint("cuda:0", "Test GPU", "8.9"),),
    )
    with pytest.raises(AnalysisError, match="devices differ"):
        build(fingerprint=cuda)


def test_inconsistent_cant_tell_cannot_be_constructed() -> None:
    result = cant_tell(build(samples=RuntimeError("x"))[0].analyze(QUESTION), "sampling_failed")
    with pytest.raises(AnalysisError, match="analysis_id"):
        dataclasses.replace(result, analysis_id="0" * 64)
    with pytest.raises(AnalysisError, match="analysis_id"):
        dataclasses.replace(result, fingerprint=dataclasses.replace(FINGERPRINT, os_release="2"))
    with pytest.raises(AnalysisError, match="failed_stage"):
        dataclasses.replace(result, failed_stage="somewhere")
    with pytest.raises(AnalysisError, match="invalid question"):
        dataclasses.replace(result, analysis_id=None)
    with pytest.raises(AnalysisError, match="schema_version"):
        dataclasses.replace(result, schema_version="secondlook.analysis.v1")
