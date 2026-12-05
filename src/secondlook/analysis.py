"""End-to-end uncertainty analysis for one question (``docs/DECISIONS.md`` D26).

Stage order: validate question → greedy primary answer → five samples →
NLI records (``primary``, ``sample-0`` … ``sample-4``) → 30 directed NLI
scores → sample-only clustering → one validated result.

``status="complete"`` means the pipeline completed, not that the answer is
correct. ``status="cant_tell"`` is an operational failure or insufficient
result (for example an empty sample); it is not a calibrated risk category.

The analysis ID covers the question, prompt, configuration and execution
fingerprint (``secondlook.fingerprint``, D27), never timings or outputs.

Expected runtime or model-output failures return :class:`CannotAnalyze`.
Configuration errors, violated internal invariants and other programming
errors raise :class:`AnalysisError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from secondlook.clustering import (
    CLUSTERING_ALGORITHM_VERSION,
    EQUIVALENCE_RULE_VERSION,
    PRODUCTION_SAMPLE_COUNT,
    SemanticClusteringError,
    SemanticClusteringResult,
    cluster_samples,
    semantic_features_from_sizes,
)
from secondlook.features import extract_basic_token_features
from secondlook.fingerprint import (
    ANALYSIS_PIPELINE_VERSION,
    ExecutionFingerprint,
    FingerprintError,
    capture_execution_fingerprint,
)
from secondlook.generation import (
    EmptyAnswerError,
    GeneratedAnswer,
    GenerationError,
    ModelMetadata,
    PrimaryGenerationConfig,
    QwenGenerator,
)
from secondlook.nli import (
    AnswerKind,
    DirectedScoringResult,
    NLIAnswer,
    NLIConfig,
    NLIError,
    NLIScorer,
)
from secondlook.prompting import CONCISE_SHORT_ANSWER_V1, PromptError, PromptRecord
from secondlook.sampling import SampleSet, SamplingConfig, generate_samples

__all__ = [
    "ANALYSIS_SCHEMA_VERSION",
    "PRIMARY_ANSWER_ID",
    "SAMPLE_ANSWER_IDS",
    "AnalysisConfig",
    "AnalysisError",
    "AnalysisResult",
    "AnalysisTimings",
    "CannotAnalyze",
    "CompleteAnalysis",
    "ReasonCode",
    "SecondLookAnalyzer",
    "Stage",
    "analysis_id_payload",
    "compute_analysis_id",
]

ANALYSIS_SCHEMA_VERSION = "secondlook.analysis.v2"
PRIMARY_ANSWER_ID = "primary"
SAMPLE_ANSWER_IDS = tuple(f"sample-{i}" for i in range(PRODUCTION_SAMPLE_COUNT))
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


class AnalysisError(Exception):
    """A configuration error or violated internal invariant: a bug, not uncertainty."""


class ReasonCode:
    INVALID_QUESTION = "invalid_question"
    PRIMARY_GENERATION_FAILED = "primary_generation_failed"
    EMPTY_PRIMARY_ANSWER = "empty_primary_answer"
    SAMPLING_FAILED = "sampling_failed"
    WRONG_SAMPLE_COUNT = "wrong_sample_count"
    EMPTY_SAMPLE = "empty_sample"
    NLI_SCORING_FAILED = "nli_scoring_failed"
    CLUSTERING_FAILED = "clustering_failed"
    INCOMPATIBLE_COMPONENT_OUTPUT = "incompatible_component_output"


_MESSAGES = {
    ReasonCode.INVALID_QUESTION: "The question must be non-empty text.",
    ReasonCode.PRIMARY_GENERATION_FAILED: "The model could not generate an answer.",
    ReasonCode.EMPTY_PRIMARY_ANSWER: "The model produced an empty answer.",
    ReasonCode.SAMPLING_FAILED: "The comparison answers could not be generated.",
    ReasonCode.WRONG_SAMPLE_COUNT: "The wrong number of comparison answers was produced.",
    ReasonCode.EMPTY_SAMPLE: "A comparison answer was empty.",
    ReasonCode.NLI_SCORING_FAILED: "The answers could not be compared.",
    ReasonCode.CLUSTERING_FAILED: "The compared answers could not be grouped.",
    ReasonCode.INCOMPATIBLE_COMPONENT_OUTPUT: "Pipeline components produced inconsistent output.",
}

# Expected runtime/model-output failures. Anything else is treated as a bug.
_EXPECTED_FAILURES: tuple[type[BaseException], ...] = (
    GenerationError,
    PromptError,
    NLIError,
    SemanticClusteringError,
    ValueError,
    RuntimeError,
    MemoryError,
)


class Stage:
    INPUT = "input"
    PRIMARY_GENERATION = "primary_generation"
    SAMPLING = "sampling"
    NLI = "nli"
    CLUSTERING = "clustering"


_STAGES = frozenset(
    {Stage.INPUT, Stage.PRIMARY_GENERATION, Stage.SAMPLING, Stage.NLI, Stage.CLUSTERING}
)


# --- configuration --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """The existing component configurations plus the versions the analysis expects.

    The samples use the generator's prompt, so ``primary.prompt`` is the prompt
    for both; the sampled prompt is verified at run time.
    """

    primary: PrimaryGenerationConfig = field(default_factory=PrimaryGenerationConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    nli: NLIConfig = field(default_factory=NLIConfig)
    expected_prompt_version: str = CONCISE_SHORT_ANSWER_V1
    expected_sample_count: int = PRODUCTION_SAMPLE_COUNT
    equivalence_rule_version: str = EQUIVALENCE_RULE_VERSION
    clustering_algorithm_version: str = CLUSTERING_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.primary, PrimaryGenerationConfig):
            raise AnalysisError("primary must be a PrimaryGenerationConfig")
        if not isinstance(self.sampling, SamplingConfig):
            raise AnalysisError("sampling must be a SamplingConfig")
        if not isinstance(self.nli, NLIConfig):
            raise AnalysisError("nli must be an NLIConfig")
        if self.primary.prompt.prompt_version != self.expected_prompt_version:
            raise AnalysisError(
                f"primary prompt {self.primary.prompt.prompt_version!r} is not the expected "
                f"{self.expected_prompt_version!r}"
            )
        if self.primary.max_new_tokens != self.sampling.max_new_tokens:
            raise AnalysisError("primary and sampling max_new_tokens differ")
        if self.expected_sample_count != PRODUCTION_SAMPLE_COUNT:
            raise AnalysisError(f"expected_sample_count must be {PRODUCTION_SAMPLE_COUNT}")
        if self.sampling.num_samples != PRODUCTION_SAMPLE_COUNT:
            raise AnalysisError(f"sampling.num_samples must be {PRODUCTION_SAMPLE_COUNT}")
        if not _COMMIT_SHA.fullmatch(self.nli.revision):
            raise AnalysisError("NLI revision must be a full pinned commit SHA")
        if self.equivalence_rule_version != EQUIVALENCE_RULE_VERSION:
            raise AnalysisError(
                f"equivalence rule {self.equivalence_rule_version!r} is not the implemented "
                f"{EQUIVALENCE_RULE_VERSION!r}"
            )
        if self.clustering_algorithm_version != CLUSTERING_ALGORITHM_VERSION:
            raise AnalysisError(
                f"clustering algorithm {self.clustering_algorithm_version!r} is not the "
                f"implemented {CLUSTERING_ALGORITHM_VERSION!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary": asdict(self.primary),
            "sampling": self.sampling.to_dict(),
            "nli": self.nli.to_dict(),
            "expected_prompt_version": self.expected_prompt_version,
            "expected_sample_count": self.expected_sample_count,
            "equivalence_rule_version": self.equivalence_rule_version,
            "clustering_algorithm_version": self.clustering_algorithm_version,
        }


def analysis_id_payload(
    config: AnalysisConfig, question: str, fingerprint: ExecutionFingerprint
) -> dict[str, Any]:
    """The exact object hashed by :func:`compute_analysis_id`.

    Included: analysis schema version, analysis pipeline version, the exact
    question, the prompt version and both exact chat messages, the full
    primary, sampling (including seed) and NLI configurations (model IDs,
    revisions, devices, dtypes), the equivalence-rule and clustering-algorithm
    versions, and the complete execution fingerprint. Excluded: timings,
    generated outputs, timestamps, random identifiers and local paths.
    """
    if not isinstance(fingerprint, ExecutionFingerprint):
        raise AnalysisError("fingerprint must be an ExecutionFingerprint")
    return {
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_pipeline_version": fingerprint.analysis_pipeline_version,
        "question": question,
        "prompt": config.primary.prompt.build(question).to_dict(),
        "config": config.to_dict(),
        "execution_fingerprint": fingerprint.to_dict(),
    }


def compute_analysis_id(
    config: AnalysisConfig, question: str, fingerprint: ExecutionFingerprint
) -> str:
    """SHA-256 hex digest of the canonical JSON of :func:`analysis_id_payload`."""
    payload = analysis_id_payload(config, question, fingerprint)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- results ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnalysisTimings:
    """Wall-clock seconds from the analyzer's timer; ``None`` for stages not reached.

    ``total_seconds`` includes orchestration overhead, so it is not exactly the
    sum of the stages.
    """

    primary_generation_seconds: float | None = None
    sampling_seconds: float | None = None
    nli_seconds: float | None = None
    clustering_seconds: float | None = None
    total_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AnalysisError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise AnalysisError(f"{name} must be finite and non-negative, got {value!r}")

    def is_complete(self) -> bool:
        return all(getattr(self, name) is not None for name in self.__dataclass_fields__)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class CompleteAnalysis:
    """All component outputs for one question. Complete does not mean correct."""

    schema_version: str
    analysis_id: str
    question: str
    config: AnalysisConfig
    fingerprint: ExecutionFingerprint
    model: ModelMetadata
    prompt: PromptRecord
    primary: GeneratedAnswer
    samples: SampleSet
    nli: DirectedScoringResult
    clustering: SemanticClusteringResult
    timings: AnalysisTimings

    @property
    def status(self) -> str:
        return "complete"

    def __post_init__(self) -> None:
        if self.schema_version != ANALYSIS_SCHEMA_VERSION:
            raise AnalysisError(f"unknown schema_version {self.schema_version!r}")
        if not self.timings.is_complete():
            raise AnalysisError("a complete analysis needs every timing")
        if self.analysis_id != compute_analysis_id(self.config, self.question, self.fingerprint):
            raise AnalysisError("analysis_id does not match the configuration and question")
        if self.prompt != self.primary.prompt or self.model != self.primary.model:
            raise AnalysisError("top-level prompt or model differs from the primary result")
        try:
            _check_primary(self.config, self.question, self.primary)
            _check_samples(self.config, self.primary, self.samples)
            _check_nli(self.config, self.question, self.primary, self.samples, self.nli)
            _check_clustering(self.nli, self.clustering)
        except _Rejected as exc:
            raise AnalysisError(f"inconsistent complete analysis: {exc.detail}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "schema_version": self.schema_version,
            "analysis_id": self.analysis_id,
            "status": self.status,
            "question": self.question,
            "config": self.config.to_dict(),
            "execution_fingerprint": self.fingerprint.to_dict(),
            "model": {**asdict(self.model), "eos_token_ids": list(self.model.eos_token_ids)},
            "prompt": self.prompt.to_dict(),
            "primary": self.primary.to_dict(),
            "samples": self.samples.to_dict(),
            "nli": self.nli.to_dict(),
            "clustering": self.clustering.to_dict(),
            "timings": self.timings.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CannotAnalyze:
    """The "Can't tell" result: the pipeline could not produce a complete analysis.

    This is an operational state, not an uncertainty score. Only validated
    outputs from stages that finished are included. No exception text, stack
    traces or local paths are serialized.
    """

    schema_version: str
    analysis_id: str | None
    question: str | None
    config: AnalysisConfig
    fingerprint: ExecutionFingerprint
    reason_code: str
    message: str
    failed_stage: str
    primary: GeneratedAnswer | None
    samples: SampleSet | None
    nli: DirectedScoringResult | None
    timings: AnalysisTimings

    @property
    def status(self) -> str:
        return "cant_tell"

    def __post_init__(self) -> None:
        if self.schema_version != ANALYSIS_SCHEMA_VERSION:
            raise AnalysisError(f"unknown schema_version {self.schema_version!r}")
        if self.reason_code not in _MESSAGES:
            raise AnalysisError(f"unknown reason_code {self.reason_code!r}")
        if self.failed_stage not in _STAGES:
            raise AnalysisError(f"unknown failed_stage {self.failed_stage!r}")
        if not isinstance(self.config, AnalysisConfig):
            raise AnalysisError("config must be an AnalysisConfig")
        if not isinstance(self.fingerprint, ExecutionFingerprint):
            raise AnalysisError("fingerprint must be an ExecutionFingerprint")
        invalid = self.reason_code == ReasonCode.INVALID_QUESTION
        if invalid != (self.question is None) or invalid != (self.analysis_id is None):
            raise AnalysisError("only an invalid question has no question and no analysis_id")
        if self.question is not None and self.analysis_id != compute_analysis_id(
            self.config, self.question, self.fingerprint
        ):
            raise AnalysisError("analysis_id does not match the configuration and question")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "analysis_id": self.analysis_id,
            "status": self.status,
            "question": self.question,
            "config": self.config.to_dict(),
            "execution_fingerprint": self.fingerprint.to_dict(),
            "reason_code": self.reason_code,
            "message": self.message,
            "failed_stage": self.failed_stage,
            "primary": None if self.primary is None else self.primary.to_dict(),
            "samples": None if self.samples is None else self.samples.to_dict(),
            "nli": None if self.nli is None else self.nli.to_dict(),
            "timings": self.timings.to_dict(),
        }


AnalysisResult = CompleteAnalysis | CannotAnalyze


# --- consistency checks ---------------------------------------------------------------------


class _Rejected(Exception):
    """Component output failed a cross-component check (an expected failure)."""

    def __init__(self, reason_code: str, detail: str, message: str | None = None) -> None:
        super().__init__(detail)
        self.reason_code = reason_code
        self.detail = detail
        self.message = message or _MESSAGES[reason_code]


def _incompatible(detail: str) -> _Rejected:
    return _Rejected(ReasonCode.INCOMPATIBLE_COMPONENT_OUTPUT, detail)


def _check_primary(config: AnalysisConfig, question: str, primary: GeneratedAnswer) -> None:
    if not isinstance(primary, GeneratedAnswer):
        raise _incompatible("primary generation did not return a GeneratedAnswer")
    if primary.question != question:
        raise _incompatible("primary question differs from the requested question")
    if primary.prompt != config.primary.prompt.build(question):
        raise _incompatible("primary prompt differs from the configured prompt")
    if primary.config != config.primary:
        raise _incompatible("primary result config differs from the analysis config")
    if (primary.model.model_name, primary.model.revision) != (
        config.primary.model_name,
        config.primary.revision,
    ):
        raise _incompatible("primary model identity differs from the configuration")
    if extract_basic_token_features(primary) != primary.basic_token_features:
        raise _incompatible("primary token features disagree with its token statistics")
    if not primary.answer_text.strip():
        raise _Rejected(ReasonCode.EMPTY_PRIMARY_ANSWER, "primary answer text is blank")


def _check_samples(config: AnalysisConfig, primary: GeneratedAnswer, samples: SampleSet) -> None:
    if not isinstance(samples, SampleSet):
        raise _incompatible("sampling did not return a SampleSet")
    if len(samples.samples) != PRODUCTION_SAMPLE_COUNT:
        raise _Rejected(
            ReasonCode.WRONG_SAMPLE_COUNT,
            f"expected {PRODUCTION_SAMPLE_COUNT} samples, got {len(samples.samples)}",
        )
    if [s.sample_index for s in samples.samples] != list(range(PRODUCTION_SAMPLE_COUNT)):
        raise _incompatible("sample indices are not exactly 0..4 in order")
    if samples.config != config.sampling:
        raise _incompatible("sample set config differs from the analysis config")
    if samples.question != primary.question:
        raise _incompatible("sample question differs from the primary question")
    if samples.prompt != primary.prompt or samples.prompt_text != primary.prompt_text:
        raise _incompatible("sample prompt differs from the primary prompt")
    if samples.prompt_token_ids != primary.prompt_token_ids:
        raise _incompatible("sample prompt tokens differ from the primary prompt tokens")
    if samples.model != primary.model:
        raise _incompatible("sample model identity differs from the primary model")
    for sample in samples.samples:
        if not sample.text.strip():
            raise _Rejected(
                ReasonCode.EMPTY_SAMPLE,
                f"sample {sample.sample_index} is empty",
                f"Comparison answer {sample.sample_index} was empty.",
            )


def _nli_answers(primary: GeneratedAnswer, samples: SampleSet) -> list[NLIAnswer]:
    """Exact IDs and texts; nothing is trimmed or rewritten."""
    return [NLIAnswer(PRIMARY_ANSWER_ID, primary.answer_text, AnswerKind.PRIMARY, None)] + [
        NLIAnswer(SAMPLE_ANSWER_IDS[s.sample_index], s.text, AnswerKind.SAMPLE, s.sample_index)
        for s in samples.samples
    ]


def _check_nli(
    config: AnalysisConfig,
    question: str,
    primary: GeneratedAnswer,
    samples: SampleSet,
    nli: DirectedScoringResult,
) -> None:
    if not isinstance(nli, DirectedScoringResult):
        raise _incompatible("NLI scoring did not return a DirectedScoringResult")
    if nli.question != question:
        raise _incompatible("NLI question differs from the requested question")
    if list(nli.answers) != _nli_answers(primary, samples):
        raise _incompatible("NLI answer IDs, kinds or texts differ from the generated answers")
    if (nli.model_id, nli.revision, nli.config) != (
        config.nli.model_id,
        config.nli.revision,
        config.nli,
    ):
        raise _incompatible("NLI model identity or config differs from the configuration")
    n = len(nli.answers)
    keys = {(p.source_answer_id, p.target_answer_id) for p in nli.pairs}
    if len(nli.pairs) != n * (n - 1) or len(keys) != n * (n - 1):
        raise _incompatible(f"expected {n * (n - 1)} unique directed pairs")


def _check_clustering(nli: DirectedScoringResult, clustering: SemanticClusteringResult) -> None:
    if not isinstance(clustering, SemanticClusteringResult):
        raise _incompatible("clustering did not return a SemanticClusteringResult")
    if (clustering.rule_version, clustering.algorithm_version) != (
        EQUIVALENCE_RULE_VERSION,
        CLUSTERING_ALGORITHM_VERSION,
    ):
        raise _incompatible("clustering versions differ from the implemented versions")
    if clustering.sample_answer_ids != SAMPLE_ANSWER_IDS:
        raise _incompatible("clustering sample IDs are not sample-0..sample-4")
    members = [m for c in clustering.clusters for m in c.sample_answer_ids]
    if sorted(members) != sorted(SAMPLE_ANSWER_IDS) or len(members) != len(set(members)):
        raise _incompatible("clusters do not contain every sample exactly once")
    if PRIMARY_ANSWER_ID in members:
        raise _incompatible("the primary answer appears in a sample cluster")
    sizes = [c.size for c in clustering.clusters]
    if sizes != [len(c.sample_answer_ids) for c in clustering.clusters]:
        raise _incompatible("cluster sizes do not match their members")
    try:
        expected_features = semantic_features_from_sizes(sizes)
    except SemanticClusteringError as exc:
        raise _incompatible("cluster sizes are invalid") from exc
    if clustering.features != expected_features:
        raise _incompatible("semantic features do not match the sample clusters")
    pairs = {(p.source_answer_id, p.target_answer_id): p for p in nli.pairs}
    for e in clustering.evidence:
        forward = pairs.get((e.first_answer_id, e.second_answer_id))
        backward = pairs.get((e.second_answer_id, e.first_answer_id))
        if forward is None or backward is None:
            raise _incompatible("clustering evidence refers to pairs not in the NLI result")
        if (
            e.first_to_second_entailment_probability,
            e.second_to_first_entailment_probability,
            e.first_to_second_label,
            e.second_to_first_label,
        ) != (
            forward.entailment_probability,
            backward.entailment_probability,
            forward.argmax_label,
            backward.argmax_label,
        ):
            raise _incompatible("clustering evidence does not match the NLI result")


def _ensure_json_safe(value: Any, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise AnalysisError(f"{path}: non-string key {key!r}")
            _ensure_json_safe(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _ensure_json_safe(item, f"{path}[{i}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise AnalysisError(f"{path}: non-finite number {value!r}")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise AnalysisError(f"{path}: value of type {type(value).__name__} is not JSON-safe")


# --- analyzer -------------------------------------------------------------------------------


class PrimaryGenerator(Protocol):
    @property
    def config(self) -> PrimaryGenerationConfig: ...

    @property
    def metadata(self) -> ModelMetadata: ...

    def generate(self, question: str) -> GeneratedAnswer: ...


class DirectedScorer(Protocol):
    @property
    def config(self) -> NLIConfig: ...

    def score_all_directed(
        self, question: str, answers: list[NLIAnswer]
    ) -> DirectedScoringResult: ...


Sampler = Callable[[str, SamplingConfig], SampleSet]
Clusterer = Callable[[DirectedScoringResult], SemanticClusteringResult]


class SecondLookAnalyzer:
    """Runs the full analysis with already loaded components."""

    def __init__(
        self,
        generator: PrimaryGenerator,
        scorer: DirectedScorer,
        config: AnalysisConfig,
        *,
        fingerprint: ExecutionFingerprint,
        sampler: Sampler | None = None,
        clusterer: Clusterer = cluster_samples,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(config, AnalysisConfig):
            raise AnalysisError("config must be an AnalysisConfig")
        if generator.config != config.primary:
            raise AnalysisError("the generator's config differs from config.primary")
        if scorer.config != config.nli:
            raise AnalysisError("the NLI scorer's config differs from config.nli")
        if not isinstance(fingerprint, ExecutionFingerprint):
            raise AnalysisError("fingerprint must be an ExecutionFingerprint")
        if fingerprint.analysis_pipeline_version != ANALYSIS_PIPELINE_VERSION:
            raise AnalysisError(
                f"fingerprint pipeline {fingerprint.analysis_pipeline_version!r} is not the "
                f"implemented {ANALYSIS_PIPELINE_VERSION!r}"
            )
        if fingerprint.device_names != {config.primary.device, config.nli.device}:
            raise AnalysisError("fingerprint devices differ from the configured devices")
        if sampler is None:
            if not isinstance(generator, QwenGenerator):
                raise AnalysisError("a sampler is required unless the generator is a QwenGenerator")
            qwen = generator

            def default_sampler(question: str, sampling: SamplingConfig) -> SampleSet:
                return generate_samples(qwen, question, sampling)

            sampler = default_sampler
        self._generator = generator
        self._scorer = scorer
        self._config = config
        self._fingerprint = fingerprint
        self._sampler = sampler
        self._clusterer = clusterer
        self._timer = timer

    @property
    def config(self) -> AnalysisConfig:
        return self._config

    @property
    def fingerprint(self) -> ExecutionFingerprint:
        return self._fingerprint

    @classmethod
    def load(cls, config: AnalysisConfig, cache_dir: str | os.PathLike[str]) -> SecondLookAnalyzer:
        """Load both pinned models from ``cache_dir`` once, offline (nothing is downloaded).

        The execution fingerprint is captured after loading, so the loaders'
        own failures (such as CUDA being unavailable) surface unchanged.
        """
        generator = QwenGenerator.load(config.primary, cache_dir, local_files_only=True)
        scorer = NLIScorer.load(config.nli, cache_dir)
        try:
            fingerprint = capture_execution_fingerprint({config.primary.device, config.nli.device})
        except FingerprintError as exc:
            raise AnalysisError(f"could not fingerprint the runtime: {exc}") from exc
        return cls(generator, scorer, config, fingerprint=fingerprint)

    def _now(self) -> float:
        value = self._timer()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnalysisError("timer returned a non-number")
        if not math.isfinite(value):
            raise AnalysisError(f"timer returned a non-finite value {value!r}")
        return float(value)

    def analyze(self, question: str) -> AnalysisResult:
        """Analyze one question. Never returns partial semantic features."""
        start = self._now()
        stage_seconds: dict[str, float] = {}
        state: dict[str, Any] = {"primary": None, "samples": None, "nli": None}

        def timings() -> AnalysisTimings:
            return AnalysisTimings(
                primary_generation_seconds=stage_seconds.get(Stage.PRIMARY_GENERATION),
                sampling_seconds=stage_seconds.get(Stage.SAMPLING),
                nli_seconds=stage_seconds.get(Stage.NLI),
                clustering_seconds=stage_seconds.get(Stage.CLUSTERING),
                total_seconds=self._now() - start,
            )

        valid_question = isinstance(question, str) and bool(question.strip())
        if valid_question:
            try:
                question.encode("utf-8")  # lone surrogates cannot be hashed or stored
            except UnicodeEncodeError:
                valid_question = False

        def cant_tell(stage: str, reason: str, message: str | None = None) -> CannotAnalyze:
            result = CannotAnalyze(
                schema_version=ANALYSIS_SCHEMA_VERSION,
                analysis_id=(
                    compute_analysis_id(self._config, question, self._fingerprint)
                    if valid_question
                    else None
                ),
                question=question if valid_question else None,
                config=self._config,
                fingerprint=self._fingerprint,
                reason_code=reason,
                message=message or _MESSAGES[reason],
                failed_stage=stage,
                primary=state["primary"],
                samples=state["samples"],
                nli=state["nli"],
                timings=timings(),
            )
            _ensure_json_safe(result.to_dict())
            return result

        def run(stage: str, failure_reason: str, call: Callable[[], Any]) -> Any:
            t0 = self._now()
            try:
                return call()
            except AnalysisError:
                raise
            except _EXPECTED_FAILURES as exc:
                if isinstance(exc, EmptyAnswerError) and stage == Stage.PRIMARY_GENERATION:
                    raise _Rejected(ReasonCode.EMPTY_PRIMARY_ANSWER, str(exc)) from exc
                raise _Rejected(failure_reason, f"{type(exc).__name__}") from exc
            except Exception as exc:
                raise AnalysisError(
                    f"unexpected {type(exc).__name__} in stage {stage!r}: {exc}"
                ) from exc
            finally:
                stage_seconds[stage] = self._now() - t0

        if not valid_question:
            return cant_tell(Stage.INPUT, ReasonCode.INVALID_QUESTION)

        stage = Stage.PRIMARY_GENERATION
        try:
            primary = run(
                stage,
                ReasonCode.PRIMARY_GENERATION_FAILED,
                lambda: self._generator.generate(question),
            )
            _check_primary(self._config, question, primary)
            state["primary"] = primary

            stage = Stage.SAMPLING
            samples = run(
                stage,
                ReasonCode.SAMPLING_FAILED,
                lambda: self._sampler(question, self._config.sampling),
            )
            _check_samples(self._config, primary, samples)
            state["samples"] = samples

            stage = Stage.NLI
            answers = _nli_answers(primary, samples)
            nli = run(
                stage,
                ReasonCode.NLI_SCORING_FAILED,
                lambda: self._scorer.score_all_directed(question, answers),
            )
            _check_nli(self._config, question, primary, samples, nli)
            state["nli"] = nli

            stage = Stage.CLUSTERING
            clustering = run(stage, ReasonCode.CLUSTERING_FAILED, lambda: self._clusterer(nli))
            _check_clustering(nli, clustering)
        except _Rejected as rejected:
            return cant_tell(stage, rejected.reason_code, rejected.message)

        result = CompleteAnalysis(
            schema_version=ANALYSIS_SCHEMA_VERSION,
            analysis_id=compute_analysis_id(self._config, question, self._fingerprint),
            question=question,
            config=self._config,
            fingerprint=self._fingerprint,
            model=primary.model,
            prompt=primary.prompt,
            primary=primary,
            samples=samples,
            nli=nli,
            clustering=clustering,
            timings=timings(),
        )
        _ensure_json_safe(result.to_dict())
        return result
