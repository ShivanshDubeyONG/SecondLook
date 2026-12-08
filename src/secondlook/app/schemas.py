"""Pydantic models of the versioned API schemas (``docs/API_CONTRACT.md``).

Field names come from the engine; see the contract for their meaning. Every model forbids
unknown fields and validates strictly, and :class:`AppResult` checks the cross-field invariants
of contract section 5.5, so a result that breaks them can be neither returned nor stored.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from secondlook import live_risk as lr
from secondlook import state_policy as sp
from secondlook.primary_relationship import PRIMARY_RELATIONSHIPS

_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("must be finite")
    return value


def _pattern(regex: re.Pattern[str], what: str) -> AfterValidator:
    def check(value: str) -> str:
        if not regex.fullmatch(value):
            raise ValueError(f"must be {what}")
        return value

    return AfterValidator(check)


Finite = Annotated[float, AfterValidator(_finite)]
NonNegative = Annotated[float, AfterValidator(_finite), Field(ge=0.0)]
Probability = Annotated[float, AfterValidator(_finite), Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]
RecordId = Annotated[str, _pattern(_HEX32, "32 lowercase hexadecimal characters")]
Sha256 = Annotated[str, _pattern(_HEX64, "a lowercase SHA-256 hex digest")]
Timestamp = Annotated[str, _pattern(_TIMESTAMP, "a UTC timestamp YYYY-MM-DDTHH:MM:SS.mmmZ")]

RiskState = Literal["consistent", "uncertain", "high_risk", "not_assessed"]
AssessedState = Literal["consistent", "uncertain", "high_risk"]
AnalysisStatus = Literal["complete", "cant_tell"]
FailedStage = Literal["input", "primary_generation", "sampling", "nli", "clustering"]
EngineReasonCode = Literal[
    "invalid_question",
    "primary_generation_failed",
    "empty_primary_answer",
    "sampling_failed",
    "wrong_sample_count",
    "empty_sample",
    "nli_scoring_failed",
    "clustering_failed",
    "incompatible_component_output",
]
OffsetsUnavailableReason = Literal[
    "offsets_unsupported", "reencoded_ids_mismatch", "offset_count_mismatch", "invalid_offset_spans"
]
Relationship = Literal[
    "in_largest_cluster", "in_smaller_cluster", "partial_equivalence_only", "no_equivalent_sample"
]
SampleAnswerId = Literal["sample-0", "sample-1", "sample-2", "sample-3", "sample-4"]
ComponentStatus = Literal["loading", "ready", "unavailable"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# --- application result ------------------------------------------------------------------------


class State(Schema):
    risk_state: RiskState
    ui_label: str

    @model_validator(mode="after")
    def _label(self) -> State:
        if self.ui_label != sp.UI_LABELS[self.risk_state]:
            raise ValueError("ui_label differs from the frozen label of the state")
        return self


class Assessment(Schema):
    assessed: bool
    not_assessed_reason: Literal["pipeline_failure", "risk_failure"] | None
    reason_code: EngineReasonCode | Literal["risk_failure"] | None
    failed_stage: FailedStage | None
    message: str | None


class TokenOnlyFeatures(Schema):
    mean_nll: NonNegative
    negative_logprob_p10: NonNegative
    mean_token_entropy: NonNegative
    answer_token_count: Annotated[float, Field(ge=1.0)]


class Risk(Schema):
    method: Literal["token_only"]
    score: Literal["combiner_raw_logit"]
    feature_order: list[str]
    feature_values: TokenOnlyFeatures
    z: Finite
    estimated_risk_of_incorrect_answer: Probability
    consistent_threshold_z: Finite
    high_risk_threshold_z: Finite
    dominant_cluster_share: Annotated[float, AfterValidator(_finite), Field(gt=0.0, le=1.0)]
    agreement_guard_met: bool

    @model_validator(mode="after")
    def _consistent(self) -> Risk:
        if tuple(self.feature_order) != lr.FEATURE_ORDER:
            raise ValueError("feature_order differs from the frozen order")
        if self.agreement_guard_met != (self.dominant_cluster_share == sp.AGREEMENT_SHARE):
            raise ValueError("agreement_guard_met disagrees with dominant_cluster_share")
        return self


class TokenAlternative(Schema):
    token_id: Count
    token_text: str
    probability: Probability
    log_probability: Annotated[float, AfterValidator(_finite), Field(le=0.0)]
    is_special_token: bool


class Token(Schema):
    generation_index: Count
    token_id: Count
    token_text: str
    is_special_token: bool
    char_start: Count | None
    char_end: Count | None
    selected_probability: Probability
    selected_log_probability: Annotated[float, AfterValidator(_finite), Field(le=0.0)]
    surprisal: NonNegative
    entropy: NonNegative
    vocab_tail_probability_mass: Probability
    top_alternatives: list[TokenAlternative]

    @model_validator(mode="after")
    def _span(self) -> Token:
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be null")
        if (
            self.char_start is not None
            and self.char_end is not None
            and (self.char_end < self.char_start)
        ):
            raise ValueError("char_end precedes char_start")
        return self


class BasicTokenFeatures(Schema):
    mean_nll: NonNegative
    logprob_p10: Annotated[float, AfterValidator(_finite), Field(le=0.0)]
    mean_token_entropy: NonNegative
    answer_token_count: Annotated[int, Field(ge=1)]
    minimum_selected_probability_diagnostic: Probability
    is_truncated: bool


class Answer(Schema):
    text: str
    stopped_on_eos: bool
    is_truncated: bool
    character_offsets_available: bool
    character_offsets_unavailable_reason: OffsetsUnavailableReason | None
    tokens: list[Token]
    basic_token_features: BasicTokenFeatures

    @model_validator(mode="after")
    def _offsets(self) -> Answer:
        if self.is_truncated == self.stopped_on_eos:
            raise ValueError("is_truncated must be the opposite of stopped_on_eos")
        if self.character_offsets_available == (
            self.character_offsets_unavailable_reason is not None
        ):
            raise ValueError("an unavailable reason is given exactly when offsets are unavailable")
        for token in self.tokens:
            if token.char_end is not None and token.char_end > len(self.text):
                raise ValueError("a character span lies outside the answer text")
            if not self.character_offsets_available and token.char_start is not None:
                raise ValueError("a span is set although offsets are unavailable")
        return self


class Sample(Schema):
    sample_answer_id: SampleAnswerId
    sample_index: Annotated[int, Field(ge=0, le=4)]
    text: str
    stopped_on_eos: bool
    is_truncated: bool

    @model_validator(mode="after")
    def _ids(self) -> Sample:
        if self.sample_answer_id != f"sample-{self.sample_index}":
            raise ValueError("sample_answer_id differs from sample_index")
        if self.is_truncated == self.stopped_on_eos:
            raise ValueError("is_truncated must be the opposite of stopped_on_eos")
        return self


class Cluster(Schema):
    cluster_index: Count
    sample_answer_ids: list[SampleAnswerId]
    size: Annotated[int, Field(ge=1)]


class SemanticFeatures(Schema):
    sample_semantic_entropy: NonNegative
    dominant_cluster_share: Annotated[float, AfterValidator(_finite), Field(gt=0.0, le=1.0)]
    cluster_count: Annotated[int, Field(ge=1)]
    sample_count: Annotated[int, Field(ge=1)]


class EquivalenceEvidence(Schema):
    first_answer_id: str
    second_answer_id: str
    first_to_second_entailment_probability: Probability
    second_to_first_entailment_probability: Probability
    first_to_second_label: Literal["contradiction", "entailment", "neutral"]
    second_to_first_label: Literal["contradiction", "entailment", "neutral"]
    is_equivalent: bool
    rule_version: str


class PrimaryRelationship(Schema):
    primary_relationship: Relationship
    primary_equivalent_sample_count: Count
    primary_matches_largest_cluster: bool
    equivalent_sample_ids: list[SampleAnswerId]
    fully_matching_cluster_indices: list[Count]
    evidence: list[EquivalenceEvidence]


class Semantic(Schema):
    rule_version: str
    algorithm_version: str
    clusters: list[Cluster]
    features: SemanticFeatures
    evidence: list[EquivalenceEvidence]
    primary_relationship: PrimaryRelationship


class Timings(Schema):
    primary_generation_seconds: NonNegative | None
    sampling_seconds: NonNegative | None
    nli_seconds: NonNegative | None
    clustering_seconds: NonNegative | None
    total_seconds: NonNegative | None


class ArtifactHashes(Schema):
    artifact_sha256: Sha256
    file_sha256: Sha256


class RiskArtifacts(Schema):
    combiner: ArtifactHashes
    calibrator: ArtifactHashes
    state_policy: ArtifactHashes
    combiner_protocol_id: Sha256
    calibration_protocol_id: Sha256
    calibration_run_id: Sha256


class ModelVersion(Schema):
    model_name: str
    revision: str
    dtype: str


class PrimaryGenerationVersion(Schema):
    max_new_tokens: Annotated[int, Field(ge=1)]
    num_alternatives: Annotated[int, Field(ge=1)]


class SamplingVersion(Schema):
    num_samples: Annotated[int, Field(ge=1)]
    seed: int
    temperature: Finite
    top_p: Finite
    top_k: Annotated[int, Field(ge=1)]
    repetition_penalty: Finite
    max_new_tokens: Annotated[int, Field(ge=1)]


class NLIVersion(Schema):
    model_id: str
    revision: str
    dtype: str


class Device(Schema):
    device: str
    gpu_name: str | None


class Runtime(Schema):
    python_version: str
    torch_version: str
    transformers_version: str
    tokenizers_version: str
    cuda_runtime: str | None
    devices: list[Device]


class Versions(Schema):
    app_version: str
    analysis_schema_version: str
    analysis_pipeline_version: str
    live_risk_version: str
    model: ModelVersion
    prompt_version: str
    primary_generation: PrimaryGenerationVersion
    sampling: SamplingVersion
    nli: NLIVersion
    risk_artifacts: RiskArtifacts
    runtime: Runtime


class AppResult(Schema):
    """``secondlook.app_result.v1``: the curated result of one analysis."""

    schema_version: Literal["secondlook.app_result.v1"]
    record_id: RecordId | None
    saved: bool
    created_at: Timestamp
    analysis_id: Sha256 | None
    analysis_status: AnalysisStatus
    question: str | None
    state: State
    assessment: Assessment
    risk: Risk | None
    answer: Answer | None
    samples: list[Sample] | None
    semantic: Semantic | None
    timings: Timings
    versions: Versions

    @model_validator(mode="after")
    def _invariants(self) -> AppResult:
        state, a = self.state.risk_state, self.assessment
        if self.saved != (self.record_id is not None):
            raise ValueError("saved must be true exactly when record_id is set")
        if (self.analysis_id is None) != (self.question is None):
            raise ValueError("analysis_id and question are null together")
        if a.assessed != (state != sp.NOT_ASSESSED) or a.assessed != (self.risk is not None):
            raise ValueError("a state is assessed exactly when a risk is present")
        if self.analysis_status == "cant_tell":
            if state != sp.NOT_ASSESSED or self.semantic is not None:
                raise ValueError("a cant_tell analysis is not assessed and has no clusters")
            if a.not_assessed_reason != "pipeline_failure" or a.reason_code in (
                None,
                "risk_failure",
            ):
                raise ValueError("a cant_tell analysis carries the engine's reason")
            if a.failed_stage is None or a.message is None:
                raise ValueError("a cant_tell analysis carries the failed stage and message")
        else:
            if self.answer is None or self.samples is None or self.semantic is None:
                raise ValueError("a complete analysis has an answer, samples and clusters")
            if self.question is None:
                raise ValueError("a complete analysis has a question")
            if state == sp.NOT_ASSESSED:
                if (a.not_assessed_reason, a.reason_code) != ("risk_failure", "risk_failure"):
                    raise ValueError("a complete analysis is not assessed only for risk_failure")
            elif a.not_assessed_reason is not None or a.reason_code is not None:
                raise ValueError("an assessed result has no failure reason")
            if a.failed_stage is not None:
                raise ValueError("a complete analysis has no failed stage")
        if self.risk is not None:
            r = self.risk
            consistent = r.z <= r.consistent_threshold_z and r.agreement_guard_met
            high = r.z >= r.high_risk_threshold_z
            expected = sp.CONSISTENT if consistent else sp.HIGH_RISK if high else sp.UNCERTAIN
            if consistent and high:
                raise ValueError("a risk falls in two states")
            if state != expected:
                raise ValueError("the state does not follow from the risk and thresholds")
            if self.semantic is not None and (
                r.dominant_cluster_share != self.semantic.features.dominant_cluster_share
            ):
                raise ValueError("the risk and the clusters disagree on the dominant share")
        if self.semantic is not None:
            rel = self.semantic.primary_relationship
            if rel.primary_relationship not in PRIMARY_RELATIONSHIPS:
                raise ValueError("unknown primary relationship")
        return self


# --- requests -----------------------------------------------------------------------------------


class AnalyzeRequest(Schema):
    question: str
    save: bool = False


# --- other responses ----------------------------------------------------------------------------


class ErrorBody(Schema):
    code: str
    message: str


class ErrorResponse(Schema):
    error: ErrorBody


class Health(Schema):
    status: Literal["alive"]
    app_version: str


class ReadyComponents(Schema):
    risk_artifacts: ComponentStatus
    models: ComponentStatus
    history: Literal["ready", "unavailable"]


class Ready(Schema):
    status: ComponentStatus
    busy: bool
    reason_code: (
        Literal[
            "risk_artifacts_invalid",
            "frozen_config_mismatch",
            "models_not_cached",
            "model_load_failed",
        ]
        | None
    )
    message: str
    components: ReadyComponents


class HistorySummary(Schema):
    record_id: RecordId
    created_at: Timestamp
    question: str | None
    answer_text: str | None
    analysis_status: AnalysisStatus
    risk_state: RiskState
    ui_label: str
    estimated_risk_of_incorrect_answer: Probability | None


class HistoryList(Schema):
    schema_version: Literal["secondlook.app_history.v1"]
    retention_limit: int
    records: list[HistorySummary]


class DeleteAll(Schema):
    deleted: Count


class AboutState(Schema):
    risk_state: RiskState
    ui_label: str
    description: str


class EvaluationState(Schema):
    records: Count
    correct: Count
    incorrect: Count
    ambiguous: Count
    observed_error_rate: Probability
    error_rate_ci95: list[Probability]
    promise: str | None
    bound: Probability | None
    promise_met: bool | None
    observation: str


class EvaluationContext(Schema):
    source: str
    report_sha256: Sha256
    final_test_run_id: Sha256
    records: Count
    determinate: Count
    states: dict[AssessedState, EvaluationState]
    caveats: list[str]


class Honesty(Schema):
    tagline: str
    risk_label: str
    risk_help: str
    token_caption: str
    alternatives_label: str
    agreement_note: str
    limitations: list[str]


class ExperimentPrimary(Schema):
    model_id: str
    revision: str
    dtype: str
    prompt_version: str
    decoding: str
    max_new_tokens: int
    num_alternatives: int


class ExperimentNLI(Schema):
    model_id: str
    revision: str
    dtype: str
    equivalence_rule_version: str
    clustering_algorithm_version: str


class Experiment(Schema):
    experiment_contract_version: str
    primary_generation: ExperimentPrimary
    sampling: SamplingVersion
    nli: ExperimentNLI
    prompt_system_message: str


class About(Schema):
    schema_version: Literal["secondlook.app_about.v1"]
    app_version: str
    app_result_schema_version: Literal["secondlook.app_result.v1"]
    analysis_schema_version: str
    analysis_pipeline_version: str
    live_risk_version: str
    max_question_length: int
    history_retention_limit: int
    experiment: Experiment
    risk_artifacts: RiskArtifacts
    states: list[AboutState]
    evaluation_context: EvaluationContext
    honesty: Honesty
