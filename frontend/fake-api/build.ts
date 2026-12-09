// Builders for SYNTHETIC application results. Every fixture is invented: questions are about
// fictional places and things, numbers are made up, and nothing here is model output or an
// evaluation result. The builders only make the invented values obey the real API invariants
// (docs/API_CONTRACT.md §5.4–5.6): code-point spans, byte-split fragments sharing a span,
// alternatives excluding the chosen token, token features computed as the engine does,
// complete-link meaning groups and the frozen state rule.
import type {
  AppResult,
  Cluster,
  EquivalenceEvidence,
  PrimaryRelationship,
  RiskState,
  Sample,
  Token,
  TokenAlternative,
} from "../src/api/types.ts";
import { ABOUT } from "./about.gen.ts";

/** Frozen thresholds from the contract; used only to keep invented z values in the right state. */
export const CONSISTENT_THRESHOLD_Z = -0.7463451139679005;
export const HIGH_RISK_THRESHOLD_Z = 0.9114991776084105;
/** The frozen Platt mapping (D41), so an invented z gets a consistent probability. */
const PLATT_SLOPE = 1.0413757542176298;
const PLATT_INTERCEPT = 0.03576647239921813;
const SPECIAL_END = "<|im_end|>";
const SPECIAL_END_ID = 151645;
const UI_LABELS = Object.fromEntries(ABOUT.states.map((s) => [s.risk_state, s.ui_label])) as Record<
  RiskState,
  string
>;

/** A deterministic synthetic token id for a piece of text (never a real vocabulary lookup). */
function tokenId(text: string, salt = 0): number {
  let hash = 2166136261 ^ salt;
  for (const ch of text) {
    hash = Math.imul(hash ^ (ch.codePointAt(0) ?? 0), 16777619) >>> 0;
  }
  return 1000 + (hash % 150000);
}

// A small invented vocabulary: the same text always has the same id and different texts never
// share one, as in a real tokenizer. Ids are assigned deterministically in module order.
const VOCABULARY = new Map<string, number>();
const USED_IDS = new Set<number>([SPECIAL_END_ID]);
function vocabularyId(text: string): number {
  // Different byte-level tokens all display as U+FFFD, so a fragment's text does not identify it.
  const isByteFragment = text.includes("\uFFFD");
  const known = isByteFragment ? undefined : VOCABULARY.get(text);
  if (known !== undefined) return known;
  let id = tokenId(text);
  while (USED_IDS.has(id)) id += 1;
  if (!isByteFragment) VOCABULARY.set(text, id);
  USED_IDS.add(id);
  return id;
}

function hex(seed: string, length: number): string {
  let out = "";
  let state = tokenId(seed, 7);
  while (out.length < length) {
    state = Math.imul(state ^ (state >>> 13), 2654435761) >>> 0;
    out += state.toString(16).padStart(8, "0");
  }
  return out.slice(0, length);
}

/** A synthetic 32-hex record id (the shape of a real one; never a real record). */
export function recordId(seed: string): string {
  return hex(`record:${seed}`, 32);
}

export type Timings = AppResult["timings"];

/** Marks a synthetic result as a saved history record, as the backend does when saving. */
export function savedRecord(result: AppResult, seed: string, createdAt: string): AppResult {
  return { ...result, record_id: recordId(seed), saved: true, created_at: createdAt };
}

export interface AltSpec {
  text: string;
  p: number;
}

export interface PieceSpec {
  /** Text this token adds to the answer. For byte-split fragments, the whole character. */
  text: string;
  p: number;
  alts?: AltSpec[];
  /** Byte-split character: one probability per fragment; each fragment decodes to U+FFFD. */
  fragments?: { p: number; alts?: AltSpec[] }[];
  /** Leading text of the first fragment that is not part of the split character, e.g. " ". */
  fragmentPrefix?: string;
}

function entropyOf(p: number, alts: AltSpec[]): number {
  // Listed probabilities plus the remainder spread over 2,000 unlisted tokens (an invented,
  // plausible tail; the fixture does not claim this is a real distribution).
  const listed = [p, ...alts.map((a) => a.p)];
  const rest = Math.max(0, 1 - listed.reduce((s, q) => s + q, 0));
  let h = -listed.reduce((s, q) => (q > 0 ? s + q * Math.log(q) : s), 0);
  if (rest > 0) h += -rest * Math.log(rest / 2000);
  return h;
}

function token(
  index: number,
  text: string,
  p: number,
  alts: AltSpec[],
  span: [number, number] | null,
  special = false,
): Token {
  const id = special ? SPECIAL_END_ID : vocabularyId(text);
  const alternatives: TokenAlternative[] = alts.map((alt) => {
    const altId = alt.text === SPECIAL_END ? SPECIAL_END_ID : vocabularyId(alt.text);
    return {
      token_id: altId,
      token_text: alt.text,
      probability: alt.p,
      log_probability: Math.log(alt.p),
      is_special_token: alt.text === SPECIAL_END,
    };
  });
  return {
    generation_index: index,
    token_id: id,
    token_text: text,
    is_special_token: special,
    char_start: span ? span[0] : null,
    char_end: span ? span[1] : null,
    selected_probability: p,
    selected_log_probability: Math.log(p),
    surprisal: -Math.log(p),
    entropy: entropyOf(p, alts),
    vocab_tail_probability_mass: 0,
    top_alternatives: alternatives,
  };
}

function linearPercentile(values: number[], fraction: number): number {
  const ordered = [...values].sort((a, b) => a - b);
  const position = fraction * (ordered.length - 1);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const lo = ordered[lower] ?? 0;
  const hi = ordered[upper] ?? lo;
  return lo + (position - lower) * (hi - lo);
}

export interface AnswerSpec {
  pieces: PieceSpec[];
  stoppedOnEos?: boolean;
  /** An unavailable reason removes every span, as the engine does. */
  offsetsUnavailable?: "offsets_unsupported" | "reencoded_ids_mismatch";
  endAlts?: AltSpec[];
  endP?: number;
}

export function buildAnswer(spec: AnswerSpec): NonNullable<AppResult["answer"]> {
  const stopped = spec.stoppedOnEos ?? true;
  const withOffsets = spec.offsetsUnavailable === undefined;
  const tokens: Token[] = [];
  let text = "";
  let cursor = 0; // in code points
  for (const piece of spec.pieces) {
    const length = Array.from(piece.text).length;
    if (piece.fragments) {
      const prefix = piece.fragmentPrefix ?? "";
      const prefixLength = Array.from(prefix).length;
      const charStart = cursor + prefixLength;
      piece.fragments.forEach((fragment, i) => {
        const start = i === 0 ? cursor : charStart;
        const label = i === 0 ? `${prefix}\uFFFD` : "\uFFFD";
        const span: [number, number] | null = withOffsets ? [start, cursor + length] : null;
        tokens.push(token(tokens.length, label, fragment.p, fragment.alts ?? [], span));
      });
    } else {
      const span: [number, number] | null = withOffsets ? [cursor, cursor + length] : null;
      tokens.push(token(tokens.length, piece.text, piece.p, piece.alts ?? [], span));
    }
    text += piece.text;
    cursor += length;
  }
  if (stopped) {
    tokens.push(
      token(tokens.length, SPECIAL_END, spec.endP ?? 0.93, spec.endAlts ?? [{ text: ".", p: 0.04 }], null, true),
    );
  }
  const answerTokens = tokens.filter((t) => !t.is_special_token);
  const mean = (values: number[]) => values.reduce((s, v) => s + v, 0) / values.length;
  return {
    text,
    stopped_on_eos: stopped,
    is_truncated: !stopped,
    character_offsets_available: withOffsets,
    character_offsets_unavailable_reason: spec.offsetsUnavailable ?? null,
    tokens,
    basic_token_features: {
      mean_nll: mean(answerTokens.map((t) => t.surprisal)),
      logprob_p10: linearPercentile(
        answerTokens.map((t) => t.selected_log_probability),
        0.1,
      ),
      mean_token_entropy: mean(answerTokens.map((t) => t.entropy)),
      answer_token_count: answerTokens.length,
      minimum_selected_probability_diagnostic: Math.min(
        ...answerTokens.map((t) => t.selected_probability),
      ),
      is_truncated: !stopped,
    },
  };
}

export interface SampleSpec {
  text: string;
  truncated?: boolean;
}

export function buildSamples(specs: SampleSpec[]): Sample[] {
  return specs.map((s, i) => ({
    sample_answer_id: sampleId(i),
    sample_index: i,
    text: s.text,
    stopped_on_eos: !s.truncated,
    is_truncated: Boolean(s.truncated),
  }));
}

function evidence(a: string, b: string, equivalent: boolean, salt: number): EquivalenceEvidence {
  const jitter = (tokenId(a + b, salt) % 900) / 10000; // 0.000–0.090, invented
  return {
    first_answer_id: a,
    second_answer_id: b,
    first_to_second_entailment_probability: equivalent ? 0.9 + jitter : 0.08 + jitter,
    second_to_first_entailment_probability: equivalent ? 0.88 + jitter : 0.11 + jitter,
    first_to_second_label: equivalent ? "entailment" : "neutral",
    second_to_first_label: equivalent ? "entailment" : "contradiction",
    is_equivalent: equivalent,
    rule_version: "bidirectional_argmax_entailment_v1",
  };
}

/** The backend's relationship rule (secondlook.primary_relationship), for invented groups. */
function relationship(
  clusters: Cluster[],
  equivalentIds: string[],
): Pick<PrimaryRelationship, "primary_relationship" | "primary_matches_largest_cluster" | "fully_matching_cluster_indices"> {
  const equivalent = new Set(equivalentIds);
  const matching = clusters
    .filter((c) => c.sample_answer_ids.every((id) => equivalent.has(id)))
    .map((c) => c.cluster_index);
  const largestSize = Math.max(...clusters.map((c) => c.size));
  const largest = new Set(clusters.filter((c) => c.size === largestSize).map((c) => c.cluster_index));
  if (matching.some((i) => largest.has(i))) {
    return { primary_relationship: "in_largest_cluster", primary_matches_largest_cluster: true, fully_matching_cluster_indices: matching };
  }
  if (matching.length > 0) {
    return { primary_relationship: "in_smaller_cluster", primary_matches_largest_cluster: false, fully_matching_cluster_indices: matching };
  }
  return {
    primary_relationship: equivalentIds.length > 0 ? "partial_equivalence_only" : "no_equivalent_sample",
    primary_matches_largest_cluster: false,
    fully_matching_cluster_indices: [],
  };
}

/**
 * Meaning groups from invented sample indices. Members of one group are pairwise equivalent;
 * `extraEquivalent` adds equivalences across groups that complete-link grouping would not merge.
 * `primaryEquivalent` lists the sample indices whose meaning matches the main answer.
 */
export function buildSemantic(
  groups: number[][],
  primaryEquivalent: number[],
): NonNullable<AppResult["semantic"]> {
  const id = sampleId;
  const clusters: Cluster[] = groups.map((members, i) => ({
    cluster_index: i,
    sample_answer_ids: members.map(id),
    size: members.length,
  }));
  const groupOf = new Map<number, number>();
  groups.forEach((members, g) => {
    for (const m of members) groupOf.set(m, g);
  });
  const pairs: EquivalenceEvidence[] = [];
  for (let a = 0; a < 5; a += 1) {
    for (let b = a + 1; b < 5; b += 1) {
      pairs.push(evidence(id(a), id(b), groupOf.get(a) === groupOf.get(b), a * 5 + b));
    }
  }
  const equivalentIds = primaryEquivalent.map(id);
  const primaryEvidence = [0, 1, 2, 3, 4].map((i) =>
    evidence("primary", id(i), primaryEquivalent.includes(i), 50 + i),
  );
  const shares = clusters.map((c) => c.size / 5);
  return {
    rule_version: "bidirectional_argmax_entailment_v1",
    algorithm_version: "ordered_complete_link_first_fit_v1",
    clusters,
    features: {
      sample_semantic_entropy: -shares.reduce((s, q) => s + q * Math.log(q), 0),
      dominant_cluster_share: Math.max(...shares),
      cluster_count: clusters.length,
      sample_count: 5,
    },
    evidence: pairs,
    primary_relationship: {
      ...relationship(clusters, equivalentIds),
      primary_equivalent_sample_count: equivalentIds.length,
      equivalent_sample_ids: equivalentIds,
      evidence: primaryEvidence,
    },
  };
}

function plattProbability(z: number): number {
  return 1 / (1 + Math.exp(-(PLATT_SLOPE * z + PLATT_INTERCEPT)));
}

function stateFor(z: number, share: number): RiskState {
  if (z >= HIGH_RISK_THRESHOLD_Z) return "high_risk";
  if (z <= CONSISTENT_THRESHOLD_Z && share === 1) return "consistent";
  return "uncertain";
}

const VERSIONS: AppResult["versions"] = {
  app_version: ABOUT.app_version,
  analysis_schema_version: ABOUT.analysis_schema_version,
  analysis_pipeline_version: ABOUT.analysis_pipeline_version,
  live_risk_version: ABOUT.live_risk_version,
  model: {
    model_name: ABOUT.experiment.primary_generation.model_id,
    revision: ABOUT.experiment.primary_generation.revision,
    dtype: ABOUT.experiment.primary_generation.dtype,
  },
  prompt_version: ABOUT.experiment.primary_generation.prompt_version,
  primary_generation: {
    max_new_tokens: ABOUT.experiment.primary_generation.max_new_tokens,
    num_alternatives: ABOUT.experiment.primary_generation.num_alternatives,
  },
  sampling: ABOUT.experiment.sampling,
  nli: {
    model_id: ABOUT.experiment.nli.model_id,
    revision: ABOUT.experiment.nli.revision,
    dtype: ABOUT.experiment.nli.dtype,
  },
  risk_artifacts: ABOUT.risk_artifacts,
  runtime: {
    python_version: "synthetic-fixture",
    torch_version: "synthetic-fixture",
    transformers_version: "synthetic-fixture",
    tokenizers_version: "synthetic-fixture",
    cuda_runtime: null,
    devices: [{ device: "synthetic-fixture", gpu_name: null }],
  },
};

type SampleId = Sample["sample_answer_id"];

function sampleId(index: number): SampleId {
  return `sample-${String(index)}` as SampleId;
}

const CREATED_AT = "2026-12-09T09:30:00.000Z";

export interface CompleteSpec {
  question: string;
  answer: AnswerSpec;
  samples: SampleSpec[];
  groups: number[][];
  primaryEquivalent: number[];
  /** Invented raw combiner logit; `null` makes the live risk fail (risk_failure). */
  z: number | null;
  /** Invented stage durations; a default set is used when omitted. */
  timings?: Timings;
}

const DEFAULT_TIMINGS: Timings = {
  primary_generation_seconds: 1.42,
  sampling_seconds: 0.87,
  nli_seconds: 0.31,
  clustering_seconds: 0.0004,
  total_seconds: 2.6,
};

export function completeResult(spec: CompleteSpec): AppResult {
  const answer = buildAnswer(spec.answer);
  const semantic = buildSemantic(spec.groups, spec.primaryEquivalent);
  const share = semantic.features.dominant_cluster_share;
  const base = {
    schema_version: "secondlook.app_result.v1" as const,
    record_id: null,
    saved: false,
    created_at: CREATED_AT,
    analysis_id: hex(spec.question, 64),
    analysis_status: "complete" as const,
    question: spec.question,
    answer,
    samples: buildSamples(spec.samples),
    semantic,
    timings: spec.timings ?? DEFAULT_TIMINGS,
    versions: VERSIONS,
  };
  if (spec.z === null) {
    return {
      ...base,
      state: { risk_state: "not_assessed", ui_label: UI_LABELS.not_assessed },
      assessment: {
        assessed: false,
        not_assessed_reason: "risk_failure",
        reason_code: "risk_failure",
        failed_stage: null,
        message: null,
      },
      risk: null,
    };
  }
  const f = answer.basic_token_features;
  const state = stateFor(spec.z, share);
  return {
    ...base,
    state: { risk_state: state, ui_label: UI_LABELS[state] },
    assessment: {
      assessed: true,
      not_assessed_reason: null,
      reason_code: null,
      failed_stage: null,
      message: null,
    },
    risk: {
      method: "token_only",
      score: "combiner_raw_logit",
      feature_order: ["mean_nll", "negative_logprob_p10", "mean_token_entropy", "answer_token_count"],
      feature_values: {
        mean_nll: f.mean_nll,
        negative_logprob_p10: -f.logprob_p10,
        mean_token_entropy: f.mean_token_entropy,
        answer_token_count: f.answer_token_count,
      },
      z: spec.z,
      estimated_risk_of_incorrect_answer: plattProbability(spec.z),
      consistent_threshold_z: CONSISTENT_THRESHOLD_Z,
      high_risk_threshold_z: HIGH_RISK_THRESHOLD_Z,
      dominant_cluster_share: share,
      agreement_guard_met: share === 1,
    },
  };
}

export interface FailureSpec {
  question: string;
  answer: AnswerSpec | null;
  samples: SampleSpec[] | null;
  failedStage: "primary_generation" | "sampling" | "nli" | "clustering";
  reasonCode: "primary_generation_failed" | "sampling_failed" | "nli_scoring_failed" | "clustering_failed";
  message: string;
}

export function pipelineFailure(spec: FailureSpec): AppResult {
  const reached = ["primary_generation", "sampling", "nli", "clustering"].indexOf(spec.failedStage);
  return {
    schema_version: "secondlook.app_result.v1",
    record_id: null,
    saved: false,
    created_at: CREATED_AT,
    analysis_id: hex(spec.question, 64),
    analysis_status: "cant_tell",
    question: spec.question,
    state: { risk_state: "not_assessed", ui_label: UI_LABELS.not_assessed },
    assessment: {
      assessed: false,
      not_assessed_reason: "pipeline_failure",
      reason_code: spec.reasonCode,
      failed_stage: spec.failedStage,
      message: spec.message,
    },
    risk: null,
    answer: spec.answer ? buildAnswer(spec.answer) : null,
    samples: spec.samples ? buildSamples(spec.samples) : null,
    semantic: null,
    timings: {
      primary_generation_seconds: reached > 0 ? 1.38 : null,
      sampling_seconds: reached > 1 ? 0.91 : null,
      nli_seconds: reached > 2 ? 0.29 : null,
      clustering_seconds: null,
      total_seconds: 2.7,
    },
    versions: VERSIONS,
  };
}
