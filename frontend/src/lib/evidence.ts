// Arithmetic behind the technical-evidence displays. Every value is read from the result; the
// only choices made here are display ranges, and those are labelled as such where shown.
import type { AppResult, EquivalenceEvidence, Risk, Semantic, Token } from "../api/types.ts";

/** A long hash shortened for display: first 8 and last 4 characters. */
export function shortHash(value: string): string {
  return value.length <= 16 ? value : `${value.slice(0, 8)}…${value.slice(-4)}`;
}

export interface TimingPart {
  key: "primary_generation" | "sampling" | "nli" | "clustering" | "other";
  seconds: number | null;
}

/** Stage durations in pipeline order, plus any measured total not covered by them. */
export function timingParts(timings: AppResult["timings"]): { parts: TimingPart[]; total: number | null } {
  const parts: TimingPart[] = [
    { key: "primary_generation", seconds: timings.primary_generation_seconds },
    { key: "sampling", seconds: timings.sampling_seconds },
    { key: "nli", seconds: timings.nli_seconds },
    { key: "clustering", seconds: timings.clustering_seconds },
  ];
  const total = timings.total_seconds;
  if (total !== null) {
    const covered = parts.reduce((sum, p) => sum + (p.seconds ?? 0), 0);
    const rest = total - covered;
    if (rest > 0.0005) parts.push({ key: "other", seconds: rest });
  }
  return { parts, total };
}

export interface ThresholdAxis {
  min: number;
  max: number;
  /** Fraction 0–1 along the axis. */
  at: (value: number) => number;
}

/**
 * A display range for the raw score z that always contains both frozen thresholds and the
 * current z with some margin. The range is a display choice, not part of the model.
 */
export function thresholdAxis(risk: Risk): ThresholdAxis {
  const low = risk.consistent_threshold_z;
  const high = risk.high_risk_threshold_z;
  const min = Math.floor(Math.min(low - 1.25, risk.z - 0.5));
  const max = Math.ceil(Math.max(high + 1.25, risk.z + 0.5));
  return { min, max, at: (value) => (value - min) / (max - min) };
}

export type ScoreRange = "lower" | "middle" | "high";

/** Where z falls against the frozen thresholds (inclusive, as in the state rule). */
export function scoreRange(risk: Risk): ScoreRange {
  if (risk.z >= risk.high_risk_threshold_z) return "high";
  if (risk.z <= risk.consistent_threshold_z) return "lower";
  return "middle";
}

/** The score alone would allow Consistent, but the samples did not all agree. */
export function guardBlocked(risk: Risk): boolean {
  return scoreRange(risk) === "lower" && !risk.agreement_guard_met;
}

export type AnswerId = "primary" | "sample-0" | "sample-1" | "sample-2" | "sample-3" | "sample-4";

/** Every stored equivalence record, keyed by an unordered pair of answer ids. */
export function evidenceIndex(semantic: Semantic): Map<string, EquivalenceEvidence> {
  const index = new Map<string, EquivalenceEvidence>();
  for (const e of [...semantic.evidence, ...semantic.primary_relationship.evidence]) {
    index.set(pairKey(e.first_answer_id, e.second_answer_id), e);
  }
  return index;
}

export function pairKey(a: string, b: string): string {
  return [a, b].sort().join("|");
}

/** Notable tokens for quick selection: largest surprisal, largest entropy, smallest probability. */
export function notableTokens(tokens: readonly Token[]): {
  surprisal: Token | null;
  entropy: Token | null;
} {
  const ordinary = tokens.filter((t) => !t.is_special_token);
  const pick = (score: (t: Token) => number) =>
    ordinary.reduce<Token | null>((best, t) => (best === null || score(t) > score(best) ? t : best), null);
  return { surprisal: pick((t) => t.surprisal), entropy: pick((t) => t.entropy) };
}
