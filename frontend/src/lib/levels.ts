// Display bins for token marks. They are fixed absolute ranges chosen for display only: they
// are not calibrated, not normalized to the current answer, and say nothing about correctness.
import type { Token } from "../api/types.ts";

export type MarkMode = "surprisal" | "entropy" | "off";
export type Level = 0 | 1 | 2 | 3 | 4;

export const LEVEL_WORDS: Record<Level, string> = {
  0: "very low",
  1: "low",
  2: "moderate",
  3: "high",
  4: "very high",
};

/** Upper bounds (nats) of levels 0–3; level 4 is everything above the last bound. */
export const BINS: Record<Exclude<MarkMode, "off">, readonly [number, number, number, number]> = {
  // Surprisal = −ln p: the bounds correspond to p > 0.9, 0.5, 0.2, 0.05.
  surprisal: [-Math.log(0.9), -Math.log(0.5), -Math.log(0.2), -Math.log(0.05)],
  entropy: [0.25, 0.75, 1.5, 3],
};

export function levelOf(value: number, mode: Exclude<MarkMode, "off">): Level {
  const bounds = BINS[mode];
  for (let i = 0; i < bounds.length; i += 1) {
    if (value < (bounds[i] ?? Infinity)) return i as Level;
  }
  return 4;
}

export function tokenValue(token: Token, mode: Exclude<MarkMode, "off">): number {
  return mode === "surprisal" ? token.surprisal : token.entropy;
}

/** A merged segment takes the highest level among its fragments. */
export function segmentLevel(tokens: readonly Token[], mode: Exclude<MarkMode, "off">): Level {
  return tokens.reduce<Level>((level, t) => Math.max(level, levelOf(tokenValue(t, mode), mode)) as Level, 0);
}
