// Token-reader arithmetic and wording. Every sentence describes the model's next-token
// distribution at one step; none relates a token to truth or factual correctness.
import type { Token, TokenAlternative } from "../api/types.ts";
import { formatProbability } from "./format.ts";
import { LEVEL_WORDS, levelOf } from "./levels.ts";

/** Next-token alternatives without any entry for the chosen token itself. */
export function distinctAlternatives(token: Token): TokenAlternative[] {
  return token.top_alternatives.filter((alt) => alt.token_id !== token.token_id);
}

/**
 * Probability of every token not listed (1 − chosen − listed alternatives), or null when the
 * listed probabilities are not arithmetically consistent. Tiny negative rounding becomes 0.
 */
export function remainingProbability(token: Token): number | null {
  const listed = distinctAlternatives(token).reduce((sum, alt) => sum + alt.probability, 0);
  const rest = 1 - token.selected_probability - listed;
  if (!Number.isFinite(rest) || rest < -1e-9 || rest > 1) return null;
  return Math.max(0, rest);
}

export function explain(token: Token): string[] {
  const surprisal = LEVEL_WORDS[levelOf(token.surprisal, "surprisal")];
  const entropy = LEVEL_WORDS[levelOf(token.entropy, "entropy")];
  const top = distinctAlternatives(token)[0];
  const lines = [
    `The model gave this token a probability of ${formatProbability(token.selected_probability)}, so its surprisal is ${surprisal}.`,
    `The spread of the model's next-token distribution at this step (entropy) is ${entropy}.`,
  ];
  if (top && top.probability > token.selected_probability) {
    lines.push(
      "A different next token had a higher probability than the chosen one. The answer uses greedy decoding, so this can follow from earlier tokens.",
    );
  }
  return lines;
}
