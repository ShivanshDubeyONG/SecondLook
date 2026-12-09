// Question rules, matching the backend (docs/API_CONTRACT.md §3): lengths in Unicode code
// points, control and surrogate characters refused, the text otherwise sent unchanged.

/** Length in code points, as the backend (Python `len`) counts it. */
export function codePointLength(text: string): number {
  return Array.from(text).length;
}

const LINE_BREAKS_AND_TABS = /\r\n|[\r\n\t\u2028\u2029]/g;
const INVALID_CHARACTER = /[\p{Cc}\p{Cs}]/u;

/** Pasted line breaks and tabs become spaces; `changed` drives a visible note. */
export function sanitizePaste(text: string): { text: string; changed: boolean } {
  const cleaned = text.replace(LINE_BREAKS_AND_TABS, " ");
  return { text: cleaned, changed: cleaned !== text };
}

export type QuestionCheck =
  | { kind: "empty" }
  | { kind: "invalid_characters" }
  | { kind: "too_long"; length: number }
  | { kind: "ok" };

export function checkQuestion(question: string, maxLength: number): QuestionCheck {
  if (INVALID_CHARACTER.test(question)) return { kind: "invalid_characters" };
  if (question.trim() === "") return { kind: "empty" };
  const length = codePointLength(question);
  if (length > maxLength) return { kind: "too_long", length };
  return { kind: "ok" };
}

/** The counter appears over the final 20% of the limit. */
export function counterVisible(length: number, maxLength: number): boolean {
  return length >= Math.ceil(maxLength * 0.8);
}
