// Turns an answer's tokens into readable, selectable segments (docs/UI_BEHAVIOUR.md §5).
//
// - Spans index `answer.text` by Unicode code point, never by UTF-16 unit.
// - Overlapping spans (one multi-byte character split across byte-level tokens) merge into one
//   segment whose fragments are all listed in the reader.
// - Leading whitespace of a segment is rendered as plain text, outside the mark.
// - Special tokens are never answer text: they follow the answer as separate segments.
// - Without offsets, the answer is shown as plain text and the tokens as a separate strip.
import type { Answer, Token } from "../api/types.ts";

export interface Segment {
  /** Position in navigation order, 0-based. */
  index: number;
  /** One token, or every byte-level fragment of one character. */
  tokens: Token[];
  kind: "text" | "special";
  /** Whitespace before the marked text, shown unmarked. */
  leading: string;
  /** The marked text (for special tokens and token strips: the token text). */
  text: string;
}

export interface SegmentPlan {
  /** "inline": marks sit on the answer text. "strip": plain answer text plus a token strip. */
  layout: "inline" | "strip";
  /** Inline layout: plain text runs and segments, in reading order. */
  runs: ({ kind: "plain"; text: string } | { kind: "segment"; segment: Segment })[];
  /** Every navigable segment: answer segments in order, then special tokens. */
  segments: Segment[];
}

const LEADING_SPACE = /^\s+/u;

function split(text: string): { leading: string; text: string } {
  const match = LEADING_SPACE.exec(text);
  if (!match) return { leading: "", text };
  // A whitespace-only token keeps its text so it stays visible and selectable.
  if (match[0].length === text.length) return { leading: "", text };
  return { leading: match[0], text: text.slice(match[0].length) };
}

export function buildSegments(answer: Answer): SegmentPlan {
  const special = answer.tokens.filter((t) => t.is_special_token);
  const ordinary = answer.tokens.filter((t) => !t.is_special_token);
  const spansUsable =
    answer.character_offsets_available &&
    ordinary.every((t) => t.char_start !== null && t.char_end !== null);

  const segments: Segment[] = [];
  const runs: SegmentPlan["runs"] = [];

  if (spansUsable) {
    const chars = Array.from(answer.text);
    // Group tokens whose spans overlap; the engine's spans are ordered and gap-free.
    const groups: { start: number; end: number; tokens: Token[] }[] = [];
    for (const token of ordinary) {
      const start = token.char_start ?? 0;
      const end = token.char_end ?? start;
      const last = groups.at(-1);
      if (last && (start < last.end || end === start)) {
        last.tokens.push(token);
        last.end = Math.max(last.end, end);
      } else {
        groups.push({ start, end, tokens: [token] });
      }
    }
    let cursor = 0;
    for (const group of groups) {
      if (group.start > cursor) runs.push({ kind: "plain", text: chars.slice(cursor, group.start).join("") });
      const parts = split(chars.slice(group.start, group.end).join(""));
      const segment: Segment = { index: segments.length, tokens: group.tokens, kind: "text", ...parts };
      segments.push(segment);
      runs.push({ kind: "segment", segment });
      cursor = Math.max(cursor, group.end);
    }
    if (cursor < chars.length) runs.push({ kind: "plain", text: chars.slice(cursor).join("") });
  } else {
    for (const token of ordinary) {
      segments.push({ index: segments.length, tokens: [token], kind: "text", ...split(token.token_text) });
    }
  }

  for (const token of special) {
    segments.push({ index: segments.length, tokens: [token], kind: "special", leading: "", text: token.token_text });
  }

  return { layout: spansUsable ? "inline" : "strip", runs, segments };
}
