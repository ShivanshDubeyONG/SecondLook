// Pure logic: formatting, question checks, display bins, token segments, reader arithmetic,
// collation, stage ledger and theme persistence. Fixture data is synthetic (fake-api/).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Token } from "../src/api/types.ts";
import { RELATIONSHIP_TEXT, collate, wordDifferences } from "../src/lib/collation.ts";
import { formatProbability, formatRisk, visibleWhitespace } from "../src/lib/format.ts";
import { levelOf, segmentLevel } from "../src/lib/levels.ts";
import { checkQuestion, codePointLength, counterVisible, sanitizePaste } from "../src/lib/question.ts";
import { distinctAlternatives, explain, remainingProbability } from "../src/lib/reader.ts";
import { buildSegments } from "../src/lib/segments.ts";
import { stageLedger } from "../src/lib/stages.ts";
import { THEME_KEY, readThemeSetting, resolveTheme, writeThemeSetting } from "../src/lib/theme.ts";
import { scenarioResult } from "./fakeFetch.ts";

function answerOf(id: string) {
  const answer = scenarioResult(id).answer;
  if (!answer) throw new Error(`scenario ${id} has no answer`);
  return answer;
}

describe("risk formatting", () => {
  it("shows whole percentages with open bounds at the ends", () => {
    expect(formatRisk(0)).toBe("<1%");
    expect(formatRisk(0.0049)).toBe("<1%");
    expect(formatRisk(0.01)).toBe("1%");
    expect(formatRisk(0.164)).toBe("16%");
    expect(formatRisk(0.885)).toBe("89%");
    expect(formatRisk(0.99)).toBe("99%");
    expect(formatRisk(0.995)).toBe(">99%");
    expect(formatRisk(1)).toBe(">99%");
  });

  it("formats token probabilities without collapsing small values to zero", () => {
    expect(formatProbability(0.86)).toBe("86.0%");
    expect(formatProbability(0.005)).toMatch(/^0\.5\d*%$/);
    expect(formatProbability(1e-9)).not.toBe("0%");
  });

  it("makes whitespace visible for the reader only", () => {
    expect(visibleWhitespace(" a\tb\n")).toBe("␣a⇥b⏎");
  });
});

describe("question checks", () => {
  it("counts code points, not UTF-16 units", () => {
    expect(codePointLength("🐋")).toBe(1);
    expect(codePointLength("a🐋b")).toBe(3);
  });

  it("shows the counter only in the last fifth of the limit", () => {
    expect(counterVisible(399, 500)).toBe(false);
    expect(counterVisible(400, 500)).toBe(true);
  });

  it("turns pasted line breaks and tabs into spaces", () => {
    expect(sanitizePaste("a\r\nb\tc\nd\u2028e")).toEqual({ text: "a b c d e", changed: true });
    expect(sanitizePaste("plain")).toEqual({ text: "plain", changed: false });
  });

  it("rejects control characters, empty and over-long questions", () => {
    expect(checkQuestion("bell\u0007", 500).kind).toBe("invalid_characters");
    expect(checkQuestion("   ", 500).kind).toBe("empty");
    expect(checkQuestion("🐋".repeat(11), 10).kind).toBe("too_long");
    expect(checkQuestion("🐋".repeat(10), 10).kind).toBe("ok");
  });
});

describe("display bins", () => {
  it("uses fixed absolute ranges", () => {
    expect(levelOf(-Math.log(0.95), "surprisal")).toBe(0);
    expect(levelOf(-Math.log(0.6), "surprisal")).toBe(1);
    expect(levelOf(-Math.log(0.3), "surprisal")).toBe(2);
    expect(levelOf(-Math.log(0.1), "surprisal")).toBe(3);
    expect(levelOf(-Math.log(0.01), "surprisal")).toBe(4);
    expect(levelOf(0.1, "entropy")).toBe(0);
    expect(levelOf(5, "entropy")).toBe(4);
  });
});

describe("token segments", () => {
  it("covers the answer text exactly and keeps leading whitespace unmarked", () => {
    const answer = answerOf("consistent");
    const plan = buildSegments(answer);
    expect(plan.layout).toBe("inline");
    const rebuilt = plan.runs
      .map((run) => (run.kind === "plain" ? run.text : run.segment.leading + run.segment.text))
      .join("");
    expect(rebuilt).toBe(answer.text);
    for (const segment of plan.segments.filter((s) => s.kind === "text")) {
      expect(segment.text).toBe(segment.text.trimStart() || segment.text);
    }
  });

  it("appends special tokens as non-answer segments", () => {
    const plan = buildSegments(answerOf("consistent"));
    const specials = plan.segments.filter((s) => s.kind === "special");
    expect(specials).toHaveLength(1);
    expect(specials[0]?.tokens[0]?.is_special_token).toBe(true);
    expect(plan.runs.every((run) => run.kind === "plain" || run.segment.kind === "text")).toBe(true);
  });

  it("merges overlapping byte-fragment spans into one segment over the whole character", () => {
    const answer = answerOf("unicode-spans");
    const plan = buildSegments(answer);
    const whale = plan.segments.find((s) => s.text.includes("🐋"));
    expect(whale).toBeDefined();
    expect(whale?.tokens.length).toBeGreaterThan(1);
    expect(whale?.tokens.every((t) => t.token_text.includes("\uFFFD"))).toBe(true);
    // The merged segment's level is the highest of its fragments.
    const levels = whale?.tokens.map((t) => levelOf(t.surprisal, "surprisal")) ?? [];
    expect(segmentLevel(whale?.tokens ?? [], "surprisal")).toBe(Math.max(...levels));
  });

  it("falls back to a token strip when character offsets are missing", () => {
    const answer = answerOf("missing-offsets");
    expect(answer.character_offsets_available).toBe(false);
    const plan = buildSegments(answer);
    expect(plan.layout).toBe("strip");
    expect(plan.segments.length).toBe(answer.tokens.length);
  });
});

describe("token reader arithmetic", () => {
  const base: Token = {
    char_start: 0,
    char_end: 4,
    entropy: 0.6,
    generation_index: 0,
    is_special_token: false,
    selected_log_probability: Math.log(0.8),
    selected_probability: 0.8,
    surprisal: -Math.log(0.8),
    token_id: 7,
    token_text: "Pale",
    top_alternatives: [
      { is_special_token: false, log_probability: Math.log(0.1), probability: 0.1, token_id: 8, token_text: "Light" },
      { is_special_token: false, log_probability: Math.log(0.05), probability: 0.05, token_id: 9, token_text: "White" },
    ],
    vocab_tail_probability_mass: 0,
  };

  it("never lists the chosen token as its own alternative", () => {
    const withDuplicate: Token = {
      ...base,
      top_alternatives: [
        { is_special_token: false, log_probability: Math.log(0.8), probability: 0.8, token_id: 7, token_text: "Pale" },
        ...base.top_alternatives,
      ],
    };
    expect(distinctAlternatives(withDuplicate).map((a) => a.token_id)).toEqual([8, 9]);
  });

  it("derives all-other probability as 1 − chosen − listed alternatives", () => {
    expect(remainingProbability(base)).toBeCloseTo(0.05, 12);
  });

  it("omits the derived value when the listed probabilities exceed one", () => {
    const inconsistent: Token = { ...base, selected_probability: 0.95 };
    expect(remainingProbability(inconsistent)).toBeNull();
  });

  it("explains the step without claims about truth", () => {
    const text = explain(base).join(" ");
    expect(text.length).toBeGreaterThan(0);
    expect(text).not.toMatch(/\btrue\b|\bcorrect\b|\bfact/i);
  });
});

describe("collation", () => {
  it("orders groups by cluster index and letters them", () => {
    const result = scenarioResult("high-risk");
    if (!result.semantic) throw new Error("expected semantic");
    const groups = collate(result.semantic, result.samples ?? []);
    expect(groups.map((g) => g.letter)).toEqual(["A", "B", "C"]);
    expect(groups.map((g) => g.members.map((m) => m.sample_index + 1))).toEqual([[1, 3, 5], [2], [4]]);
    expect(result.semantic.primary_relationship.primary_relationship).toBe("in_smaller_cluster");
    expect(RELATIONSHIP_TEXT.in_smaller_cluster).toMatch(/smaller group/);
  });

  it("marks differing words lexically and flags numbers", () => {
    const pieces = wordDifferences("In 1852.", "1847");
    expect(pieces.filter((p) => p.differs).map((p) => p.text)).toEqual(["In", "1852."]);
    expect(pieces.find((p) => p.text === "1852.")?.hasDigit).toBe(true);
    expect(wordDifferences("Pale blue.", "Pale blue").some((p) => p.differs)).toBe(false);
  });

  it("keeps a truncated sample visible as cut off", () => {
    const samples = scenarioResult("truncated").samples ?? [];
    expect(samples.some((s) => s.is_truncated)).toBe(true);
  });
});

describe("stage ledger", () => {
  it("marks only scoring as failed for a risk failure", () => {
    const ledger = stageLedger(scenarioResult("risk-failure"));
    expect(ledger.map((s) => s.status)).toEqual(["finished", "finished", "finished", "finished", "failed"]);
  });

  it("marks stages after a pipeline failure as not reached", () => {
    const ledger = stageLedger(scenarioResult("pipeline-failure"));
    expect(ledger.map((s) => s.status)).toEqual(["finished", "finished", "failed", "not reached", "not reached"]);
  });
});

describe("theme persistence", () => {
  it("stores one key and removes it for System", () => {
    writeThemeSetting("light");
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(readThemeSetting()).toBe("light");
    writeThemeSetting("system");
    expect(localStorage.getItem(THEME_KEY)).toBeNull();
    expect(readThemeSetting()).toBe("system");
    localStorage.setItem(THEME_KEY, "neon");
    expect(readThemeSetting()).toBe("system");
  });

  it("defaults System to dark unless the system prefers light", () => {
    expect(resolveTheme("light")).toBe("light");
    expect(resolveTheme("dark")).toBe("dark");
    expect(resolveTheme("system")).toBe("dark");
  });

  it("uses the same key in the first-paint script", () => {
    const script = readFileSync("public/theme-init.js", "utf8");
    expect(script).toContain(JSON.stringify(THEME_KEY));
  });
});
