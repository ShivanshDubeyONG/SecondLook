// Parity between the Results data and the tracked, frozen evaluation outputs. The generated module
// is checked three ways: by the generator's own --check, against the report tables read here with
// independent line matching, and (for the report and figures) against the SHA-256 values recorded
// in docs/DECISIONS.md D43. Also: no record-level final-test content reaches the app.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { HOW_COPY, LAB_COPY, RESULTS_COPY } from "../src/content.ts";
import { RESULTS } from "../src/results/results.gen.ts";
import type { Estimate } from "../src/results/types.ts";

const root = (path: string) => `../${path}`;
const text = (path: string) => readFileSync(root(path), "utf8").replace(/\r\n/g, "\n");
const sha256 = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");
const est = (e: Estimate | null) => (e === null ? "n/a" : e.low === null ? e.value : `${e.value} [${e.low}, ${e.high ?? ""}]`);

const FINAL = text("docs/FINAL_TEST_RESULTS.md");
const COMBINER = text("docs/COMBINER_SELECTION_RESULTS.md");
const CALIBRATION = text("docs/CALIBRATION_RESULTS.md");
const DECISIONS = text("docs/DECISIONS.md");
const D43 = DECISIONS.slice(DECISIONS.indexOf("### D43"), DECISIONS.indexOf("### D44"));

/** The single report line that starts with `prefix`. */
function line(doc: string, prefix: string): string {
  const lines = doc.split("\n").filter((l) => l.startsWith(prefix));
  expect(lines, prefix).toHaveLength(1);
  return lines[0] ?? "";
}

describe("generated results module", () => {
  it("is current with the tracked reports and figures", () => {
    const output = execFileSync(process.execPath, ["scripts/sync-results.mjs", "--check"], { encoding: "utf8" });
    expect(output).toContain("matches the tracked evaluation reports and figures");
  });

  it("records the hashes of its sources", () => {
    expect(RESULTS.sources.finalTest.sha256).toBe(sha256(FINAL));
    expect(RESULTS.sources.combinerSelection.sha256).toBe(sha256(COMBINER));
    expect(RESULTS.sources.calibration.sha256).toBe(sha256(CALIBRATION));
  });

  it("the final-test report and figures are the ones D43 recorded", () => {
    const recorded = (file: string) => new RegExp("`" + file.replace(/[./]/g, "\\$&") + "`: `([0-9a-f]{64})`").exec(D43)?.[1];
    expect(recorded("docs/FINAL_TEST_RESULTS.md")).toBe(RESULTS.sources.finalTest.sha256);
    for (const figure of RESULTS.sources.figures) {
      const tracked = sha256(readFileSync(root(figure.source)));
      const copied = sha256(readFileSync(`src/results/figures/${figure.source.split("/").pop() ?? ""}`));
      expect(recorded(figure.source), figure.source).toBe(tracked);
      expect(copied, figure.source).toBe(tracked);
      expect(figure.sha256).toBe(tracked);
    }
    expect(RESULTS.sources.figures.map((f) => f.id)).toEqual(["selective_risk", "reliability_equal_mass", "reliability_equal_width"]);
  });
});

describe("matches the final-test report line by line", () => {
  const { population: p, methods, states, combinedMinusTokenOnlyAuroc } = RESULTS.finalTest;

  it("population", () => {
    expect(
      line(FINAL, `| ${String(p.records)} | `),
    ).toBe(
      `| ${[p.records, p.complete, p.correct, p.ambiguous, p.incorrect, p.cantTell, p.determinate].join(" | ")} | ${est(p.incorrectPrevalence)} |`,
    );
    expect(p.correct + p.ambiguous + p.incorrect + p.cantTell).toBe(p.records);
    expect(p.correct + p.incorrect).toBe(p.determinate);
  });

  it("every method row", () => {
    expect(methods.map((m) => m.id)).toEqual(["single_feature", "semantic_only", "token_only", "combined", "minimum_probability_diagnostic"]);
    for (const m of methods) {
      const values = [m.auroc, m.auprc, m.prevalence, m.brier, m.logLoss, m.eceEqualMass, m.eceEqualWidth].map(est);
      // The §4 row: "| <id> |" or "| <id> (note) |"; §5 comparison rows ("| <id> - …") differ.
      const rows = FINAL.split("\n").filter((l) => l.startsWith(`| ${m.id} |`) || l.startsWith(`| ${m.id} (`));
      expect(rows, m.id).toHaveLength(1);
      expect(rows[0]?.endsWith(` | ${values.join(" | ")} |`), m.id).toBe(true);
    }
    expect(methods.filter((m) => m.deployed).map((m) => m.id)).toEqual(["token_only"]);
    expect(line(FINAL, "| token_only (")).toContain("(deployment)");
  });

  it("every state row and promise", () => {
    for (const s of states) {
      const iv = s.observedError?.low != null ? `[${s.observedError.low}, ${s.observedError.high ?? ""}]` : "n/a";
      const bound = s.bound ? `${s.bound.side} ${s.bound.value}` : "n/a (no promise)";
      expect(line(FINAL, `| ${s.id}: `)).toBe(
        `| ${s.id}: ${s.label} | ${[s.records, s.shareOfDeterminate, s.correct, s.incorrect, s.ambiguous, s.cantTell, s.truncated].join(" | ")} | ${s.observedError?.value ?? "n/a"} | ${iv} | ${bound} |`,
      );
      if (s.promise) {
        expect(line(FINAL, `- ${s.id}: one-sided`)).toBe(
          `- ${s.id}: one-sided ${s.promise.side} bound (alpha ${s.promise.alpha}) ${s.promise.comparison} ${s.promise.target}: bound ${s.promise.bound}, **${s.promise.met ? "met" : "not met"}**`,
        );
      }
    }
    expect(states.map((s) => s.id)).toEqual(["consistent", "uncertain", "high_risk", "not_assessed"]);
  });

  it("the combined minus token-only comparison", () => {
    expect(line(FINAL, "| combined - token_only |")).toContain(`| ${est(combinedMinusTokenOnlyAuroc)} |`);
  });
});

describe("matches the combiner-selection and calibration reports", () => {
  const s = RESULTS.selection;

  it("selected method, rule and threshold", () => {
    expect(COMBINER).toContain(`**Selected deployment candidate: \`${s.selected}\`.**`);
    expect(s.selected).toBe("token_only");
    expect(COMBINER).toContain(`Selection rule \`${s.rule}\``);
    expect(COMBINER).toContain(`useful improvement means ΔAUROC ≥ ${s.minDeltaAuroc}`);
  });

  it("training AUROC per method and the combined minus token-only row", () => {
    const names: Record<string, string> = {
      single_feature: "S1 (best single feature)",
      semantic_only: "semantic-only",
      token_only: "token-only",
      combined: "combined",
      minimum_probability_diagnostic: "minimum selected-token probability (diagnostic only)",
    };
    for (const t of s.trainingAuroc) {
      const cellsOf = COMBINER.split("\n").find((l) => l.startsWith(`| ${names[t.id] ?? "?"} | \``))?.split(" | ");
      expect(cellsOf?.[2], t.id).toBe(t.auroc);
    }
    const c = s.combinedMinusTokenOnly;
    expect(line(COMBINER, "| `combined` - `token_only` |")).toBe(
      `| \`combined\` - \`token_only\` | ${c.deltaAuroc} | [${c.low}, ${c.high}] | ${c.deltaLogLoss} | [-0.00397, -0.00089] | no | yes | yes | **no** |`,
    );
    expect(c.useful).toBe(false);
    expect(c.meetsMinDelta).toBe(false);
  });

  it("calibration-partition state targets", () => {
    for (const [state, t] of Object.entries(RESULTS.calibrationTargets)) {
      expect(CALIBRATION).toContain(
        `bound ${t.bound}: calibration target (one-sided ${t.side} bound ${t.comparison} ${t.target}) **${t.met ? "met" : "not met"}**`,
      );
      expect(["consistent", "high_risk"]).toContain(state);
    }
  });
});

describe("README summary", () => {
  const README = text("README.md");
  const n = (v: number) => v.toLocaleString("en");

  it("quotes the deployed metrics and population exactly", () => {
    const token = RESULTS.finalTest.methods.find((m) => m.deployed);
    if (!token) throw new Error("no deployed method");
    const p = RESULTS.finalTest.population;
    const prevalence = p.incorrectPrevalence?.value ?? "";
    for (const [label, value] of [
      ["AUROC", token.auroc],
      [`AUPRC (a random ranking would score about the prevalence, ${prevalence})`, token.auprc],
      ["ECE, equal-mass bins", token.eceEqualMass],
      ["Brier score", token.brier],
      ["Log loss", token.logLoss],
    ] as const) {
      expect(README).toContain(`| ${label} | ${est(value)} |`);
    }
    expect(README).toContain(`final test of ${n(p.records)} questions`);
    expect(README).toContain(
      `${n(p.determinate)} answers had a determinate automatic label; ${n(p.ambiguous)} ambiguous answers are excluded from the binary metrics. The incorrect prevalence is ${est(p.incorrectPrevalence)}`,
    );
  });

  it("quotes every state row exactly", () => {
    for (const s of RESULTS.finalTest.states) {
      const determinate = s.correct + s.incorrect;
      expect(README).toContain(
        s.records > 0
          ? `| ${s.label} | ${n(determinate)} | ${n(s.incorrect)} | ${s.observedError?.value ?? ""} |`
          : `| ${s.label} | 0 | — | — |`,
      );
    }
    expect(README).toContain(`+${RESULTS.selection.combinedMinusTokenOnly.deltaAuroc.replace(/^\+/, "")} on training`);
    expect(README).toContain(`combined was ${RESULTS.finalTest.combinedMinusTokenOnlyAuroc?.value ?? ""} higher in AUROC`);
  });
});

describe("no record-level final-test content", () => {
  // TriviaQA question IDs are a short source prefix, an underscore and a number.
  const QUESTION_ID = /\b(?:tc|qb|qz|qw|qf|qg|bt|bb|jp|wh|sfq|odql|dpql)_\d+\b/;
  const RECORD_FIELDS = /question_id|normalized_aliases|\.jsonl\b|\.duckdb\b|artifacts\/|final_test_records/i;

  const files = [
    "src/results/results.gen.ts",
    "src/content.ts",
    "src/copy.ts",
    ...readdirSync("src/results/figures").map((f) => `src/results/figures/${f}`),
    ...readdirSync("src/views").map((f) => `src/views/${f}`),
  ];

  it("no question IDs, record fields or local data paths in the evaluation pages", () => {
    for (const file of files) {
      const body = readFileSync(file, "utf8");
      expect(body, file).not.toMatch(QUESTION_ID);
      expect(body, file).not.toMatch(RECORD_FIELDS);
    }
  });

  it("the generated data holds only aggregate tables", () => {
    const keys = new Set<string>();
    const walk = (value: unknown) => {
      if (Array.isArray(value)) value.forEach(walk);
      else if (value && typeof value === "object")
        for (const [k, v] of Object.entries(value)) {
          keys.add(k);
          walk(v);
        }
    };
    walk(RESULTS);
    for (const key of keys) expect(key).not.toMatch(/question|answer|alias|record_id|text/i);
    expect(RESULTS.finalTest.methods.length).toBe(5);
    expect(RESULTS.finalTest.states.length).toBe(4);
  });

  it("the pages' copy holds no TriviaQA question", () => {
    // The only quoted question is the hand-written development smoke question of D26.
    const quoted = JSON.stringify({ RESULTS_COPY, HOW_COPY, LAB_COPY }).match(/“[^”]{20,}”/g) ?? [];
    expect(quoted).toEqual(["“Name a country that borders both Germany and France.”"]);
    expect(DECISIONS).toContain('For "Name a country that borders both Germany and France." the primary answer');
  });
});
