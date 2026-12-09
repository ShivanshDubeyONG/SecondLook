// Builds the Results view's data from the tracked, frozen evaluation reports, never from
// hand-typed numbers:
//   docs/FINAL_TEST_RESULTS.md          final-test population, metrics, states (D43)
//   docs/COMBINER_SELECTION_RESULTS.md  training-only combiner selection (D39)
//   docs/CALIBRATION_RESULTS.md         calibration-partition state targets (D41)
//   docs/figures/final_test/*.svg       the three tracked final-test figures, copied byte for byte
// It writes src/results/results.gen.ts and src/results/figures/*.svg. Values keep the reports'
// exact text (for example "0.8596"), so nothing is re-rounded. Nothing is computed from records,
// fitted or recalculated: only aggregate tables are read. `--check` fails if any output is stale.
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const ROOT = new URL("../../", import.meta.url);
const OUT_MODULE = new URL("../src/results/results.gen.ts", import.meta.url);
const OUT_FIGURES = new URL("../src/results/figures/", import.meta.url);

const FINAL = "docs/FINAL_TEST_RESULTS.md";
const COMBINER = "docs/COMBINER_SELECTION_RESULTS.md";
const CALIBRATION = "docs/CALIBRATION_RESULTS.md";
export const FIGURES = [
  { id: "selective_risk", file: "selective_risk.svg" },
  { id: "reliability_equal_mass", file: "reliability_equal_mass.svg" },
  { id: "reliability_equal_width", file: "reliability_equal_width.svg" },
];

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
/** Markdown is hashed with LF line endings, so a CRLF checkout gives the same digest. */
const lf = (text) => text.replace(/\r\n/g, "\n");

function fail(message) {
  throw new Error(`sync-results: ${message}`);
}

function one(text, pattern, what) {
  const match = pattern.exec(text);
  if (!match) fail(`could not find ${what}`);
  return match;
}

function cells(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

/** The table that follows a header row starting with `| <first> |`. */
function table(text, first) {
  const lines = text.split("\n");
  const start = lines.findIndex((l, i) => l.startsWith(`| ${first} |`) && (lines[i + 1] ?? "").startsWith("|---"));
  if (start < 0) fail(`no table starting with "${first}"`);
  const rows = [];
  for (let i = start + 2; i < lines.length && lines[i].startsWith("|"); i += 1) rows.push(cells(lines[i]));
  return { header: cells(lines[start]), rows };
}

const NUM = String.raw`[+\-−]?\d+(?:\.\d+)?`;

/** "0.8596 [0.8525, 0.8668]" -> {value, low, high}; "n/a" -> null. */
function estimate(cell) {
  if (cell === "n/a") return null;
  const m = new RegExp(String.raw`^(${NUM})(?: \[(${NUM}), (${NUM})\])?$`).exec(cell);
  if (!m) fail(`not an estimate: "${cell}"`);
  return { value: m[1], low: m[2] ?? null, high: m[3] ?? null };
}

function count(cell) {
  if (!/^\d+$/.test(cell.replace(/,/g, ""))) fail(`not a count: "${cell}"`);
  return Number(cell.replace(/,/g, ""));
}

export function parseFinal(text) {
  const population = table(text, "records").rows[0];
  if (!population) fail("empty population table");
  const [records, complete, correct, ambiguous, incorrect, cantTell, determinate, prevalence] = population;
  const resamples = count(one(text, /\((\d+) resamples, seed name `([^`]+)`\)/, "bootstrap settings")[1]);

  const methods = table(text, "method").rows.map((row) => {
    const [name, auroc, auprc, prev, brier, logLoss, eceMass, eceWidth] = row;
    const id = one(name, /^([a-z_]+)/, "method id")[1];
    return {
      id,
      deployed: name.includes("(deployment)"),
      calibrated: !name.includes("(uncalibrated)"),
      auroc: estimate(auroc),
      auprc: estimate(auprc),
      prevalence: estimate(prev),
      brier: estimate(brier),
      logLoss: estimate(logLoss),
      eceEqualMass: estimate(eceMass),
      eceEqualWidth: estimate(eceWidth),
    };
  });

  const deltas = table(text, "pair").rows.map(([pair, auroc]) => ({ pair: pair.replace(/\s+/g, " "), auroc: estimate(auroc) }));
  const combinedOverToken = deltas.find((d) => d.pair === "combined - token_only");
  if (!combinedOverToken) fail("no combined - token_only comparison");

  const promises = new Map();
  for (const m of text.matchAll(/^- ([a-z_]+): one-sided (upper|lower) bound \(alpha ([\d.]+)\) (<=|>=) ([\d.]+): bound ([\d.]+), \*\*(met|not met)\*\*$/gm)) {
    promises.set(m[1], { side: m[2], alpha: m[3], comparison: m[4], target: m[5], bound: m[6], met: m[7] === "met" });
  }

  const states = table(text, "state").rows.map((row) => {
    const [stateLabel, recordsCell, share, c, inc, amb, ct, truncated, error, interval, boundCell] = row;
    const head = one(stateLabel, /^([a-z_]+): (.+)$/, "state label");
    const iv = interval === "n/a" ? null : one(interval, new RegExp(String.raw`^\[(${NUM}), (${NUM})\]$`), "state interval");
    const bound = /^(upper|lower) ([\d.]+)$/.exec(boundCell);
    return {
      id: head[1],
      label: head[2],
      records: count(recordsCell),
      shareOfDeterminate: share,
      correct: count(c),
      incorrect: count(inc),
      ambiguous: count(amb),
      cantTell: count(ct),
      truncated: count(truncated),
      observedError: error === "n/a" ? null : { value: error, low: iv?.[1] ?? null, high: iv?.[2] ?? null },
      bound: bound ? { side: bound[1], value: bound[2] } : null,
      promise: promises.get(head[1]) ?? null,
    };
  });

  return {
    population: {
      records: count(records),
      complete: count(complete),
      correct: count(correct),
      ambiguous: count(ambiguous),
      incorrect: count(incorrect),
      cantTell: count(cantTell),
      determinate: count(determinate),
      incorrectPrevalence: estimate(prevalence),
    },
    bootstrap: { resamples, seedName: one(text, /seed name `([^`]+)`/, "seed name")[1] },
    methods,
    combinedMinusTokenOnlyAuroc: combinedOverToken.auroc,
    states,
  };
}

export function parseCombiner(text) {
  const selected = one(text, /\*\*Selected deployment candidate: `([a-z_]+)`\.\*\*/, "selected candidate")[1];
  const minDelta = one(text, /useful improvement means ΔAUROC ≥ ([\d.]+)/, "improvement threshold")[1];
  const rule = one(text, /Selection rule `([^`]+)`/, "selection rule")[1];
  const names = {
    "S1 (best single feature)": "single_feature",
    "semantic-only": "semantic_only",
    "token-only": "token_only",
    combined: "combined",
    "minimum selected-token probability (diagnostic only)": "minimum_probability_diagnostic",
  };
  const training = table(text, "Method").rows.map(([name, , auroc]) => {
    const id = names[name];
    if (!id) fail(`unknown training method "${name}"`);
    return { id, auroc };
  });
  const row = table(text, "Comparison").rows.find((r) => r[0] === "`combined` - `token_only`");
  if (!row) fail("no combined - token_only training comparison");
  const ci = one(row[2], new RegExp(String.raw`^\[(${NUM}), (${NUM})\]$`), "training interval");
  return {
    selected,
    rule,
    minDeltaAuroc: minDelta,
    trainingAuroc: training,
    combinedMinusTokenOnly: {
      deltaAuroc: row[1],
      low: ci[1],
      high: ci[2],
      deltaLogLoss: row[3],
      meetsMinDelta: row[5] === "yes",
      intervalAboveZero: row[6] === "yes",
      logLossNotWorse: row[7] === "yes",
      useful: row[8] === "**yes**",
    },
  };
}

export function parseCalibration(text) {
  const out = {};
  for (const m of text.matchAll(/^- `([a-z_]+)`: threshold z [^;]+; .*?bound ([\d.]+): calibration target \(one-sided (upper|lower) bound (<=|>=) ([\d.]+)\) \*\*(met|not met)\*\*/gm)) {
    out[m[1]] = { bound: m[2], side: m[3], comparison: m[4], target: m[5], met: m[6] === "met" };
  }
  if (!out.consistent || !out.high_risk) fail("calibration state targets not found");
  return out;
}

export async function build() {
  const read = async (path) => lf(await readFile(new URL(path, ROOT), "utf8"));
  const [final, combiner, calibration] = await Promise.all([read(FINAL), read(COMBINER), read(CALIBRATION)]);
  const figures = await Promise.all(
    FIGURES.map(async (f) => {
      const path = `docs/figures/final_test/${f.file}`;
      const bytes = await readFile(new URL(path, ROOT));
      const size = /^<svg [^>]*\bwidth="(\d+)" height="(\d+)"/.exec(bytes.toString("utf8"));
      if (!size) fail(`no width and height on the root of ${path}`);
      return { ...f, source: path, sha256: sha256(bytes), width: Number(size[1]), height: Number(size[2]), bytes };
    }),
  );
  const data = {
    sources: {
      finalTest: { path: FINAL, sha256: sha256(final) },
      combinerSelection: { path: COMBINER, sha256: sha256(combiner) },
      calibration: { path: CALIBRATION, sha256: sha256(calibration) },
      figures: figures.map(({ id, source, sha256: hash, width, height }) => ({ id, source, sha256: hash, width, height })),
    },
    finalTest: parseFinal(final),
    selection: parseCombiner(combiner),
    calibrationTargets: parseCalibration(calibration),
  };
  const module =
    "// GENERATED by scripts/sync-results.mjs from the tracked evaluation reports; do not edit by hand.\n" +
    "// Run `npm run results:sync` after a report changes; `npm run results:check` fails if this is stale.\n" +
    'import type { Results } from "./types.ts";\n\n' +
    `export const RESULTS: Results = ${JSON.stringify(data, null, 2)};\n`;
  return { module, figures };
}

async function main() {
  const { module, figures } = await build();
  if (process.argv.includes("--check")) {
    const stale = [];
    if (lf(await readFile(OUT_MODULE, "utf8").catch(() => "")) !== module) stale.push("src/results/results.gen.ts");
    for (const f of figures) {
      const copy = await readFile(new URL(f.file, OUT_FIGURES)).catch(() => null);
      if (!copy || sha256(copy) !== f.sha256) stale.push(`src/results/figures/${f.file}`);
    }
    if (stale.length) {
      console.error(`stale: ${stale.join(", ")}. Run \`npm run results:sync\`.`);
      process.exit(1);
    }
    console.log("src/results matches the tracked evaluation reports and figures.");
    return;
  }
  await mkdir(OUT_FIGURES, { recursive: true });
  await writeFile(OUT_MODULE, module);
  for (const f of figures) await writeFile(new URL(f.file, OUT_FIGURES), f.bytes);
  console.log(`wrote src/results/results.gen.ts and ${String(figures.length)} figures`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
