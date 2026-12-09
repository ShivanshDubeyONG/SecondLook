// SYNTHETIC review scenarios for the fake API. Every question, answer and number is invented
// for visual review; none is model output, a TriviaQA record or an evaluation result. Only
// GET /v1/about is real: it is the backend's own served copy (about.gen.ts).
import type { AppResult, Ready } from "../src/api/types.ts";
import { ABOUT } from "./about.gen.ts";
import { completeResult, pipelineFailure, savedRecord, type AltSpec, type PieceSpec } from "./build.ts";

const alts = (...pairs: [string, number][]): AltSpec[] => pairs.map(([text, p]) => ({ text, p }));
const piece = (text: string, p: number, ...pairs: [string, number][]): PieceSpec => ({
  text,
  p,
  alts: alts(...pairs),
});

// --- invented results -----------------------------------------------------------------------

const CONSISTENT = completeResult({
  question: "On the fictional island of Varenholm, what colour is the harbour lighthouse?",
  answer: {
    pieces: [
      piece("Pale", 0.86, ["Light", 0.07], ["White", 0.03], ["Blue", 0.02], [" pale", 0.01], ["The", 0.005]),
      piece(" blue", 0.981, [" white", 0.007], [" green", 0.004], [" grey", 0.002], [" yellow", 0.001], [".", 0.001]),
    ],
  },
  samples: [{ text: "Pale blue" }, { text: "Pale blue" }, { text: "Pale blue." }, { text: "Pale blue" }, { text: "It is pale blue" }],
  groups: [[0, 1, 2, 3, 4]],
  primaryEquivalent: [0, 1, 2, 3, 4],
  z: -1.62,
});

const UNCERTAIN = completeResult({
  question: "Which instrument does the fictional composer Ilse Marrow play in her debut quartet?",
  answer: {
    pieces: [
      piece("The", 0.58, ["Vi", 0.31], ["She", 0.05], ["C", 0.03], ["Il", 0.01], ["A", 0.005]),
      piece(" viola", 0.47, [" cello", 0.36], [" violin", 0.11], [" piano", 0.03], [" double", 0.01], [" oboe", 0.005]),
    ],
  },
  samples: [{ text: "The viola" }, { text: "Viola" }, { text: "The cello" }, { text: "Viola" }, { text: "The cello" }],
  groups: [[0, 1, 3], [2, 4]],
  primaryEquivalent: [0, 1, 3],
  z: 0.21,
});

const HIGH_RISK = completeResult({
  question: "In what year was the fictional Corvane Observatory founded?",
  answer: {
    pieces: [
      piece("1", 0.88, ["The", 0.06], ["It", 0.03], ["In", 0.02], ["2", 0.005], ["C", 0.002]),
      piece("8", 0.84, ["9", 0.13], ["7", 0.02], ["6", 0.004], ["5", 0.002], ["0", 0.001]),
      piece("4", 0.19, ["5", 0.33], ["6", 0.21], ["3", 0.14], ["7", 0.07], ["2", 0.04]),
      piece("7", 0.12, ["2", 0.17], ["9", 0.15], ["1", 0.14], ["5", 0.13], ["0", 0.12]),
    ],
    endP: 0.71,
    endAlts: alts([".", 0.22], [",", 0.03], [" (", 0.02], [" AD", 0.01], ["\n", 0.005]),
  },
  samples: [{ text: "1852" }, { text: "1847" }, { text: "1852" }, { text: "1861" }, { text: "In 1852" }],
  groups: [[0, 2, 4], [1], [3]],
  primaryEquivalent: [1],
  z: 1.94,
  timings: {
    primary_generation_seconds: 1.71,
    sampling_seconds: 1.12,
    nli_seconds: 0.34,
    clustering_seconds: 0.0005,
    total_seconds: 3.21,
  },
});

const SAMPLES_AGREE = completeResult({
  question: "Which spice gives the fictional Brennick river stew its colour?",
  answer: {
    pieces: [
      piece("S", 0.71, ["Tur", 0.16], ["Pap", 0.07], ["The", 0.03], ["Cur", 0.01], ["Red", 0.005]),
      piece("affron", 0.995, ["aff", 0.002], ["umac", 0.001], ["age", 0.0005], ["alt", 0.0004], ["esame", 0.0002]),
    ],
  },
  samples: [{ text: "Saffron" }, { text: "Saffron" }, { text: "Saffron." }, { text: "Saffron" }, { text: "Saffron" }],
  groups: [[0, 1, 2, 3, 4]],
  primaryEquivalent: [0, 1, 2, 3, 4],
  z: -0.31,
});

const MULTIPLE_GROUPS = completeResult({
  question: "What is the name of the ferry that crosses the fictional Lake Odrin?",
  answer: {
    pieces: [
      piece("The", 0.66, ["Silver", 0.18], ["Lake", 0.07], ["Gre", 0.04], ["Her", 0.02], ["O", 0.01]),
      piece(" Silver", 0.39, [" Grey", 0.24], [" Her", 0.12], [" Lake", 0.09], [" Od", 0.06], [" White", 0.04]),
      piece(" Heron", 0.83, [" Swan", 0.06], [" Gull", 0.04], [" Crane", 0.03], [" Star", 0.01], [" Pike", 0.008]),
    ],
  },
  samples: [{ text: "The Silver Heron" }, { text: "Silver Heron" }, { text: "The Grey Heron" }, { text: "The Heron" }, { text: "Lake Runner II" }],
  groups: [[0, 1, 3], [2], [4]],
  primaryEquivalent: [0, 1],
  z: 0.64,
});

const TRUNCATED = completeResult({
  question: "Describe the route of the fictional Halden coastal railway.",
  answer: {
    stoppedOnEos: false,
    pieces: [
      piece("It", 0.41, ["The", 0.38], ["From", 0.09], ["Starting", 0.05], ["Hal", 0.03], ["A", 0.01]),
      piece(" runs", 0.62, [" follows", 0.17], [" travels", 0.09], [" starts", 0.06], [" goes", 0.03], [" links", 0.01]),
      piece(" north", 0.33, [" from", 0.31], [" along", 0.18], [" south", 0.1], [" east", 0.04], [" west", 0.02]),
      piece(" from", 0.74, [" along", 0.14], [" through", 0.05], [",", 0.03], [" to", 0.02], [" past", 0.01]),
      piece(" Halden", 0.86, [" the", 0.07], [" Port", 0.03], [" H", 0.02], [" Old", 0.01], [" Mar", 0.005]),
      piece(" Quay", 0.28, [" Station", 0.34], [",", 0.14], [" harbour", 0.1], [" along", 0.06], [" Central", 0.04]),
      piece(" along", 0.51, [" through", 0.17], [",", 0.12], [" past", 0.09], [" to", 0.06], [" via", 0.03]),
      piece(" the", 0.92, [" a", 0.03], [" cliff", 0.02], [" Tem", 0.01], [" coastal", 0.008], [" low", 0.005]),
      piece(" chalk", 0.17, [" cliffs", 0.29], [" coast", 0.21], [" sea", 0.1], [" western", 0.07], [" rocky", 0.05]),
      piece(" cliffs", 0.88, [" coast", 0.05], [" shore", 0.03], [" headland", 0.02], [" ridge", 0.01], [" downs", 0.005]),
      piece(",", 0.57, [" to", 0.18], [" and", 0.12], [" past", 0.07], [" through", 0.03], [" of", 0.01]),
      piece(" through", 0.36, [" past", 0.3], [" crossing", 0.1], [" then", 0.09], [" stopping", 0.08], [" via", 0.04]),
      piece(" two", 0.21, [" the", 0.33], [" three", 0.18], [" Mer", 0.08], [" a", 0.07], [" several", 0.05]),
      piece(" tunnels", 0.64, [" short", 0.1], [" fishing", 0.08], [" small", 0.06], [" villages", 0.05], [" stations", 0.03]),
      piece(" and", 0.71, [" under", 0.09], [",", 0.08], [" beneath", 0.04], [" near", 0.03], [" before", 0.02]),
      piece(" over", 0.46, [" across", 0.27], [" past", 0.1], [" then", 0.08], [" along", 0.04], [" through", 0.02]),
      piece(" the", 0.82, [" a", 0.08], [" Mer", 0.04], [" two", 0.02], [" an", 0.01], [" Tem", 0.008]),
      piece(" Merrow", 0.38, [" Tem", 0.2], [" Od", 0.12], [" river", 0.08], [" estuary", 0.07], [" old", 0.05]),
      piece(" viaduct", 0.79, [" estuary", 0.08], [" river", 0.06], [" bridge", 0.04], [" Bridge", 0.01], [" crossing", 0.008]),
      piece(" before", 0.44, [",", 0.24], [" to", 0.15], [" and", 0.08], [" into", 0.04], [" towards", 0.03]),
      piece(" ending", 0.58, [" reaching", 0.21], [" terminating", 0.1], [" arriving", 0.05], [" turning", 0.03], [" joining", 0.01]),
      piece(" at", 0.91, [" in", 0.06], [" near", 0.01], [" beside", 0.008], [" on", 0.006], [" by", 0.004]),
      piece(" the", 0.47, [" Saltmere", 0.19], [" Port", 0.12], [" Ober", 0.06], [" Wen", 0.05], [" Cape", 0.04]),
      piece(" old", 0.29, [" harbour", 0.25], [" fishing", 0.12], [" town", 0.1], [" port", 0.09], [" ferry", 0.05]),
      piece(" harbour", 0.55, [" port", 0.17], [" ferry", 0.09], [" fishing", 0.07], [" quay", 0.05], [" station", 0.04]),
      piece(" station", 0.48, [" at", 0.21], [" of", 0.12], [" in", 0.07], [",", 0.06], [" terminus", 0.03]),
      piece(" in", 0.52, [" at", 0.22], [",", 0.11], [" near", 0.06], [" on", 0.04], [" of", 0.02]),
      piece(" Saltmere", 0.61, [" Wen", 0.13], [" Port", 0.09], [" Cape", 0.05], [" the", 0.04], [" Ober", 0.03]),
      piece(",", 0.56, [".", 0.37], [" Bay", 0.03], [" after", 0.01], [" via", 0.006], [" where", 0.004]),
      piece(" where", 0.47, [" a", 0.17], [" with", 0.12], [" which", 0.1], [" about", 0.07], [" stopping", 0.04]),
      piece(" it", 0.66, [" the", 0.15], [" passengers", 0.1], [" trains", 0.05], [" a", 0.02], [" ferries", 0.01]),
      piece(" meets", 0.4, [" connects", 0.32], [" joins", 0.13], [" links", 0.06], [" terminates", 0.04], [" ends", 0.02]),
    ],
  },
  samples: [
    { text: "It runs north from Halden Quay along the chalk cliffs to Saltmere." },
    { text: "The railway follows the coast from Halden Station, crossing the Merrow viaduct and passing through two tunnels before it", truncated: true },
    { text: "It runs north along the cliffs from Halden to Saltmere." },
    { text: "From Halden Quay it follows the cliffs north to Saltmere harbour." },
    { text: "It travels south from Halden through three tunnels to Port Wen." },
  ],
  groups: [[0, 2, 3], [1], [4]],
  primaryEquivalent: [0, 2],
  z: 0.43,
  timings: {
    primary_generation_seconds: 3.86,
    sampling_seconds: 3.41,
    nli_seconds: 0.52,
    clustering_seconds: 0.0006,
    total_seconds: 7.84,
  },
});

const MISSING_OFFSETS = completeResult({
  question: "What motto is carved above the gate of the fictional city of Ambrel?",
  answer: {
    offsetsUnavailable: "reencoded_ids_mismatch",
    pieces: [
      piece("Light", 0.54, ["“", 0.2], ["The", 0.11], ["Stand", 0.06], ["By", 0.04], ["Hold", 0.02]),
      piece(" before", 0.37, [" after", 0.21], [" over", 0.13], [" against", 0.12], [" beyond", 0.08], [" for", 0.05]),
      piece(" the", 0.89, [" all", 0.04], [" tide", 0.03], [" every", 0.02], [" dark", 0.01], [" our", 0.005]),
      piece(" tide", 0.42, [" storm", 0.23], [" dark", 0.16], [" night", 0.09], [" sea", 0.05], [" dawn", 0.03]),
    ],
  },
  samples: [{ text: "Light before the tide" }, { text: "Light before the tide" }, { text: "Light over the storm" }, { text: "Light before the tide" }, { text: "Hold the gate" }],
  groups: [[0, 1, 3], [2], [4]],
  primaryEquivalent: [0, 1, 3],
  z: -0.12,
});

const UNICODE_SPANS = completeResult({
  question: "Which animal is painted on the flag of the fictional port of Saltmere?",
  answer: {
    pieces: [
      piece("A", 0.73, ["The", 0.19], ["Wh", 0.03], ["Bl", 0.02], ["Gull", 0.01], ["An", 0.01]),
      piece(" whale", 0.91, [" gull", 0.03], [" fish", 0.02], [" blue", 0.015], [" seal", 0.01], [" ship", 0.005]),
      {
        text: " \u{1F40B}",
        p: 0,
        fragmentPrefix: " ",
        fragments: [
          { p: 0.31, alts: alts([".", 0.44], [" (", 0.12], [",", 0.05], [" and", 0.03], [" on", 0.02]) },
          { p: 0.97, alts: alts(["\uFFFD", 0.02], ["\uFFFD ", 0.004], [" ", 0.002], [".", 0.001], ["!", 0.0005]) },
        ],
      },
    ],
  },
  samples: [{ text: "A whale" }, { text: "A whale \u{1F40B}" }, { text: "The whale" }, { text: "A blue whale" }, { text: "A whale" }],
  groups: [[0, 1, 2, 4], [3]],
  primaryEquivalent: [0, 1, 2, 4],
  z: -1.08,
});

// A low invented score with split samples: the agreement guard keeps it out of Consistent.
const GUARD_BLOCKED = completeResult({
  question: "What is the name of the fictional Varenholm lighthouse keeper's dog?",
  answer: {
    pieces: [
      piece("B", 0.83, ["Sk", 0.07], ["The", 0.04], ["Fl", 0.02], ["Ro", 0.01], ["Mo", 0.005]),
      piece("ram", 0.94, ["ran", 0.03], ["ill", 0.01], ["ro", 0.008], ["ell", 0.004], ["ark", 0.002]),
      piece("ble", 0.97, ["bles", 0.012], ["bel", 0.006], ["ley", 0.004], ["by", 0.002], ["well", 0.001]),
    ],
  },
  samples: [{ text: "Bramble" }, { text: "Bramble" }, { text: "Skipper" }, { text: "Bramble" }, { text: "Bramble" }],
  groups: [[0, 1, 3, 4], [2]],
  primaryEquivalent: [0, 1, 3, 4],
  z: -1.21,
});

const RISK_FAILURE = completeResult({
  question: "Which bird nests on the roof of the fictional Tollen weather station?",
  answer: {
    pieces: [
      piece("Storks", 0.44, ["Gull", 0.23], ["A", 0.14], ["The", 0.1], ["Sw", 0.04], ["Ravens", 0.02]),
    ],
  },
  samples: [{ text: "Storks" }, { text: "A gull" }, { text: "Storks" }, { text: "Ravens" }, { text: "Storks" }],
  groups: [[0, 2, 4], [1], [3]],
  primaryEquivalent: [0, 2, 4],
  z: null,
});

const PIPELINE_FAILURE = pipelineFailure({
  question: "Which festival lights the fictional town of Wenmouth each winter?",
  answer: {
    pieces: [
      piece("The", 0.61, ["Lantern", 0.2], ["Wen", 0.08], ["Candle", 0.05], ["Mid", 0.03], ["A", 0.01]),
      piece(" Lantern", 0.72, [" Winter", 0.11], [" Wen", 0.07], [" Festival", 0.04], [" Candle", 0.03], [" Star", 0.01]),
      piece(" Walk", 0.38, [" Festival", 0.33], [" Night", 0.14], [" Fair", 0.07], [" March", 0.04], [" Parade", 0.02]),
    ],
  },
  samples: [{ text: "The Lantern Walk" }, { text: "Lantern Night" }, { text: "The Lantern Festival" }, { text: "The Lantern Walk" }, { text: "Candlemark" }],
  failedStage: "nli",
  reasonCode: "nli_scoring_failed",
  message: "The answers could not be compared.",
});

// --- readiness ------------------------------------------------------------------------------

// --- synthetic history -----------------------------------------------------------------------
// Fictional saved results for the history drawer, newest first. They are fixtures with invented
// save times, not records from the application database.

export const SEEDED_HISTORY: readonly AppResult[] = [
  savedRecord(MULTIPLE_GROUPS, "seed-1", "2026-12-09T08:42:10.512Z"),
  savedRecord(HIGH_RISK, "seed-2", "2026-12-08T17:05:44.031Z"),
  savedRecord(CONSISTENT, "seed-3", "2026-12-08T16:58:02.904Z"),
  savedRecord(PIPELINE_FAILURE, "seed-4", "2026-12-07T11:20:37.118Z"),
];

const READY: Ready = {
  status: "ready",
  busy: false,
  reason_code: null,
  message: "Ready.",
  components: { risk_artifacts: "ready", models: "ready", history: "ready" },
};
const LOADING: Ready = {
  status: "loading",
  busy: false,
  reason_code: null,
  message: "Models are loading. This can take a minute.",
  components: { risk_artifacts: "ready", models: "loading", history: "ready" },
};
const UNAVAILABLE: Ready = {
  status: "unavailable",
  busy: false,
  reason_code: "models_not_cached",
  message: "The pinned models are not in the local model cache. Nothing is downloaded automatically.",
  components: { risk_artifacts: "ready", models: "unavailable", history: "ready" },
};

const READY_NO_HISTORY: Ready = {
  ...READY,
  components: { risk_artifacts: "ready", models: "ready", history: "unavailable" },
};

// --- scenarios ------------------------------------------------------------------------------

export type AnalyzeOutcome =
  | { kind: "result"; result: AppResult }
  | { kind: "error"; status: number; code: string; message: string };

export interface Scenario {
  id: string;
  label: string;
  ready: Ready;
  analyze: AnalyzeOutcome;
  /** Delay before /v1/analyze answers, so the analyzing state can be reviewed. */
  delayMs: number;
  /** The fake server drops every /v1 connection (backend unreachable). */
  unreachable?: boolean;
  /** Developer preview only: pre-fill the question field. */
  initialQuestion?: string;
  /** Synthetic history: seeded (default), emptied on selection, or unavailable (503). */
  history?: "seeded" | "empty" | "unavailable";
}

const ok = (result: AppResult): AnalyzeOutcome => ({ kind: "result", result });
const show = (id: string, label: string, result: AppResult, extra: Partial<Scenario> = {}): Scenario => ({
  id,
  label,
  ready: READY,
  analyze: ok(result),
  delayMs: 1600,
  // Pre-fills the question only: a result appears after the developer presses Analyze.
  initialQuestion: result.question ?? "",
  ...extra,
});

export const SCENARIOS: readonly Scenario[] = [
  show("consistent", "Consistent result", CONSISTENT),
  { id: "idle", label: "Idle / initial", ready: READY, analyze: ok(CONSISTENT), delayMs: 1600 },
  { id: "loading", label: "Models loading", ready: LOADING, analyze: ok(CONSISTENT), delayMs: 1600 },
  { id: "unavailable", label: "Models unavailable", ready: UNAVAILABLE, analyze: ok(CONSISTENT), delayMs: 1600 },
  show("analyzing", "Analyzing (long delay)", CONSISTENT, { delayMs: 30 * 60 * 1000 }),
  show("uncertain", "Uncertain result", UNCERTAIN),
  show("high-risk", "High-risk result", HIGH_RISK),
  show("pipeline-failure", "Can't tell — pipeline failure", PIPELINE_FAILURE),
  show("risk-failure", "Can't tell — risk failure", RISK_FAILURE),
  {
    id: "unreachable",
    label: "Backend unreachable",
    ready: READY,
    analyze: ok(CONSISTENT),
    delayMs: 0,
    unreachable: true,
  },
  show("busy", "Busy (409)", CONSISTENT, {
    analyze: {
      kind: "error",
      status: 409,
      code: "analyzer_busy",
      message: "Another analysis is running. Try again when it finishes.",
    },
    delayMs: 400,
  }),
  {
    id: "invalid-question",
    label: "Invalid question",
    ready: READY,
    analyze: ok(CONSISTENT),
    delayMs: 400,
    initialQuestion: "Which bell rings first at the fictional Ostry\u0007 abbey?",
  },
  show("missing-offsets", "Missing character offsets", MISSING_OFFSETS),
  show("unicode-spans", "Overlapping Unicode token spans", UNICODE_SPANS),
  show("truncated", "Truncated answer", TRUNCATED),
  show("samples-agree", "Samples all agree (still Uncertain)", SAMPLES_AGREE),
  show("multiple-groups", "Samples form multiple meaning groups", MULTIPLE_GROUPS),
  show("guard-blocked", "Low score, samples split (agreement guard)", GUARD_BLOCKED),
  { id: "history-empty", label: "History empty", ready: READY, analyze: ok(CONSISTENT), delayMs: 1600, history: "empty" },
  {
    id: "history-unavailable",
    label: "History unavailable",
    ready: READY_NO_HISTORY,
    analyze: ok(CONSISTENT),
    delayMs: 1600,
    history: "unavailable",
  },
];

/** Fixture mode opens idle: no result until Analyze is pressed. */
export const DEFAULT_SCENARIO = "idle";

export function findScenario(id: string): Scenario | undefined {
  return SCENARIOS.find((s) => s.id === id);
}

export { ABOUT };
