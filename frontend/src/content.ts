// Reviewed copy for the Results, How it works and Failure lab areas and the section navigation.
// Rules (CLAUDE.md, docs/UI_BEHAVIOUR.md): an uncertainty signal, never a truth claim. No evaluation
// number is written here: every number on these pages comes from src/results/results.gen.ts, which
// is generated from the tracked reports and checked against them.

export const NAV = {
  label: "SecondLook sections",
  items: {
    analyze: "Analyze",
    results: "Evidence",
    "how-it-works": "How it works",
    "failure-lab": "Failure lab",
  },
  /** The reference pages sit under one compact Learn control (D56). */
  learn: "Learn",
  learnListLabel: "Learn pages",
} as const;

/** Display names of the evaluated methods, by report id. */
export const METHOD_NAMES: Record<string, string> = {
  single_feature: "Single-feature baseline",
  semantic_only: "Semantic-only",
  token_only: "Token-only (deployed)",
  combined: "Combined",
  minimum_probability_diagnostic: "Minimum-probability diagnostic",
};

export const METHOD_ROLES: Record<string, string> = {
  single_feature: "The best single token feature, chosen on training.",
  semantic_only: "Sample-disagreement features only.",
  token_only: "Four token features. Selected on training; the risk model this app uses.",
  combined: "Token and sample-disagreement features together.",
  minimum_probability_diagnostic: "The lowest selected-token probability, uncalibrated. Reference only; never eligible.",
};

export const RESULTS_COPY = {
  /** The Evidence page states first that it is system-level, not about the current question (D56). */
  scope: { label: "System evidence", note: "Not an analysis of your current question." },
  heading: "Evaluation results",
  lead: "How the frozen pipeline did on the untouched TriviaQA final test. Every number below is read from the tracked evaluation reports.",
  /** The Evidence opening (D58): achievements first, every value from results.gen.ts. */
  hero: {
    heading: "Final-test highlights · deployed token-only risk",
    metricLabel: "Ranking · AUROC",
    interval: (low: string, high: string) => `95% interval [${low}, ${high}]`,
    metricExplain:
      "Pick one answer labelled incorrect and one labelled correct: this is how often the risk ranked the incorrect one higher. 0.5 is chance; 1 is perfect ranking.",
    auprcLabel: "Precision-recall · AUPRC",
    auprcExplain: (prevalence: string) =>
      `Incorrect answers as the positive class. A random ranking would score about the incorrect prevalence, ${prevalence}.`,
    eceLabel: "Calibration error · ECE, equal-mass bins",
    eceExplain: "Average gap between stated risk and observed error. 0 is perfect calibration.",
    scope: (determinate: string, records: string) =>
      `Untouched TriviaQA final test: ${determinate} determinate answers of ${records} analysed. Aggregate results: they say nothing certain about any single answer.`,
    separationLabel: "Observed error by answer state",
    count: (incorrect: string, determinate: string) => `${incorrect} of ${determinate} labelled incorrect`,
    separationNote: "Share of each state's determinate answers labelled incorrect. Bars are drawn on one 0–1 scale; no final-test answer was Can't tell.",
  },
  reading: {
    heading: "How to read this evidence",
    items: [
      "These are aggregate results on held-out questions. They describe groups of answers and say nothing certain about any individual answer, including one you ask.",
      "Incorrect is the positive class: AUROC and AUPRC measure how well the risk ranks answers labelled incorrect above answers labelled correct.",
      "Labels are automatic. Ambiguous answers are counted but excluded from the binary metrics; the rest are determinate.",
      "Square brackets give 95% intervals. Intervals and sample counts matter: read every number with them.",
    ],
    bootstrap: (resamples: number) =>
      `Metric intervals are paired bootstrap percentile intervals (${resamples.toLocaleString("en")} resamples); state intervals are Clopper–Pearson.`,
  },
  population: {
    heading: "Final-test population",
    records: "Records",
    complete: "Complete analyses",
    cantTell: "Can't tell",
    determinate: "Determinate",
    correct: "Labelled correct",
    ambiguous: "Ambiguous",
    incorrect: "Labelled incorrect",
    prevalence: "Incorrect prevalence",
    prevalenceNote:
      "Most answers in this test were labelled incorrect, so a risk score that ranked answers at random would still have an AUPRC near the prevalence.",
  },
  deployed: {
    heading: "Deployed risk model: token-only",
    metrics: {
      auroc: { name: "AUROC", help: "Ranking: 0.5 is chance, 1 is perfect." },
      auprc: { name: "AUPRC", help: "Ranking with incorrect as the positive class; compare with the prevalence." },
      brier: { name: "Brier score", help: "Mean squared error of the risk; lower is better." },
      logLoss: { name: "Log loss", help: "Penalises confident misses; lower is better." },
      eceEqualMass: { name: "ECE, equal-mass bins", help: "Average gap between stated risk and observed error; lower is better." },
    },
  },
  states: {
    heading: "Answer states on the final test",
    lead: "Each completed analysis gets a state from the frozen thresholds. Observed error is the share labelled incorrect among the state's determinate answers.",
    caption: "Final-test answers by state, with exact counts",
    columns: {
      state: "State",
      records: "Records",
      correct: "Labelled correct",
      incorrect: "Labelled incorrect",
      ambiguous: "Ambiguous",
      determinate: "Determinate",
      error: "Observed error",
      interval: "95% interval",
      promise: "Group promise",
    },
    noPromise: "No promise",
    none: "None in this final-test run",
    promise: (side: string, bound: string, comparison: string, target: string) =>
      `One-sided ${side} bound ${bound} ${comparison === "<=" ? "≤" : "≥"} ${target}`,
    met: "met",
    metNarrowly: "met narrowly",
    notMet: "not met",
    calibration: (bound: string) => `Calibration-partition bound: ${bound}`,
    consistentNote: (incorrect: number, determinate: number) =>
      `${incorrect.toLocaleString("en")} of ${determinate.toLocaleString("en")} determinate Consistent answers were labelled incorrect. Agreement among samples is not proof of truth.`,
    boundsNote:
      "Bounds describe groups of answers under sampling and exchangeability assumptions. They were fixed on the calibration partition before the final test and checked on it independently.",
  },
  methods: {
    heading: "Method comparison",
    caption: "Training selection and final-test performance by method",
    columns: {
      method: "Method",
      role: "What it uses",
      training: "Training AUROC",
      auroc: "Final-test AUROC",
      auprc: "AUPRC",
      brier: "Brier",
      logLoss: "Log loss",
      ece: "ECE (equal-mass)",
    },
    trainingNote:
      "Training AUROC is out-of-fold on the training partition, before calibration; final-test values are calibrated. n/a: the diagnostic is not calibrated.",
  },
  selection: {
    heading: "Why is the deployed model token-only?",
    lead: (minDelta: string) => `Before testing, the combined model had to improve AUROC by at least +${minDelta} over token-only.`,
    axis: "AUROC gain of combined over token-only",
    axisNote: "Linear scale from 0 to +0.006. On AUROC's 0–1 scale every gain shown here is under one hundredth.",
    required: "Required gain",
    training: "Training gain",
    test: "Final test — reported only",
    testNote: "not used to change the selected model",
    intervalNote: "Lines show 95% intervals.",
    decisionLabel: "Decision",
    decision: "Token-only",
    decisionWhy: (delta: string, minDelta: string) => `Training gain (${delta}) did not reach the required +${minDelta}.`,
    protocol: "Protocol detail",
    logLoss: (delta: string) => `Log loss, combined minus token-only on training: ${delta}, so log loss was not worse.`,
    selectedOnTraining: (rule: string, minDelta: string) =>
      `The method was chosen on the training partition only, before calibration and before the final test, by the frozen rule ${rule}: a more complex method is used only if it improves AUROC by at least ${minDelta} over every simpler method, with a paired interval above zero and no worse log loss.`,
    trainingGap: (delta: string, low: string, high: string, minDelta: string) =>
      `On training, combined improved AUROC over token-only by only ${delta} (95% interval [${low}, ${high}]), below the required ${minDelta}. Token-only was selected.`,
    testGap: (delta: string, low: string, high: string) =>
      `On the final test, combined was ${delta} above token-only in AUROC ([${low}, ${high}]). This is reported, not acted on: the deployed method was not changed after the final-test results were seen.`,
    semantic:
      "Sample disagreement still matters in the app. The five sampled answers and their meaning groups remain inspectable evidence, and agreement gates the Consistent state: all five samples must share one meaning group. Semantic features are not inputs to the deployed token-only risk model.",
  },
  figures: {
    heading: "Evidence curves",
    note: "Two tracked final-test report figures, shown unchanged: copied byte for byte from the repository and checked by SHA-256.",
    fullSize: "Open full-size figure",
    opensInNewTab: "opens in a new tab",
    more: "Additional calibration diagnostics, including equal-width bins, are documented in the final-test report.",
    items: {
      selective_risk: {
        letter: "A",
        question: "Does abstaining help?",
        takeaway:
          "Keeping the lowest-risk answers first, the share labelled incorrect among the kept answers falls steadily as coverage falls for the deployed token-only model.",
        title: "Selective risk against coverage",
        alt: "Line chart from the final-test report: selective risk against coverage for four methods. Answers are kept from the lowest calibrated risk upwards; for the deployed token-only model the share of kept answers labelled incorrect falls as fewer answers are kept.",
        caption:
          "Final test, four methods. Answers are kept in order of lowest calibrated risk; risk is the share of kept answers labelled incorrect, at coverage from 5% to 100% in 5% steps.",
      },
      reliability_equal_mass: {
        letter: "B",
        question: "Is the deployed risk calibrated?",
        takeaway:
          "Equal-mass bins compare predicted risk with observed error on the untouched final test. Points near the dashed diagonal mean the stated risk matched the observed error in that bin; read the token_only (deployment) panel.",
        title: "Reliability, equal-mass bins",
        alt: "Reliability diagram from the final-test report, four panels, one per method: mean calibrated risk of an incorrect answer against the observed error rate in ten bins with the same number of answers each, with Wilson 95% intervals and a dashed line for perfect calibration.",
        caption:
          "Final test, determinate answers, ten bins with the same number of answers each. Points show observed error per bin with Wilson 95% intervals; the dashed line is perfect calibration.",
      },
    } as Record<string, { letter: string; question: string; takeaway: string; title: string; alt: string; caption: string }>,
  },
  limits: {
    heading: "Limits of this evidence",
    items: [
      "In-distribution only: one dataset (TriviaQA), one model, one prompt and one sampling seed. No out-of-distribution result exists yet.",
      "Labels are automatic and have known limits; ambiguous answers are excluded from binary metrics.",
      "The model may have seen TriviaQA questions during pretraining.",
      "Group-level bounds say nothing certain about an individual answer.",
    ],
  },
} as const;

export const HOW_COPY = {
  heading: "How it works",
  lead: "SecondLook measures how a local model produced an answer. It does not look up facts.",
  concepts: {
    heading: "Three readings of every answer",
    /** One note for the section; each drawing also carries its own accessible description. */
    illustration: "Diagrams are illustrative, not model output.",
    items: [
      {
        id: "tokens",
        name: "Token confidence",
        text: "How expected each generated token was.",
        art: "Illustration: four tokens of one answer, each with its own mark; one token is far less expected than the rest.",
      },
      {
        id: "samples",
        name: "Repeated answers",
        text: "Whether five fresh attempts agree in meaning.",
        /** Exact role of sample agreement: shown, guards Consistent, not truth, not a fitted input. */
        note: "Displayed as evidence and required for Consistent. Agreement neither proves truth nor enters the fitted risk model.",
        art: "Illustration: five sampled answers; four join meaning group A and one forms group B.",
      },
      {
        id: "risk",
        name: "Calibrated risk",
        text: "How often answers with similar token patterns were wrong in calibration data.",
      },
    ],
    stripCaption: "Observed error on the untouched final test",
    stripAxis: ["0%", "50%", "100%"],
  },
  pipeline: {
    heading: "From question to state",
    /** In the order of the step drawings (graphics/StageIcon.tsx), one name per drawing. */
    names: ["Question", "Model answer", "Token signals + five samples", "Meaning groups", "Risk model", "Thresholds + guard", "State"],
    detail: "Each step in detail",
    steps: [
      { name: "Question", text: "You type a short factual question. It never leaves this computer." },
      {
        name: "Concise answer",
        text: "The local model (Qwen2.5-1.5B-Instruct) writes the shortest direct answer it can, taking its most likely token at each step.",
      },
      {
        name: "Token uncertainty and five samples",
        text: "While answering, SecondLook records how likely each chosen token was. Then the model answers the same question five more times with sampling.",
      },
      {
        name: "Meaning groups",
        text: "A language-inference model compares the answers and groups the ones that mean the same thing.",
      },
      {
        name: "Frozen risk model",
        text: "A token-only logistic model, fitted on training questions and calibrated on separate questions, turns four token measurements into an estimated risk of an incorrect answer.",
      },
      {
        name: "Agreement guard and thresholds",
        text: "Frozen thresholds on that risk, plus a check that all five samples share one meaning group, decide the state.",
      },
      {
        name: "State",
        text: "Consistent — lower risk, Uncertain, High risk — verify, or Can't tell if the analysis could not finish.",
      },
    ],
  },
  choices: {
    heading: "Design choices and their limits",
    items: [
      {
        term: "Agreement is not truth.",
        text: "A model can repeat the same wrong answer five times. Agreement lowers measured uncertainty; it does not make the answer right.",
      },
      {
        term: "Answers stay short.",
        text: "The current calibration covers concise factual answers—not paragraphs.",
        moreLabel: "Why answers stay short",
        more: "The evaluation and calibration cover concise factual answers, so the app asks the model for one. A long answer can hide one wrong detail inside otherwise stable text.",
      },
      {
        term: "The risk model is token-only.",
        text: "Sample-disagreement features did not improve enough under the rule fixed before testing.",
        moreLabel: "Why token-only",
        more: "A frozen selection rule, fixed on the training partition before calibration and testing, required the combined model to beat token-only by a set AUROC margin. It did not, so the risk model uses four token features only. Sample agreement still guards the Consistent state. The exact comparison, with its intervals, is on the Results page.",
      },
    ],
  },
  technical: {
    heading: "Technical definitions",
    items: [
      {
        term: "Selected-token probability p",
        text: "How expected the chosen token was. Exactly: the softmax of the model's raw next-token logits over the full vocabulary, at the token greedy decoding chose, computed before any sampling processor. A low value means the model had other likely options at that step.",
      },
      { term: "Surprisal", text: "How unexpected the chosen token was: −ln p, in nats. It is high when the probability is low." },
      {
        term: "Entropy",
        text: "How spread out the whole next-token distribution q was: −Σ q ln q, in nats. High when many tokens were plausible, low when one clearly dominated.",
      },
      {
        term: "Sampled-answer disagreement",
        text: "Whether the five repeated answers differ in meaning. Different wording with the same meaning counts as agreement. Semantic features are shown and gate the Consistent state; they are not inputs to the deployed token-only risk model.",
      },
      {
        term: "Meaning groups",
        text: "Each pair of answers is compared in both directions with a cross-encoder language-inference model (cross-encoder/nli-deberta-v3-small), with the question as context. Two answers are equivalent only if each entails the other; groups follow a fixed, deterministic procedure. The rule is a provisional baseline and has not been validated.",
      },
      {
        term: "Token-only risk model",
        text: "L2-regularised logistic regression on mean negative log-likelihood, the negated 10th percentile of the selected-token log probabilities, mean token entropy and answer token count, fitted on the training partition.",
      },
      {
        term: "Calibrated risk",
        text: "A Platt calibrator fitted on the calibration partition maps the risk model's score to a probability: how often answers with similar measurements were labelled incorrect there. It is an estimate for that kind of answer, not a verdict on this one.",
      },
      {
        term: "States",
        text: "Consistent: risk score at or below the lower threshold and all five samples in one meaning group. High risk: score at or above the upper threshold. Uncertain: everything else that completed. Can't tell: the analysis or its risk could not be computed. Thresholds were chosen on the calibration partition by a frozen rule.",
      },
    ],
  },
} as const;

export type LabVisual = "agree-wrong" | "rare-tokens" | "split-word" | "no-reference";

export interface LabExample {
  kind: "development" | "illustrative";
  text: string;
}

export interface LabCase {
  id: string;
  title: string;
  /** One sentence each, always visible. */
  what: string;
  why: string;
  visual: LabVisual;
  /** Accessible description of the conceptual drawing. */
  art: string;
  /** The longer explanation, behind the case's disclosure. */
  detail: string;
  example?: LabExample;
}

export interface LabMore {
  id: string;
  title: string;
  text: string;
  example?: LabExample;
}

export const LAB_COPY = {
  heading: "Failure lab",
  lead: "Where SecondLook can mislead—and how to read it safely.",
  rules:
    "Examples are labelled illustrations or development smoke checks—not final-test evidence. See Results for aggregate measurements.",
  whatLabel: "What happens",
  whyLabel: "Why",
  disclosure: "Example and detail",
  /** One note for the ledger; each drawing also carries its own accessible description. */
  conceptual: "Diagrams are conceptual.",
  illustrative: "Illustrative example — not model output",
  development: "Development smoke example — not part of the final-test measurement",
  consistentEvidence: (incorrect: number, determinate: number) =>
    `Final test: ${incorrect.toLocaleString("en")} of ${determinate.toLocaleString("en")} determinate Consistent answers were labelled incorrect (${((incorrect / determinate) * 100).toFixed(1)}%).`,
  highRiskEvidence: (correct: number, determinate: number) =>
    `Final test: ${correct.toLocaleString("en")} of ${determinate.toLocaleString("en")} determinate High-risk answers were labelled correct (${((correct / determinate) * 100).toFixed(1)}%).`,
  cases: [
    {
      id: "consistent-wrong",
      title: "Same answer. Still wrong.",
      what: "Five samples can repeat the same wrong answer with confident tokens, making it look low-risk.",
      why: "Agreement measures stability, not truth.",
      visual: "agree-wrong",
      art: "Five sampled answers converge on one meaning group that never meets the reference answer.",
      detail:
        "The model can give the same wrong answer every time, with high token probabilities. All five samples then agree, and the answer can land in Consistent. Consistency is not truth.",
      example: {
        kind: "development",
        text: "Asked “Name a country that borders both Germany and France.”, the primary answer and four of five samples were “Denmark” (one sample: “Belgium”). Denmark borders Germany but not France. This ran during development, before the risk model existed, so no state was assigned; it shows that answers can agree and still be wrong.",
      },
    },
    {
      id: "right-but-uncertain",
      title: "Right answer. High risk.",
      what: "A correct answer can receive high risk when its tokens are rare or unusual.",
      why: "Risk reflects how the model generated the answer, not whether it is true.",
      visual: "rare-tokens",
      art: "Token marks: a tall mark on a rare first token, then low marks, ending at the High risk triangle.",
      detail:
        "Uncommon names, unusual spellings, alternative wordings and answers split into many tokens raise token uncertainty. Rare strings are less expected even when they are right.",
      example: {
        kind: "illustrative",
        text: "The right answer is a rarely written surname. Its first pieces have low probability, so surprisal and entropy rise and the answer may land in Uncertain or High risk — verify.",
      },
    },
    {
      id: "tokenization",
      title: "One word. Several tokens.",
      what: "One visible word or number can split into several model tokens.",
      why: "Each token has its own uncertainty; answer length in tokens also affects risk.",
      visual: "split-word",
      art: "One word cut into three tokens, each with its own mark; the first mark is tall, the others low.",
      detail:
        "Token pieces are model internals, not ordinary words, and their boundaries rarely match words. A long number or name has more pieces than a short one.",
      example: {
        kind: "illustrative",
        text: "A long surname might be split into three or four pieces; most of its uncertainty can sit on the first piece, after which the rest is nearly certain. The actual split depends on the model's tokenizer.",
      },
    },
    {
      id: "no-single-answer",
      title: "No single factual answer.",
      what: "Opinions such as ‘Who is the best?’ have no single correct label, so the risk estimate is outside its measured scope.",
      why: "SecondLook was evaluated on concise factual questions with reference answers—not opinions or recommendations.",
      visual: "no-reference",
      art: "One question fanning out into five separate answers that never converge.",
      detail:
        "Opinion, recommendation, preference and “best” questions still receive a state and a risk, because SecondLook does not classify questions. Those numbers describe how the model generated its text, not how often such answers are right. A question with more than one reasonable reading, such as an unstated competition or time span, raises a similar problem.",
      example: {
        kind: "illustrative",
        text: "Asked who the best cricketer ever is, five samples might name five different players, each defensible by a different measure. None can be labelled correct, so there is no reference for the risk to describe.",
      },
    },
  ] satisfies LabCase[],
  more: {
    heading: "Three more ways it can mislead",
    items: [
      {
        id: "meaning-groups",
        title: "Meaning-group mistakes",
        text: "The inference model can split equivalent answers or merge different ones; this grouping rule has not been independently validated.",
        example: {
          kind: "illustrative",
          text: "A full name and its initials may land in different groups, making agreement look lower than it is; two different years may be joined, making it look higher.",
        },
      },
      {
        id: "domain-shift",
        title: "Domain shift",
        text: "Calibrated on TriviaQA, performance can degrade on medical, legal, niche, recent, multi-step or non-English questions; no out-of-distribution evaluation exists yet.",
      },
      {
        id: "hidden-detail",
        title: "One wrong detail",
        text: "Whole-answer signals can miss one incorrect detail inside an otherwise stable answer.",
        example: {
          kind: "illustrative",
          text: "Five samples all name the same person and the same wrong year. They agree in meaning, so the year's mistake does not show up as disagreement.",
        },
      },
    ] satisfies LabMore[],
  },
} as const;
