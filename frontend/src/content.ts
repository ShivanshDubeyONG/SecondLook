// Reviewed copy for the Results, How it works and Failure lab areas and the section navigation.
// Rules (CLAUDE.md, docs/UI_BEHAVIOUR.md): an uncertainty signal, never a truth claim. No evaluation
// number is written here: every number on these pages comes from src/results/results.gen.ts, which
// is generated from the tracked reports and checked against them.

export const NAV = {
  label: "SecondLook sections",
  items: {
    analyze: "Analyze",
    results: "Results",
    "how-it-works": "How it works",
    "failure-lab": "Failure lab",
  },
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
  heading: "Evaluation results",
  lead: "How the frozen pipeline did on the untouched TriviaQA final test. Every number below is read from the tracked evaluation reports.",
  hero: {
    metricLabel: "Token-only AUROC on the final test",
    interval: (low: string, high: string) => `95% interval [${low}, ${high}]`,
    metricExplain:
      "Pick one answer labelled incorrect and one labelled correct: this is how often the risk ranked the incorrect one higher. 0.5 is chance; 1 is perfect ranking.",
    scope: (determinate: string) => `Aggregate over ${determinate} determinate final-test answers. It says nothing certain about any single answer.`,
    separationLabel: "Observed error by answer state",
    count: (incorrect: string, determinate: string) => `${incorrect} of ${determinate} labelled incorrect`,
    separationNote: "Share of each state's determinate answers labelled incorrect. Bars are drawn on one 0–1 scale; no final-test answer was Can't tell.",
  },
  reading: {
    heading: "How to read these numbers",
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
    heading: "Why the deployed model is token-only",
    lead: "A rule fixed before testing: use the combined model only if it beats token-only by a clear margin on training.",
    axis: "AUROC gain of combined over token-only",
    axisNote: "Linear scale from 0 to +0.006. On AUROC's 0–1 scale every gain shown here is under one hundredth.",
    required: "Required gain",
    training: "Training gain",
    test: "Final-test gain",
    testNote: "reported, not used to change the model",
    intervalNote: "Lines show 95% intervals.",
    decisionLabel: "Decision",
    decision: "Token-only",
    decisionWhy: (delta: string, minDelta: string) => `${delta} on training is below the required +${minDelta}.`,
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
    heading: "Figures",
    note: "The tracked final-test figures, copied byte for byte from the repository and checked by SHA-256.",
    items: {
      selective_risk: {
        title: "Selective risk",
        alt: "Line chart of selective risk against coverage for the four methods on the final test: the share of answers labelled incorrect among those kept, when the lowest-risk answers are kept first.",
        caption: "Risk among kept answers as coverage grows, keeping the lowest calibrated risk first.",
      },
      reliability_equal_mass: {
        title: "Reliability, equal-mass bins",
        alt: "Four reliability panels, one per method, with equal-count bins: mean calibrated risk against observed error rate, with Wilson 95% intervals.",
        caption: "Stated risk against observed error, ten bins of equal size.",
      },
      reliability_equal_width: {
        title: "Reliability, equal-width bins",
        alt: "Four reliability panels, one per method, with bins of equal probability width: mean calibrated risk against observed error rate, with Wilson 95% intervals.",
        caption: "Stated risk against observed error, ten bins of equal width; some bins are empty.",
      },
    } as Record<string, { title: string; alt: string; caption: string }>,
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
  sources: {
    heading: "Sources",
    note: "This page is generated from these tracked files; a check fails if any of them changes.",
  },
} as const;

export const HOW_COPY = {
  heading: "How it works",
  lead: "A small local model answers your question. SecondLook then measures how unsure the model was. It looks nothing up.",
  concepts: {
    heading: "Three readings of every answer",
    illustration: "Illustration — not model output",
    items: [
      {
        id: "tokens",
        name: "Token confidence",
        text: "How expected each part of the generated answer was.",
      },
      {
        id: "samples",
        name: "Repeated answers",
        text: "Whether five fresh attempts agree in meaning.",
        /** Short facts about the role of sample agreement, shown as a ruled list, not a paragraph. */
        facts: ["Shown as evidence", "Required for Consistent", "Not proof of truth", "Not an input to the risk model"],
      },
      {
        id: "risk",
        name: "Calibrated risk",
        text: "How often answers with similar token patterns were wrong in calibration data.",
      },
    ],
    stripCaption: "Share labelled incorrect in each state on the untouched final test",
    stripAxis: ["0", "0.5", "1"],
  },
  pipeline: {
    heading: "From question to state",
    /** In the order of the step drawings (graphics/StageIcon.tsx), one name per drawing. */
    names: ["Question", "Answer", "Token readings and five samples", "Meaning groups", "Risk model", "Thresholds and guard", "State"],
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
    more: "Why",
    items: [
      {
        term: "Agreement is not truth.",
        text: "A model can repeat the same wrong answer five times. Agreement lowers measured uncertainty; it does not make an answer right.",
      },
      {
        term: "Answers are deliberately short.",
        text: "Paragraph answers are not supported by the current calibration.",
        more: "The evaluation and calibration cover concise factual answers, so the app asks the model for one. A long answer can hide one wrong detail inside otherwise stable text.",
      },
      {
        term: "Token-only was selected by a frozen rule.",
        text: "Adding sample-disagreement features did not clear the improvement fixed before testing.",
        more: "So the risk model uses four token features only. Sample agreement still guards the Consistent state. The comparison, with its intervals, is on the Results page.",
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
  lead: "Ways SecondLook's signal can mislead. Knowing them is part of using it.",
  rules:
    "Examples here are hand-written illustrations or a documented development smoke example, each labelled. None is a final-test record and none is evaluation evidence; aggregate evidence is on the Results page.",
  whatLabel: "What happens",
  whyLabel: "Why",
  disclosure: "Example and detail",
  conceptual: "Conceptual drawing",
  illustrative: "Illustrative example — not model output",
  development: "Development smoke example — not part of the final-test measurement",
  consistentEvidence: (incorrect: number, determinate: number) =>
    `Aggregate final-test result: ${incorrect.toLocaleString("en")} of ${determinate.toLocaleString("en")} determinate Consistent answers were labelled incorrect.`,
  highRiskEvidence: (correct: number, determinate: number) =>
    `Aggregate final-test result: ${correct.toLocaleString("en")} of ${determinate.toLocaleString("en")} determinate High risk answers were labelled correct.`,
  cases: [
    {
      id: "consistent-wrong",
      title: "Same answer. Still wrong.",
      what: "All five samples can repeat one wrong answer with confident tokens, so it can look low-risk.",
      why: "Agreement measures how stable the answer is, not whether it is right.",
      visual: "agree-wrong",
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
      what: "A correct answer can still get a high risk when its pieces are rare or unusual.",
      why: "The risk reflects how the model generated the answer, not whether it is right.",
      visual: "rare-tokens",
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
      what: "One visible word or number can be split into several model tokens.",
      why: "Each piece has its own uncertainty, and answer length in tokens is one of the risk model's inputs.",
      visual: "split-word",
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
      what: "A question such as “Who is the best?” has no single objectively correct label, so the calibrated risk should not be read as a meaningful verdict.",
      why: "SecondLook was evaluated on concise factual questions with reference answers, not opinions or recommendations.",
      visual: "no-reference",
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
        text: "The language-inference model can separate answers that mean the same thing, or join answers that differ; its grouping rule has not been validated.",
        example: {
          kind: "illustrative",
          text: "A full name and its initials may land in different groups, making agreement look lower than it is; two different years may be joined, making it look higher.",
        },
      },
      {
        id: "domain-shift",
        title: "Domain shift",
        text: "The risk was calibrated on TriviaQA trivia questions; on medical, legal, niche, recent, multi-step or non-English questions it can degrade, and no out-of-distribution evaluation exists yet.",
      },
      {
        id: "hidden-detail",
        title: "One wrong detail",
        text: "The signals describe the whole answer, so one wrong detail inside an otherwise stable answer, such as the right person with the wrong year, can go unnoticed.",
        example: {
          kind: "illustrative",
          text: "Five samples all name the same person and the same wrong year. They agree in meaning, so the year's mistake does not show up as disagreement.",
        },
      },
    ] satisfies LabMore[],
  },
} as const;
