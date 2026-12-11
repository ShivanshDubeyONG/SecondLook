// The reviewed frontend copy: every user-visible string the backend does not serve.
// Served wording (GET /v1/about → honesty, states, evaluation_context; result → state.ui_label,
// assessment.message; errors → error.message) is always rendered verbatim instead.
// Rules (CLAUDE.md, docs/UI_BEHAVIOUR.md): an uncertainty signal, never a truth claim.

export const COPY = {
  product: "SecondLook",
  /** Used only until GET /v1/about has answered; the served `honesty.tagline` replaces it. */
  fallbackTagline: "Local uncertainty signal, not a truth detector.",
  skipLink: "Skip to the main content",

  /** The brand link starts over (D56): it clears the current question and result, never History or the theme. */
  brand: {
    startOver: "SecondLook — start over",
    announce: "Started over.",
  },

  /** The one disclosure language (D56): an action word before each section's own label. */
  disclosure: { view: "View", hide: "Hide" },

  /** The current-analysis ribbon on How it works and the Failure lab (D56). Real result values only. */
  ribbon: {
    label: "Current analysis",
    returnAction: "Return to this analysis",
    labNote: "Your current analysis cannot rule out these known failure modes.",
    applied: "Applied to this answer",
    tokens: "Answer tokens",
    surprising: "Most surprising token",
    groups: "Meaning groups",
    agreement: "Largest meaning group",
    of: (size: number, total: number) => `${String(size)} of ${String(total)}`,
    risk: "Estimated risk",
    state: "State",
  },

  /** The question-specific analysis workspace (D56): every value is read from the current result. */
  workspace: {
    question: "For the question",
    tokenHint: "Hover or focus a bar for its exact values; use the arrow keys to move between tokens.",
    tokenSummary: (count: number) => (count === 1 ? "1 token in generation order." : `${String(count)} tokens in generation order.`),
    tokenName: (t: { index: number; count: number; text: string; surprisal: string; probability: string; entropy: string }) =>
      `Token ${String(t.index)} of ${String(t.count)}, “${t.text}”: surprisal ${t.surprisal}, probability ${t.probability}, entropy ${t.entropy}`,
    noAlternatives: "No alternatives were recorded for this step.",
    constellationName: (groups: number, total: number) =>
      groups === 1
        ? `${String(total)} sampled answers, all in one meaning group`
        : `${String(total)} sampled answers in ${String(groups)} meaning groups`,
    origin: "Q",
    riskScaleName: (z: string, state: string) => `Raw score z ${z} on the frozen thresholds; state ${state}`,
    pathsNote: "Paths show meaning-group agreement, not correctness.",
    groupLevel: "Group level · untouched final test",
    observedError: "observed error",
    scoreSource: "The score is calculated from the four tracked token features; no per-feature contribution is reported.",
    toTechnical: "Go to technical details",
  },

  /** Spoken only, through the readiness status region; nothing persistent is shown (D58). */
  readiness: {
    checking: "Checking the local models…",
    ready: "Local models ready.",
    loading: "Loading local models…",
    busy: "Another analysis is running.",
    /** Shown under a model-load failure: what the person can do about it. */
    unavailableHint: "Analysis stays off until this is fixed. Check the local server log, then restart SecondLook with scripts\\start_secondlook.ps1.",
  },

  theme: { legend: "Theme", system: "System", light: "Light", dark: "Dark" },

  history: {
    button: "History",
    count: (n: number) => (n === 1 ? "1 saved result" : `${String(n)} saved results`),
    heading: "Local history",
    close: "Close history",
    intro: "Results you chose to save, newest first. Opening one replays it exactly as saved; no model is run.",
    retention: (limit: number) =>
      `Only the newest ${String(limit)} saved results are kept; older ones are removed when a new one is saved.`,
    loading: "Loading saved results…",
    empty: "No saved results yet.",
    emptyHint: "Tick “Save to local history” before analyzing to keep a result here.",
    unavailable: "Local history is unavailable. You can still analyze without saving.",
    open: "Open",
    openLabel: (question: string) => `Open saved result: ${question}`,
    opened: "Showing",
    delete: "Delete",
    deleteLabel: (question: string) => `Delete saved result: ${question}`,
    deleteConfirm: "Delete this saved result?",
    deleteYes: "Delete",
    cancel: "Cancel",
    deleteAll: "Delete all",
    deleteAllYes: "Delete all saved results",
    deleted: "Saved result deleted.",
    deletedAll: (n: number) => (n === 1 ? "1 saved result deleted." : `${String(n)} saved results deleted.`),
    noAnswer: "No answer was generated.",
    savedAt: "Saved",
    risk: "Estimated risk",
  },

  replay: {
    label: "Saved result — no model was run.",
    savedAt: (when: string) => `Saved ${when}`,
    back: "Back to current result",
    backToQuestion: "Back to the question",
    askAgain: "Ask again",
    askAgainNote: "Ask again runs the models on this question now.",
    announce: "Showing a saved result. No model was run.",
  },

  ask: {
    heading: "Ask",
    headline: "Ask the model.",
    headlineAccent: "See where it hesitates.",
    support: "A local model answers once. SecondLook measures token uncertainty and compares five fresh answers for agreement.",
    label: "Question",
    /** A precise question with one stable, checkable answer: no opinion, no current events. */
    placeholder: "e.g. In which year did the Berlin Wall fall?",
    analyze: "Analyze",
    analyzing: "Analyzing…",
    save: "Save to local history",
    saveNotice: "Stored on this computer as plain text; may include sensitive information.",
    /** The measured scope (D51, D52); privacy sits in the footer on every page. */
    scope:
      "Ask one precise factual question with a verifiable answer. Opinions, recommendations, and ‘best’ questions are outside SecondLook’s measured scope.",
    pasteNote: "Line breaks and tabs in the pasted text were replaced with spaces.",
    invalidCharacters: "The question contains control characters. Remove them to analyze.",
    tooLong: (length: number, max: number) =>
      `The question is ${String(length)} characters long; the limit is ${String(max)}.`,
    counter: (length: number, max: number) => `${String(length)} / ${String(max)}`,
    counterSpoken: (length: number, max: number) =>
      `${String(length)} of ${String(max)} characters used`,
  },

  how: {
    toggle: "How SecondLook works",
    intro: "You ask; the local model writes the answer. SecondLook then measures how uncertain the model was about it.",
    steps: [
      {
        name: "Answer",
        text: "The local model answers once, taking its most likely token at each step, and records how spread out its next-token choices were.",
      },
      {
        name: "Five samples",
        text: "It answers five more times with sampling, to see how much the answer varies.",
      },
      {
        name: "Compare and group",
        text: "A language-inference model checks which answers mean the same thing. Answers that agree in meaning form a group.",
      },
      {
        name: "Score",
        text: "A frozen risk model, calibrated on held-out questions, estimates the risk of an incorrect answer and assigns one of four states.",
      },
    ],
  },

  stateKey: {
    heading: "The four states",
  },

  lens: {
    // One caption block (D62): what the drawing is, the one reading rule it needs, and its limit.
    caption: "Illustration only. Token signals drive the risk score; sample agreement only gates Consistent. Neither checks truth.",
  },

  analyzing: {
    heading: "Analyzing locally…",
    stagesLabel: "What runs, in order",
    stages: ["Answer", "Token measurements", "Five samples", "Meaning groups", "Risk model", "State"],
    stagesNote: "Progress is not reported, so no step is marked as current.",
    line: "Generating an answer and checking its uncertainty.",
    elapsedLabel: "Elapsed time",
    longWait:
      "This is taking longer than usual. An analysis cannot be cancelled; it will finish or report an error.",
    longWaitAfterSeconds: 20,
  },

  errors: {
    loadingModels: "Models are loading. This can take a minute.",
    busy: "Another analysis is running. Try again when it finishes.",
    unreachable: "The local SecondLook server could not be reached.",
    unreachableHint: "Start it with scripts\\start_secondlook.ps1, then reload this page.",
    schema: (detail: string) =>
      `This page does not understand the server's response (${detail}). The page and the server may be different versions.`,
  },

  result: {
    /** The generated text is labelled as the model's, never as a plain "Answer". */
    answerHeading: "Model answer",
    /** High risk names the answer as unverified in words, so the distinction never rests on colour. */
    answerHeadingHighRisk: "Unverified model answer",
    highRiskInstruction: "Do not rely on this answer without checking another source.",
    questionLabel: "Question",
    truncated: (limit: number) =>
      `The answer was cut off at the ${String(limit)}-token limit, so it may be incomplete.`,
    cutMark: "cut off",
    stateHeading: "State",
    evaluationLabel: "Untouched final test",
    fieldNote: "One mark per token of the answer, in order; a taller mark means the chosen token was more surprising to the model.",
    riskHelpToggle: "About this estimate",
    announceDone: (label: string) => `Analysis finished. State: ${label}.`,
    savedNote: "Saved to local history.",
    askAnother: "Ask another question",
    details: {
      tokens: "Token uncertainty",
      tokensSummary: "How sure the model was at each token of the answer, with next-token alternatives.",
      samples: "Five sampled answers",
      samplesSummary: "The model answered five more times; a language-inference model grouped the answers by meaning.",
      samplesDisclaimer: "These are raw model generations, not suggested answers. They may be false or nonsensical.",
      show: "Show",
      hide: "Hide",
    },
    meta: {
      tokens: (n: number) => (n === 1 ? "1 token" : `${String(n)} tokens`),
      eos: "ended with the end-of-answer token",
      cut: "cut off at the token limit",
      greedy: "greedy",
    },
  },

  evidence: {
    heading: "Three readings of this answer",
    tokens: "Token signal",
    samples: "Sample agreement",
    risk: "Risk model",
    tokenReading: (token: string, nats: string) => `Most surprising token “${token}”, ${nats}`,
    tokenNone: "No ordinary tokens to measure.",
    samplesReading: (groups: number, total: number) =>
      groups === 1
        ? `All ${String(total)} samples fall in one meaning group`
        : `${String(total)} samples fall in ${String(groups)} meaning groups`,
    samplesUngrouped: (total: number) => `${String(total)} samples, not grouped by meaning`,
    samplesNone: "No samples were generated.",
    riskReading: (risk: string) => `${risk} estimated risk of an incorrect answer`,
    riskNone: "No risk was computed for this result.",
    note: "Filled dots are samples in a group whose meaning matches the main answer. Select a reading to open its detail.",
  },

  marks: {
    legend: "Token marks",
    modes: { surprisal: "Surprisal", entropy: "Entropy", off: "Off" },
    modeHelp: {
      surprisal: "How unexpected the chosen token was to the model: −ln p, in nats.",
      entropy: "How spread out the model's next-token choices were at that step, in nats.",
    },
    scale: "Display bins",
    scaleToggle: "Scale",
    scaleNote: "Fixed ranges for display only; not calibrated and not relative to this answer.",
    offNote: "Marks are off. Tokens can still be selected.",
    tokensLabel: "Answer tokens",
    stripLabel: "Tokens",
    offsetsUnavailable:
      "Character positions are unavailable for this answer; tokens are shown without exact highlighting.",
    endOfAnswer: "end of answer",
    profile: "Token profile",
    profileAxis: (mode: string) => `${mode}, nats`,
    selectHint: "Select a token to inspect it.",
    segmentName: (text: string, level: string | null, special: boolean) =>
      special
        ? `End of answer (special token ${text})`
        : level === null
          ? text
          : `${text}, ${level}`,
  },

  reader: {
    heading: "Token inspector",
    empty:
      "Select a token in the answer to read its details: click or tap it, or focus the answer and use the arrow keys.",
    jumpHeading: "Jump to",
    jumpSurprisal: "Largest surprisal",
    jumpEntropy: "Largest entropy",
    previous: "Previous token",
    next: "Next token",
    clear: "Clear",
    position: (index: number, count: number) => `Token ${String(index)} of ${String(count)}`,
    generationStep: (step: number) => `generation step ${String(step)}`,
    chosen: "Chosen token",
    probability: "Probability",
    surprisal: "Surprisal",
    entropy: "Entropy",
    scaleCaption: "Bars use the display bins, not a calibrated scale.",
    remaining: "All other tokens",
    remainingNote: "Derived: 1 − chosen − listed alternatives.",
    chosenRow: "chosen",
    whitespace: "Spaces are shown as ␣ in this inspector.",
    fragments: (count: number) =>
      `This character was produced by ${String(count)} byte-level tokens; each fragment is listed separately.`,
    fragment: (index: number) => `Fragment ${String(index)}`,
    special:
      "Special token: it marks the end of the answer and is not part of the answer text.",
    level: (word: string) => `(${word})`,
    tokenId: (id: number) => `token id ${String(id)}`,
  },

  cantTell: {
    riskFailure: "The answer was generated, but its risk could not be computed.",
    stagesHeading: "Analysis stages",
    stageStatus: { finished: "finished", failed: "failed", "not reached": "not reached" },
    partial: "Outputs that finished before the failure are shown below.",
    noAnswer: "No answer was generated.",
    failedStage: "Stopped at",
    reasonCode: "Reason code",
  },

  collation: {
    heading: "Meaning groups",
    agree: "Samples agree",
    differ: (groups: number) => `Samples differ · ${String(groups)} meaning groups`,
    mainLabel: "Main answer",
    baseNote: "The main answer is the base reading; each sample is compared with it.",
    groupLabel: (letter: string) => `Group ${letter}`,
    count: (size: number, total: number) => `${String(size)} of ${String(total)}`,
    positions: (numbers: number[]) =>
      numbers.length === 1 ? `Sample ${String(numbers[0])} in this group` : `Samples ${numbers.join(", ")} in this group`,
    samples: (numbers: number[]) =>
      numbers.length === 1 ? `Sample ${String(numbers[0])}` : `Samples ${numbers.join(", ")}`,
    sampleNumber: (n: number) => `Sample ${String(n)}`,
    agreesWithGroup: "The main answer agrees with this group.",
    mainMarker: "main",
    sameMeaning: "same meaning as the main answer",
    cutOff: "cut off",
    misgroup: "Meaning groups come from a language-inference model and can misgroup answers.",
    diffToggle: "Mark word differences",
    diffNote: "Words not in the main answer are underlined. This is a lexical comparison, not a judgement.",
    legendDiffers: "word not in the main answer",
    legendNumber: "contains a number",
    numberMark: "contains a number",
    notGrouped: "The meanings were not compared, so the samples are not grouped.",
    samplesHeading: "Samples",
    inspect: (n: number) => `Inspect sample ${String(n)}`,
    detailHeading: (n: number) => `Sample ${String(n)} compared with the main answer`,
    detailGroup: (letter: string) => `In group ${letter}`,
    detailEquivalent: "Same meaning under the equivalence rule.",
    detailNotEquivalent: "Not the same meaning under the equivalence rule.",
    detailNoEvidence: "No comparison with the main answer is available.",
    selectHint: "Select a sample to see how the language-inference model compared it with the main answer.",
    direction: (from: string, to: string) => `${from} → ${to}`,
    mainShort: "Main",
    sampleShort: (n: number) => `S${String(n)}`,
  },

  technical: {
    heading: "Technical details",
    unknown: "—",
    summary: "Risk calculation, token features, meaning comparisons, timings, versions and evaluation context.",
    show: "View technical details",
    hide: "Hide technical details",
    tabs: {
      risk: "Risk calculation",
      tokens: "Token features",
      meaning: "Meaning evidence",
      timings: "Timings",
      versions: "Versions",
      evaluation: "Evaluation context",
    },
    noRisk: "No risk was computed for this result, so there is no score to show.",
    risk: {
      features: "Frozen features",
      featureNames: {
        mean_nll: "Mean negative log-likelihood",
        negative_logprob_p10: "Negative 10th-percentile log probability",
        mean_token_entropy: "Mean token entropy",
        answer_token_count: "Answer token count",
      } as Record<string, string>,
      z: "Raw score z",
      calibrated: "Calibrated risk",
      method: "Method",
      axisCaption: (min: number, max: number) =>
        `Raw score z against the frozen thresholds. Axis from ${String(min)} to ${String(max)} is a display range.`,
      lowThreshold: "Consistent threshold",
      highThreshold: "High-risk threshold",
      current: "This answer",
      regions: { lower: "Lower-risk range", middle: "Neither", high: "High-risk range" },
      guard: "Agreement guard",
      guardMet: "met",
      guardNotMet: "not met",
      dominantShare: "Largest group share",
      guardRule: "Consistent also needs all five samples in one meaning group.",
      guardBlocked:
        "The score is in the lower-risk range, but the five samples did not all fall in one meaning group, so the state is not Consistent.",
      rule: "States use ≤ and ≥ at the thresholds. The risk is an estimate for this kind of answer, not a verdict on it.",
    },
    tokens: {
      features: "Basic token features",
      names: {
        mean_nll: "Mean negative log-likelihood",
        logprob_p10: "10th-percentile log probability",
        mean_token_entropy: "Mean token entropy",
        answer_token_count: "Answer token count",
        minimum_selected_probability_diagnostic: "Minimum selected probability",
        is_truncated: "Truncated",
      } as Record<string, string>,
      diagnostic: "Diagnostic only; not used in the risk.",
      yes: "yes",
      no: "no",
      table: "All tokens",
      columns: { index: "#", token: "Token", probability: "Probability", surprisal: "Surprisal", entropy: "Entropy" },
      special: "special",
      selectToken: (text: string) => `Inspect token ${text}`,
      specialHeading: "Special tokens",
      noSpecial: "No special token was generated (the answer was cut off).",
      noAnswer: "No answer tokens exist for this result.",
    },
    meaning: {
      matrix: "Pairwise comparisons",
      matrixNote:
        "Each cell compares two answers in both directions. ≡ marks answers treated as the same meaning; · marks answers that were not.",
      equivalent: "same meaning",
      notEquivalent: "not the same meaning",
      cellLabel: (a: string, b: string, equivalent: boolean) =>
        `${a} and ${b}: ${equivalent ? "same meaning" : "not the same meaning"}`,
      detail: "Selected comparison",
      detailHint: "Select a cell to read its directional evidence.",
      entailment: "entailment probability",
      label: "label",
      rule: "Rule",
      algorithm: "Grouping",
      features: "Semantic features",
      featureNames: {
        sample_semantic_entropy: "Sample semantic entropy",
        dominant_cluster_share: "Largest group share",
        cluster_count: "Meaning groups",
        sample_count: "Samples",
      } as Record<string, string>,
      caution: "Language-inference judgements compare meanings. They do not establish whether any answer is correct.",
      none: "The meanings were not compared for this result.",
    },
    timings: {
      stages: {
        primary_generation: "Answer generation",
        sampling: "Five samples",
        nli: "Meaning comparison",
        clustering: "Grouping",
        other: "Other work",
      } as Record<string, string>,
      total: "Total",
      notRun: "not run",
      strip: "Share of total time",
      seconds: (s: number) => (s < 0.01 ? `${(s * 1000).toFixed(1)} ms` : `${s.toFixed(2)} s`),
    },
    versions: {
      answerModel: "Answer model",
      revision: "Revision",
      dtype: "Data type",
      prompt: "Prompt version",
      generation: "Primary generation",
      maxTokens: "Maximum new tokens",
      alternatives: "Alternatives per step",
      sampling: "Sampling",
      samplingNames: {
        num_samples: "Samples",
        seed: "Seed",
        temperature: "Temperature",
        top_p: "Top-p",
        top_k: "Top-k",
        repetition_penalty: "Repetition penalty",
        max_new_tokens: "Maximum new tokens",
      } as Record<string, string>,
      nli: "Meaning model",
      pipeline: "Pipeline and schemas",
      app: "Application",
      analysisSchema: "Analysis schema",
      pipelineVersion: "Pipeline",
      liveRisk: "Live risk",
      analysisId: "Analysis id",
      artifacts: "Frozen risk artifacts",
      artifactNames: { combiner: "Combiner", calibrator: "Calibrator", state_policy: "State policy" } as Record<string, string>,
      artifactHash: "artifact",
      fileHash: "file",
      combinerProtocol: "Combiner protocol",
      calibrationProtocol: "Calibration protocol",
      calibrationRun: "Calibration run",
      runtime: "Runtime",
      runtimeNames: {
        python_version: "Python",
        torch_version: "PyTorch",
        transformers_version: "Transformers",
        tokenizers_version: "Tokenizers",
        cuda_runtime: "CUDA runtime",
      } as Record<string, string>,
      devices: "Devices",
      none: "none",
      copy: "Copy",
      copyLabel: (what: string) => `Copy full ${what}`,
      copied: "Copied",
      copyFailed: "Copy unavailable — select the text instead",
    },
    evaluation: {
      source: "Source",
      records: (records: number, determinate: number) =>
        `${records.toLocaleString("en")} records, ${determinate.toLocaleString("en")} with a determinate label`,
      columns: {
        state: "State",
        records: "Records",
        correct: "Labelled correct",
        incorrect: "Labelled incorrect",
        ambiguous: "Ambiguous",
        rate: "Observed error rate",
        interval: "95% interval",
        promise: "Group promise",
      },
      promiseMet: (bound: number) => `bound ${bound.toFixed(4)}, met`,
      promiseMissed: (bound: number) => `bound ${bound.toFixed(4)}, not met`,
      noPromise: "no promise",
      thisState: "this result's state",
      caveats: "Caveats",
      report: "Report SHA-256",
      run: "Final-test run",
      notAssessedNote: "No final-test record was Can't tell, so that state has no observation.",
    },
  },

  footer: {
    /** The footer's own short honesty line; the served tagline stays on Analyze and every result. */
    tagline: "SecondLook — uncertainty signal, not truth detector.",
    limitations: "Limitations",
    limitationsCount: (n: number) => `· ${String(n)}`,
    local: "Runs locally; questions never leave this computer.",
    version: (v: string) => `Version ${v}`,
    copyright: "© 2026 Shivansh Dubey",
  },

  /** The limitations sheet opened from the footer (D58); the sentences themselves are served. */
  limitationsDialog: {
    heading: "Limitations",
    close: "Close",
  },
} as const;

/** The label above the generated text for a result in this state. */
export function answerHeadingFor(riskState: string): string {
  return riskState === "high_risk" ? COPY.result.answerHeadingHighRisk : COPY.result.answerHeading;
}
