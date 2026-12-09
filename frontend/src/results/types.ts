// The shape of results.gen.ts. Every value is the tracked report's own text (for example "0.8596"),
// so the page shows exactly what the reports say; counts are integers.

/** A point estimate with its recorded 95% interval, when the report gives one. */
export interface Estimate {
  value: string;
  low: string | null;
  high: string | null;
}

export interface MethodResult {
  id: string;
  deployed: boolean;
  calibrated: boolean;
  auroc: Estimate | null;
  auprc: Estimate | null;
  prevalence: Estimate | null;
  brier: Estimate | null;
  logLoss: Estimate | null;
  eceEqualMass: Estimate | null;
  eceEqualWidth: Estimate | null;
}

export interface StatePromise {
  side: string;
  alpha: string;
  comparison: string;
  target: string;
  bound: string;
  met: boolean;
}

export interface StateResult {
  id: string;
  label: string;
  records: number;
  shareOfDeterminate: string;
  correct: number;
  incorrect: number;
  ambiguous: number;
  cantTell: number;
  truncated: number;
  observedError: Estimate | null;
  bound: { side: string; value: string } | null;
  promise: StatePromise | null;
}

export interface CalibrationTarget {
  bound: string;
  side: string;
  comparison: string;
  target: string;
  met: boolean;
}

export interface Results {
  sources: {
    finalTest: { path: string; sha256: string };
    combinerSelection: { path: string; sha256: string };
    calibration: { path: string; sha256: string };
    figures: { id: string; source: string; sha256: string; width: number; height: number }[];
  };
  finalTest: {
    population: {
      records: number;
      complete: number;
      correct: number;
      ambiguous: number;
      incorrect: number;
      cantTell: number;
      determinate: number;
      incorrectPrevalence: Estimate | null;
    };
    bootstrap: { resamples: number; seedName: string };
    methods: MethodResult[];
    combinedMinusTokenOnlyAuroc: Estimate | null;
    states: StateResult[];
  };
  selection: {
    selected: string;
    rule: string;
    minDeltaAuroc: string;
    trainingAuroc: { id: string; auroc: string }[];
    combinedMinusTokenOnly: {
      deltaAuroc: string;
      low: string;
      high: string;
      deltaLogLoss: string;
      meetsMinDelta: boolean;
      intervalAboveZero: boolean;
      logLossNotWorse: boolean;
      useful: boolean;
    };
  };
  calibrationTargets: Record<string, CalibrationTarget>;
}
