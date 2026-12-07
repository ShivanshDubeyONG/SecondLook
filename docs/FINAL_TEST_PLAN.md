# Final-Test Analysis Plan `triviaqa_final_test_plan_v1`

Status: **frozen before any calibration-partition inference** (`DECISIONS.md` D40). The final-test partition has received no inference. Final-test inference needs its own approval, after the calibrators and the state policy are frozen and recorded. They were recorded in D41; the plan and its ID did not change. The executor that implements this plan, `triviaqa_final_test_execution_v1`, was frozen and tested on synthetic data only in D42 (`FINAL_TEST_EXECUTION.md`): the partition loader opens the final test only through it, the final test is still unopened and unrun, and no final-test result exists.

- Plan ID: `fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c`: the SHA-256 of canonical JSON of `secondlook.final_test_plan.plan_definition()`. `check_plan()` refuses any other definition.
- Calibration protocol: `triviaqa_calibration_v1`, ID `88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9` (`CALIBRATION_PROTOCOL.md`).
- Combiner protocol: `triviaqa_combiner_selection_v1`, ID `b478f7a0…6231c4` (D38). Combiners: the four D39 artifacts.

## 1. Rules

- **Evaluation only.** The final test fits nothing, selects no threshold and changes no vocabulary, metric or report layout.
- **Post-test analysis.** Any analysis added after final-test results have been seen is reported explicitly as post-test analysis and is never part of the primary result.
- **Single run.** The frozen `secondlook_experiment_v1` pipeline runs once, with no pilot prefix. Any rerun is reported as a rerun.
- **OOD is out of scope.** TruthfulQA and a science QA set are evaluated in a later, separate phase.

## 2. Input

- **Partition:** the 11,313-record `triviaqa_partitions_v1` final test (source validation): ordered-ID digest `9eab554f…cd866`, membership digest `4805ff72…69985`, JSONL SHA-256 `9f132e15…bec98`. Labels follow `exact_with_forward_containment_ambiguity_v1`.
- **Frozen inputs check.** Before any final-test file is opened, `check_final_test_inputs` requires:
  - the plan ID and the calibration protocol ID above;
  - the four D39 combiners, by content hash and file SHA-256;
  - the four calibrators recorded in D41, by content and file hash, each linked to its combiner and all from one calibration run;
  - the state policy recorded in D41, linked to the token-only calibrator and combiner.
- **No refits.** z comes from the D39 combiners, and probabilities come from the frozen calibrators.

## 3. Population

- **Binary metrics:** complete analyses labelled correct or incorrect. Incorrect is the positive class.
- **Excluded from binary metrics:** ambiguous and can't-tell records. Both are counted.
- **States:** every record receives one. `not_assessed` applies exactly when the analysis did not complete.

## 4. Primary endpoint

The primary endpoint is **token-only, calibrated**: AUROC, ECE (equal-mass, 10 bins), Brier score and log loss. Each is reported with a 95% bootstrap interval.

## 5. Metrics and intervals

- **Metric definitions:** identical to `CALIBRATION_PROTOCOL.md` §5:
  - AUROC;
  - AUPRC with incorrect prevalence;
  - Brier score;
  - log loss;
  - ECE, equal-mass primary and equal-width secondary, 10 bins each;
  - reliability tables with Wilson 95% intervals;
  - selective accuracy and risk from 5% to 100% coverage in 5% steps.
- **Methods:** all four calibrated methods. The minimum selected-token probability diagnostic gets uncalibrated AUROC and AUPRC only.
- **Bootstrap:**
  - 2,000 paired question-level resamples;
  - PCG64 seeded from `secondlook-final-test-bootstrap-v1`;
  - 95% percentile intervals, linear quantiles.
- **Paired comparisons:** all six method pairs, each as the more complex method minus the simpler one. They are descriptive only; the deployment method stays token-only (D39).

## 6. Answer states (token-only)

- **Per state:**
  - count and share of determinate records;
  - counts by label, including ambiguous, can't tell and truncated primary;
  - observed error rate with its two-sided Clopper–Pearson 95% interval.
- **Promise checks:**
  - consistent passes when its one-sided upper bound (α 0.025) is ≤ 0.25;
  - high risk passes when its one-sided lower bound (α 0.025) is ≥ 0.90;
  - each check is reported as met, not met, or state empty. An empty state is never reported as met.

The bounds describe groups of answers under sampling and exchangeability assumptions. They say nothing certain about any individual answer, and nothing about questions unlike TriviaQA.

## 7. Report layout (frozen)

The tracked final-test report has exactly these sections, in this order. `secondlook.final_test_plan.REPORT_LAYOUT` holds the complete column lists.

1. **Identity:** plan, protocol and combiner-protocol IDs; the run ID and partition digests; artifact content and file hashes; package versions.
2. **Population:** records, complete, correct, ambiguous, incorrect, can't tell, determinate and incorrect prevalence; can't tell by stage and by reason; truncated primary by label.
3. **Primary endpoint (token-only, calibrated):** AUROC, ECE equal-mass, Brier and log loss, each with its interval.
4. **All methods:** AUROC, AUPRC, prevalence, Brier, log loss, ECE equal-mass and ECE equal-width, each with its interval. The diagnostic gets AUROC and AUPRC only.
5. **Paired comparisons:** six pairs × six metric differences, each with a paired interval (descriptive).
6. **Reliability:** per method and per binning scheme, a table of bin, n, min p, max p, mean p, observed error and Wilson 95%, plus a diagram with bin counts.
7. **Selective accuracy and risk:** per method, a table of coverage, kept, accuracy, risk and risk interval, plus a figure.
8. **Answer states (token-only):** per state, the UI label, counts and shares, label breakdown, observed error, Clopper–Pearson 95% interval and the one-sided bound, with the promise checks.
9. **Answer type (descriptive):** labels and states by answer type.
10. **Limitations:**
    - this is an uncertainty signal, not a truth detector, and consistent answers can be wrong;
    - labels are automatic, and ambiguous answers are excluded from binary metrics;
    - the bounds are group-level only;
    - results cover one model, prompt, sampling seed and dataset, and OOD was not evaluated;
    - pretraining overlap cannot be ruled out.
