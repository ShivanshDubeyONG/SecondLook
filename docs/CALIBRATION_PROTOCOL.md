# Calibration Protocol `triviaqa_calibration_v1`

Status: **frozen before any calibration-partition inference** (`DECISIONS.md` D40). The protocol was implemented and tested on synthetic data only before it was run. It has since been run once, unchanged, on the calibration partition: results and artifact hashes are in D41 and `CALIBRATION_RESULTS.md`. This document, the protocol definition and its ID did not change.

- Protocol ID: `88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9`: the SHA-256 of canonical JSON of `secondlook.calibration.protocol_definition()`. The code refuses to run if the definition differs from this ID.
- State policy: `triviaqa_state_policy_v1`, rule `fixed_sequence_clopper_pearson_v1` (`secondlook.state_policy`), part of the protocol definition.
- Code: `secondlook.calibration`, `secondlook.state_policy`, `experiments/run_triviaqa_calibration.py` (inference), `experiments/calibrate_triviaqa_combiners.py` (fitting and thresholds).
- Package versions: scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6, joblib 1.6.0, threadpoolctl 3.8.0. Any other version is refused.

SecondLook's risk is an uncertainty signal, not a truth detector. Calibration changes how a score is read as a probability. It does not make an answer correct, and agreement between samples is not correctness.

## 1. Input

- **Partition:** the 4,000-record `triviaqa_partitions_v1` calibration partition (D36): ordered-ID digest `6c54095b…732a`, membership digest `8f28ce5f…7abe`, JSONL SHA-256 `692f95e8…1b84`. Calibration has no pilot prefix.
- **Inference:** the frozen `secondlook_experiment_v1` pipeline, run once by `run_triviaqa_calibration.py`, the only caller the partition loader accepts for calibration. Labels follow `exact_with_forward_containment_ambiguity_v1` (D35).
- **Run:** the single completed run without a record limit whose partition identity matches the one above. Smoke runs with `--limit` get a different run ID and cannot be used for fitting.
- **Combiners:** the four D39 artifacts under `data/combiners/triviaqa_combiner_selection_v1/`. Each must validate and match its recorded content hash and file SHA-256, or the run stops. They are not refitted.

## 2. Population

- **Fitting, thresholds and binary metrics** use only complete analyses labelled `correct` (0) or `incorrect` (1). Incorrect is the positive class.
- **Ambiguous** records never enter fitting, thresholds or metrics. They can still receive a display state.
- **Can't-tell** records (the analysis did not complete) never enter fitting, thresholds or metrics. They are counted by stage and reason.
- **Truncated primary answers** are scored normally. The truncation flag is kept and reported.

## 3. Platt scaling

- **Input:** the combiner's raw logit `z = intercept + Σ coef_i · (x_i − mean_i) / scale_i`, in float64. This is the decision function of the frozen combiner (`secondlook.combiner.artifact_logit`), with no re-standardization.
- **Model:** `P(incorrect) = sigmoid(slope · z + intercept)`.
- **Fit:**
  - unpenalized maximum likelihood (scikit-learn `LogisticRegression`, `C = inf`, `newton-cholesky`, tol 1e-10, max_iter 100);
  - no label smoothing;
  - one BLAS thread;
  - any warning is an error.
- **One calibrator per method:** S1, semantic-only, token-only and combined. The minimum selected-token probability diagnostic is not calibrated.
- **Fail-closed checks.** The fit is refused if any of these hold:
  - fewer than 50 records of either class;
  - non-finite input or output;
  - the two classes are separated by z (the largest z of one class is no larger than the smallest z of the other), where the MLE does not exist;
  - non-convergence;
  - slope below 0.0001.
- **Ranking unchanged:** because the slope is positive, the calibrated probability is a strictly increasing function of z. Calibration changes how a score is read as a probability. It does not change AUROC, AUPRC or any ordering.
- **Final calibrator:** fitted on all determinate calibration records. Its in-sample fit is never reported as evidence.

## 4. Cross-fitting (diagnostics only)

- **Folds:** deterministic, label-stratified, 5 folds (`sha256_label_stratified_folds_v1`, seed `secondlook-calibration-crossfit-v1`, keyed by the calibration run ID and question ID).
- **Same folds for every method:** each fold's probabilities come from a calibrator fitted on the other four folds.
- **Use:** every reported calibration-partition metric uses these cross-fitted probabilities.
- **Failures:** if any fold's fit fails closed (§3), the whole run stops with that method, fold and reason, and no result is produced. A held-out record can never be used for its own fold's fit, and a record never gets an in-sample probability.
- **Pipeline failures:** these are a separate count. Can't-tell records are reported by stage and reason (§2).

## 5. Metrics

All metrics use the cross-fitted probabilities of determinate records.

- **AUROC**.
- **AUPRC:** average precision, always reported with the incorrect prevalence.
- **Brier score**.
- **Log loss**, with probabilities clipped at float64 epsilon.
- **ECE with 10 bins.** ECE is Σ (n_b / n) · |mean p_b − error rate_b|, and empty bins add 0.
  - *Primary, equal-mass:* records are ranked by (probability, ordinal), and rank i goes to bin ⌊10 i / n⌋.
  - *Secondary, equal-width:* bin ⌊10 p⌋, with p = 1 in the last bin.
- **Reliability tables:** same bins and counts as the ECE, with a Wilson 95% interval per bin.
- **Selective accuracy and risk:** coverage runs from 5% to 100% in 5% steps. Records are kept in ascending order of probability (ties by ordinal); the kept count is ⌈c · n⌉.
- **Bootstrap:**
  - 2,000 paired question-level resamples;
  - PCG64 seeded from `secondlook-calibration-bootstrap-v1`;
  - 95% percentile intervals;
  - probabilities held fixed (no refit).
- **Paired comparisons:** all six pairs, each as the more complex method minus the simpler one. They are descriptive only.
- **Diagnostic:** the minimum selected-token probability gets AUROC and AUPRC of 1 − value only.

## 6. Methods

- **Deployment method:** token-only, fixed by D39. Calibration results cannot replace it.
- **Thresholds:** selected only for token-only.
- **Other methods:** S1, semantic-only and combined are calibrated and compared descriptively.

## 7. State policy `fixed_sequence_clopper_pearson_v1`

- **Scores and population:**
  - thresholds are chosen on the token-only raw logit z, not on the calibrated probability;
  - n is the number of determinate complete records.
- **Claims:** two one-sided claims, each at α = 0.025, for 95% joint confidence by Bonferroni.
- **Why the test is valid:** z does not depend on calibration labels, so testing candidates in a fixed order and stopping at the first failure controls each family's error.
- **Clopper–Pearson bounds** for e errors among m records (SciPy `beta.ppf`):
  - the upper bound is `beta.ppf(0.975, e + 1, m − e)`, or 1 when e = m;
  - the lower bound is `beta.ppf(0.025, e, m − e + 1)`, or 0 when e = 0.

**Consistent (lower risk)**

- **Group:** `z ≤ t_low` and `dominant_cluster_share == 1.0`, meaning all five samples are in one meaning cluster.
- **Grid:** requested coverage c from 2.5% to 50.0% in 0.5-point steps. The required size is ⌈c · n⌉, computed with exact integer arithmetic.
- **Candidate:** the smallest unique z among guarded records whose guarded group z ≤ t has at least the required size. Ties are included, and the coverage is that of the guarded group.
- **Pass:** the one-sided upper bound on the error rate is ≤ 0.25.

**High risk (verify)**

- **Group:** `z ≥ t_high`.
- **Grid:** requested coverage from 5% to 90% in 1-point steps.
- **Candidate:** the largest unique z whose group z ≥ t has at least the required size. Ties are included.
- **Pass:** the one-sided lower bound on the error rate is ≥ 0.90.
- **No overlap:** t_high must be greater than t_low. The sequence ends at the first candidate that would violate this.

**Sequence rules (both families)**

- Candidates are tested in fixed grid order, from smaller to larger requested coverage.
- A group that repeats the previous candidate's group is tested only once. Requested and achieved coverage are both recorded.
- The sequence stops at the first failure, and no later candidate is examined. The last passing candidate sets the threshold.
- The state is **empty** (no threshold) when:
  - the first candidate fails; or
  - no group reaches its required size; for the consistent family, that includes having fewer than ⌈0.025 n⌉ guarded records.
- A high-risk group needs at least 36 records, all incorrect, before its lower bound can reach 0.90. This matters only for small n.
- Targets are never relaxed after results. A change needs a new protocol version.

**Assignment.** Checked in order of precedence:

| State | UI label | Rule |
|---|---|---|
| `not_assessed` | Can't tell | the analysis did not complete |
| `consistent` | Consistent — lower risk | complete, z ≤ t_low and all five samples in one cluster |
| `high_risk` | High risk — verify | complete and z ≥ t_high |
| `uncertain` | Uncertain | any other complete analysis |

- Every complete analysis gets exactly one of the last three states. `not_assessed` applies exactly when the analysis did not complete.
- An empty state is never assigned.
- The calibrator only supplies the displayed probability. The state comes from z and the frozen thresholds.

**What the states promise.**

- **Consistent** and **High risk** carry group-level bounds on the error rate. The bounds hold under the assumption that future questions are sampled like the calibration partition and are exchangeable with it.
- **Neither state is a statement about an individual answer.** A lower-risk answer is not thereby correct, and a high-risk answer is not thereby wrong.
- **No guarantee about future questions,** especially questions unlike TriviaQA.
- **Uncertain** carries no error promise.

## 8. Artifacts

| Artifact | Location | Tracked |
|---|---|---|
| Calibrators (4) | `data/calibrators/triviaqa_calibration_v1/<method>.json` | yes |
| State policy | `data/state_policies/triviaqa_state_policy_v1.json` | yes |
| Summary, per-record cross-fitted scores | `artifacts/calibration/` | no (ignored) |
| Aggregate results | `docs/CALIBRATION_RESULTS.md` (written only after the real run) | yes |

- **Format:** every tracked artifact is canonical JSON (sorted keys, compact) plus a final LF, with a self-hash `artifact_sha256`. Loaders accept only these exact bytes, so a CRLF checkout or a hand edit is refused. `.gitattributes` forces LF for these JSON paths, the combiners and the manifests.
- **Contents:** tracked artifacts hold no question ID, question, alias, answer, local path or timestamp.
- **Hash links:**
  - each calibrator names its combiner's content hash, file SHA-256, protocol ID and training run ID;
  - the state policy names the token-only combiner and the token-only calibrator by content hash and file SHA-256;
  - the final-test runner must check the calibration protocol ID, the four calibrators, the state policy and the plan ID (`FINAL_TEST_PLAN.md`).
- **No overwrites:** existing different outputs are never replaced.

## 9. Access discipline

- **Final-test file:** before final-test inference is authorized, the final-test file is checked only by size and `mtime_ns` against the tracked manifest. Its bytes are never read. NTFS access times are not used.
- **Calibration runner:**
  - opens only the tracked manifest and the calibration JSONL;
  - logs every file it opens in the ignored `artifacts/evaluation/triviaqa_calibration_v1_access_log.jsonl`;
  - `verify` fails if any other file was opened.
- **Fitting script:** reads only the completed calibration ledger, the tracked manifest's calibration entry and the four combiner files. It opens no partition JSONL file.
- **Partition loader rules:**
  - training keeps its pilot prefix and its exact D37 run identity;
  - calibration is accepted only from `run_triviaqa_calibration`;
  - final test, reserve and source test are refused;
  - callers cannot widen this list.
- **Recorded departure:** the 5A-2 partition-verification snapshot read the calibration and final-test JSONL bytes to compute their SHA-256. This was hashing only: no record was parsed, displayed or analyzed, and nothing was fitted or selected. It is recorded as a process departure from the access discipline above, not as leakage.

## 10. After this protocol

- **Phase 5B-3,** separately approved: calibration inference, then fitting and thresholds under this protocol, then a decision entry recording the artifact hashes and thresholds.
- **Final test:** evaluation only, under `FINAL_TEST_PLAN.md`.
