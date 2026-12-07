# Combiner selection protocol `triviaqa_combiner_selection_v1`

> **Executed 2026-12-07, unchanged:** see `DECISIONS.md` D39 and
> `COMBINER_SELECTION_RESULTS.md`. The status paragraph below is the text frozen with the
> protocol, before any fit, and is kept as written.

Status: **frozen before any fit** (`DECISIONS.md` D38). Protocol ID
`b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4` (SHA-256 of the canonical
JSON of `secondlook.combiner_selection.protocol_definition()`; the code refuses to run if it
differs). The protocol has been implemented and tested on synthetic data only. It has **not**
been run on the real training partition: no real folds, out-of-fold predictions, metrics or
fitted parameters exist, and no method has been selected.

SecondLook measures uncertainty, not truth. The combiner produces an answer-level risk
score. Its fitted probabilities are uncalibrated development values, not calibrated
correctness probabilities. Agreement between samples is not correctness.

## Partition roles

| Partition | Role in this protocol and later |
|---|---|
| training (8,000 records, D36/D37) | **This protocol only:** feature-set and hyperparameter selection, out-of-fold comparison, fitting of the four frozen models |
| calibration (4,000 records) | Later and separately: each frozen model's own Platt scaling and the state thresholds. Nothing in this protocol opens it |
| final test (11,313 records) | Later: evaluation only. No fitting, tuning, selection or threshold choice ever uses it |
| reserve, source test | Never used |

No calibration, final-test, reserve or source-test record is opened by this protocol. The
runner reads only the tracked partition manifest's `training` entry and the completed
training evaluation ledger; it opens no partition JSONL file.

## 1. Eligible population and integrity checks

The input is the completed D37 run `e0f05a53a636f0d4901189cbfa3aae746975b68d662e494768c459513e4be195`.
Before anything is fitted, all of these must hold, or the run stops:

- the ledger is opened read-only and holds that run, marked complete, with expected count
  8,000, no record limit, partition `training` and policy
  `exact_with_forward_containment_ambiguity_v1`;
- the run's partition identity and the tracked manifest's training entry both have count
  8,000, ordered-ID digest `8134914a…460d` and membership digest `63efd3e0…fdef`;
- exactly 8,000 records with ordinals 0–7,999 and unique question IDs whose ordered and
  sorted digests equal those values; every record is `training`, of this run and policy;
- label counts exactly 2,193 correct, 229 ambiguous, 5,578 incorrect and 0 can't tell;
  each binary target follows its label (correct 0, incorrect 1, ambiguous none);
- for every determinate record, all seven candidate inputs and the diagnostic are present,
  numeric (not boolean) and finite; `semantic_disagreement` equals exactly
  1 − `dominant_cluster_share`; `negative_logprob_p10` equals exactly −`logprob_p10`;
  `answer_token_count` is an integer of at least 1; `cluster_count` is an integer from 1 to
  5; `dominant_cluster_share` is in (0, 1].

**Eligible population:** complete records with binary target 0 or 1: 7,771 records
(2,193 correct, 5,578 incorrect). The 229 ambiguous records and any can't-tell record are
excluded from fold assignment, scaling, fitting and every binary metric. They are only
counted. Incorrect (1) is the positive class.

The **eligible-data digest** is the SHA-256 of the canonical JSON of the protocol version,
run ID, input names and every eligible record's (ordinal, question ID, target, eight input
values) in ordinal order. It is recorded in the summary and every frozen artifact.

## 2. Folds

Algorithm `sha256_label_stratified_folds_v1`, seed `secondlook-combiner-selection-v1`,
5 outer × 5 inner folds, no random-number generator:

- each record's key is the SHA-256 of canonical JSON of {algorithm version, seed, run ID,
  level (`outer` or `inner`), outer-fold index (`null` for outer), question ID};
- within each class separately, records are sorted by (key, question ID) and the fold is the
  rank modulo 5, so each fold's class counts differ by at most one;
- inner folds are assigned the same way to each outer-training set, with the outer-fold
  index in the key.

Folds depend only on question IDs, targets and the run ID, never on feature values. A class
with fewer than five records is an error.

## 3. Candidate methods

Complexity order, simplest first: **S1 < semantic-only < token-only < combined**.

| Method | Inputs, in this order |
|---|---|
| `single_feature` (S1) | one of the seven candidate inputs, chosen inside each training fold (§6) |
| `semantic_only` | `sample_semantic_entropy`, `semantic_disagreement`, `cluster_count` |
| `token_only` | `mean_nll`, `negative_logprob_p10`, `mean_token_entropy`, `answer_token_count` |
| `combined` | the seven candidate inputs: the token-only inputs, then the semantic-only inputs |

- The seven candidate inputs are fixed by D36. `semantic_disagreement` represents the affine
  pair; `dominant_cluster_share` (and `logprob_p10`) are never model inputs, so the two are
  never in one model.
- `answer_token_count` is in token-only.
- `minimum_selected_probability_diagnostic` is a separate **diagnostic baseline**
  (`minimum_probability_diagnostic`), evaluated with the same nested procedure and reported,
  but never eligible for S1, comparison, selection, freezing or deployment (D36).
- No other subset is considered and there is no stepwise search.

## 4. Model and scikit-learn configuration

Every fit is a `sklearn.preprocessing.StandardScaler` followed by
`sklearn.linear_model.LogisticRegression`, fitted together on exactly the same rows.

- `StandardScaler(copy=True, with_mean=True, with_std=True)`: mean and population standard
  deviation of the fitting rows. A zero-variance input in the fitting rows is an error.
- `LogisticRegression(C=<grid value>, l1_ratio=0.0, solver="newton-cholesky", tol=1e-8,
  max_iter=100, fit_intercept=True, intercept_scaling=1.0, class_weight=None, dual=False,
  random_state=0, warm_start=False, n_jobs=None, verbose=0)`. `penalty` is left at its
  scikit-learn 1.9 sentinel `"deprecated"`; `l1_ratio=0.0` is a pure L2 penalty. The full
  `get_params()` is checked before every fit. `random_state` has no effect for this solver.
- **Objective (scikit-learn's):** minimize the mean log loss over the n fitting rows plus
  ‖w‖² / (2·C·n), equivalently C·Σ log loss + ½‖w‖². The intercept is not penalized. Smaller
  C means stronger regularization.
- **C grid:** {0.001, 0.01, 0.1, 1, 10, 100}.
- Inputs are float64; targets are int64 0/1. Class order is `[0 = correct, 1 = incorrect]`
  and the risk is the probability of class 1.
- Fitting and prediction run with every warning promoted to an error (a
  `ConvergenceWarning` is a failure, never a silently accepted result), with BLAS/OpenMP
  pools limited to one thread through `threadpoolctl`, and with `n_iter_ < max_iter`
  required.

## 5. Preprocessing

No logarithm, clipping, winsorizing or other transform. The only preprocessing is the
z-standardization above, fitted inside every individual fit (inner fold, outer fold and
final model) on that fit's own rows. Missing or non-finite values abort the run before
fitting; nothing is imputed.

## 6. Inner selection and tie-breaking

Inside each outer-training set, every (candidate feature tuple, C) pair is fitted on four
inner folds and scored on the fifth; the criterion is the unweighted mean of the five
inner-fold log losses. Candidates within 1e-12 of the lowest mean log loss are tied; the
tie goes to the **smaller C**, then to the **earlier candidate input** in the canonical
order above. For S1 the search covers 7 inputs × 6 values of C; for the other methods,
6 values of C.

## 7. Out-of-fold predictions

For each outer fold, the inner selection uses only the other four folds; the scaler and
model are then fitted on those four folds with the chosen input(s) and C, and predict the
held-out fold. Every eligible record therefore receives exactly one out-of-fold risk per
method from a model whose scaling, C and (for S1) feature never saw it. The code checks that
no held-out ordinal is in its model's training ordinals and that every record is predicted
exactly once. Out-of-fold metrics estimate the *procedure*, not the final fitted model.

## 8. Metrics (on the 7,771 out-of-fold predictions)

- **Primary:** AUROC with incorrect as positive, ties counted as one half (average ranks).
- **Secondary:** AUPRC as scikit-learn's step-wise average precision, reported next to the
  incorrect prevalence; log loss (probabilities clipped to [ε, 1 − ε], ε = float64 machine
  epsilon); Brier score.
- **Descriptive only:** selective accuracy at coverages 0.2, 0.4, 0.6, 0.8 and 1.0, keeping
  the ⌈coverage·n⌉ lowest-risk records (ties by ordinal). No threshold is chosen.
- Also reported: per-outer-fold AUROC, chosen C and S1 input, inner log loss, standardized
  coefficients and solver iterations.
- Not reported here: ECE and reliability diagrams. They describe calibration, which belongs
  to the calibration partition and the final test.

## 9. Paired bootstrap

2,000 resamples of the eligible records with replacement, records in ordinal order.
Generator `numpy.random.PCG64` seeded with the integer value of the first 16 hexadecimal
digits of SHA-256(`secondlook-combiner-bootstrap-v1`) (8146148801177782764); each
replicate draws `integers(0, n, size=n)`, and all methods are evaluated on the same
replicate (paired). A replicate with only one class is an error. 95% intervals are
percentiles (2.5% and 97.5%, linear interpolation) of the replicate differences. Point
estimates come from the full out-of-fold set.

Compared pairs (more complex − simpler): combined − S1, combined − semantic-only,
combined − token-only, token-only − S1, token-only − semantic-only, semantic-only − S1.
The bootstrap does not include the variability of refitting the folds; the per-fold spread
is reported next to it.

## 10. Useful improvement and selection

**Useful improvement** of a more complex method X over a simpler method Y requires all of:

- ΔAUROC = AUROC(X) − AUROC(Y) ≥ 0.005;
- the lower bound of the paired 95% interval of ΔAUROC > 0;
- Δlog-loss = log loss(X) − log loss(Y) ≤ 0.

**Selection rule** `most_complex_method_improving_on_every_simpler_method_v1`:

1. S1 is justified by definition.
2. Semantic-only, token-only or combined is *justified* only if it has a useful improvement
   over **every** method simpler than itself.
3. The selected method is the most complex justified method.

Consequences: a more complex method never replaces a simpler method it has not usefully
improved on; combined is selected exactly when it usefully improves on S1, semantic-only and
token-only; and if, for example, token-only improves on S1 but not on semantic-only while
semantic-only does not improve on S1, S1 is selected. The decision depends only on the six
pass/fail results, not on their order or on any wording; all 64 combinations are tested.
"The combined model adds useful value" means exactly that combined is selected.

## 11. Final models and freezing

For each of the four methods, C (and S1's input) is chosen by the §6 procedure on all
7,771 eligible records using the five outer folds, and the scaler and model are then fitted
on all 7,771 records. All four are frozen so each can later receive its own Platt scaling
on the calibration partition and be compared on the final test. Only the selected method is
the deployment candidate.

The frozen artifacts are written once and never replaced; a different existing output stops
the run. Calibration code must later refuse to start unless each artifact validates and its
SHA-256 equals the value recorded in the decision entry that reports the selection. Any
change to this protocol after results are seen requires a new protocol version and is
reported as such.

## 12. Outputs

| Output | Location | Tracked |
|---|---|---|
| Per-record out-of-fold risks with question IDs, ordinals, targets and outer folds | `artifacts/combiner/triviaqa_combiner_selection_v1_oof.jsonl` | no (ignored) |
| Aggregate selection summary | `artifacts/combiner/triviaqa_combiner_selection_v1_summary.json` | no (ignored) |
| Frozen model per method (`single_feature`, `semantic_only`, `token_only`, `combined`) | `data/combiners/triviaqa_combiner_selection_v1/<method>.json` | **yes** |

A frozen artifact (`secondlook.combiner_artifact.v1`) holds only: schema version, protocol
version and ID, method, training run ID, eligible-data digest, feature order, scaler means
and scales, coefficients and intercept, selected C, class order and positive class, solver
configuration, package versions, and the SHA-256 of all the other fields. It is canonical
JSON (sorted keys, exact float representation). Validation refuses any other key, a
question ID, question, alias, answer, path or timestamp, a feature order the method does not
allow, the diagnostic method, a C outside the grid, a different class order, solver
configuration or package version, and a wrong hash; stored parameters reproduce
scikit-learn's probabilities.

## 13. Dependencies

`requirements-analysis.txt`: scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6, joblib 1.6.0,
threadpoolctl 3.8.0 (and the transitive narwhals 2.30.0 and cloudpickle 3.1.3). The code
refuses any other version of the first five.

## 14. Leakage safeguards and known limitations

- Scaling, C and the S1 input are chosen and fitted inside the folds; the held-out fold
  never influences its own model (tested by changing held-out values and labels).
- Fold assignment uses only IDs and targets. No threshold is chosen. No calibration,
  final-test, reserve or source-test record is opened, and the runner has no option for them.
- Residual optimism that this protocol cannot remove: the single-feature AUROCs of all 8,000
  training records were already reported (`TRAINING_RUN_RESULTS.md`), and the 500 pilot
  records informed the correctness policy. The candidate sets come from D36, not from those
  numbers; S1 is chosen inside the folds; and the grid, thresholds of the decision rule and
  seeds were fixed before any fit. Unbiased performance estimates come only from the final
  test.
- Labels are automatic and exclude ambiguous answers, which changes the evaluated
  population. One model, prompt, sampling seed and source split.

## 15. Commands

`experiments/select_triviaqa_combiner.py` (`--root` only; no partition or store option):

- `preflight`: package versions, protocol ID, manifest training entry and ledger checks;
  fits nothing.
- `run`: the whole protocol; writes the outputs above, refusing to replace any different
  existing file.
- `verify`: recomputes everything in a fresh process and requires byte-identical outputs and
  valid artifacts.
