# Experiment Contract

Status: in use for development work. The 500-question TriviaQA development pilot has been run (`DECISIONS.md` D32; aggregate development diagnostics in `PILOT_RESULTS.md`). Correctness labels follow the tri-state policy in `CORRECTNESS_POLICY.md` (D35) for all new runs. The experiment configuration is frozen as `secondlook_experiment_v1` and the TriviaQA training, calibration and final-test partitions are built (`triviaqa_partitions_v1`, D36). All 8,000 training records have been analyzed and labelled under the tri-state policy (D37; development diagnostics in `TRAINING_RUN_RESULTS.md`). The training-only combiner-selection protocol `triviaqa_combiner_selection_v1` (D38, `COMBINER_PROTOCOL.md`) has been run on the training partition only (D39, `COMBINER_SELECTION_RESULTS.md`): the token-only model is the deployment candidate, and all four candidate models are frozen with uncalibrated outputs. The calibration protocol `triviaqa_calibration_v1`, the state policy `triviaqa_state_policy_v1` and the final-test plan `triviaqa_final_test_plan_v1` are frozen (D40, `CALIBRATION_PROTOCOL.md`, `FINAL_TEST_PLAN.md`). That protocol has been run on the calibration partition only (D41, `CALIBRATION_RESULTS.md`): all 4,000 calibration records were analyzed, four Platt calibrators were fitted and the token-only state thresholds were selected. These are calibration-development results. Final-test records have received no inference, and no evaluation result in the sense of §8 exists yet.

This document fixes how SecondLook is evaluated **before** any results are seen. Items marked **Open** must be settled and recorded in `DECISIONS.md` before the test partition is evaluated.

## 1. Datasets

| Role | Dataset | Use |
|---|---|---|
| Primary (in-distribution) | TriviaQA | training, calibration and test partitions |
| Out-of-distribution | TruthfulQA (generation format) | evaluation only |
| Out-of-distribution | a short-answer science QA set with references that can be matched deterministically | evaluation only |

- OOD sets are never used to fit, calibrate or tune anything. They are evaluated with the model and calibration fitted on TriviaQA.
- TriviaQA source: `unfiltered.nocontext` from Hugging Face `mandarjoshi/trivia_qa` at a pinned commit (`DECISIONS.md` D30). Raw files are local and git-ignored.
- **Open:** which science dataset to use and how it is converted to short answers; TruthfulQA matching strategy (§3).
- Dataset identifiers, revisions and checksums are recorded with every run.

## 2. Partitions

- TriviaQA is split into three disjoint partitions by question ID, using a fixed recorded seed:
  - **training**: fit the feature combiner and choose its hyperparameters;
  - **calibration**: fit Platt scaling and choose state thresholds;
  - **test**: untouched until final evaluation.
- **Invariant:** no question appears in more than one of the training, calibration and test partitions.
- **Source split roles (`DECISIONS.md` D31):** the source train split is the development pool; training and calibration are drawn from it. The source validation split is reserved as the untouched final-test pool. The source test split is excluded from any label-bearing use because it has no answer aliases.
- **Pilot (D31):** 500 source-train records chosen by `sha256_ranked_triviaqa_pilot_v1` with seed `secondlook-triviaqa-pilot-v1`. They are development data, evaluated by the resumable pilot runner (D32), whose AUROCs and summaries are development diagnostics only. They form the start of the training partition (D36) and never enter calibration or the final test.
- **v1 partitions (`triviaqa_partitions_v1`, D36):** algorithm `sha256_ranked_triviaqa_partitions_v1`, seed `secondlook-triviaqa-partitions-v1`, revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`.

  | Partition | Source | Records | Construction |
  |---|---|---|---|
  | training/development | train | 8,000 | the 500 pilot records in pilot order, then the first 7,500 non-pilot records in ranking order |
  | calibration | train | 4,000 | the next 4,000 records in the same ranking |
  | reserve | train | 75,622 | all remaining usable records; count and digests only, content not written |
  | final test | validation | 11,313 | every usable record, in source order; not ranked or sampled |
  | — | test | 0 | excluded; no answer aliases, never read |

  The ranking key is the SHA-256 of the canonical JSON object `{algorithm_version, seed, dataset_revision, configuration, source_split, question_id}` (sorted keys, compact separators, UTF-8), ascending, then question ID. Question text, aliases, answer type, row order and random generators are not used.
- The tracked manifest `data/manifests/triviaqa_partitions_v1.json` records counts, ordered and membership digests of question IDs, output hashes and the frozen configuration; it holds no IDs, questions or aliases. The JSONL records themselves are git-ignored. `experiments/build_triviaqa_partitions.py verify` regenerates them and requires identical bytes.
- Build checks: exact counts; no duplicates within a partition and no overlap across partitions (reserve included) by question ID, exact question or conservative question key (NFKC, casefold, whitespace collapse); the pilot only in training; complete coverage of the usable source train and source validation; at least one usable alias per record.
- The final test is evaluated only after the feature subset, combiner, calibration, thresholds and analysis plan are frozen. Final-test records have received no inference (calibration records were analyzed for D41). The final-test executor is frozen and tested on synthetic data only (`FINAL_TEST_EXECUTION.md`, D42); the final test is unopened and unrun, and no final-test result exists. Any later re-run on the final test must be reported as such.

## 3. Correctness labels

Primary labelling is **alias-aware normalized matching** (`secondlook.matching`, `DECISIONS.md` D29):

- Only the primary answer is labelled. Sampled answers never receive correctness labels.
- Normalize the model answer and every reference alias with rule `nfkc_casefold_unicode_punctuation_articles_v1`, in this order: Unicode NFKC; Unicode casefolding; replace every character whose Unicode category starts with `P` with a space; split on whitespace; drop tokens exactly equal to `a`, `an` or `the`; join with single spaces. Symbols, digits and letters (including accents) are kept.
- An answer is `correct` if its normalized form is exactly equal to at least one normalized alias, otherwise `incorrect`. The first matching alias in input order is recorded, along with every normalized alias.
- An answer that normalizes to an empty string is `incorrect`. An alias that is blank or normalizes to an empty string is an error for the matcher. The TriviaQA adapter (D31) drops such aliases individually before matching, records each with a reason code, and rejects a record only when no usable alias remains.
- The rule has not been compared with TriviaQA's official evaluator and is not claimed to reproduce it.
- **Correctness policy (`DECISIONS.md` D35, `CORRECTNESS_POLICY.md`):** new runs use `exact_with_forward_containment_ambiguity_v1`. An exact match is `correct`. Otherwise, if the complete normalized alias token sequence occurs contiguously inside the normalized answer (forward whole-token containment), the label is `ambiguous`; otherwise it is `incorrect`. Containment never produces `correct`, and reverse (answer inside alias) or symmetric containment is not used. `ambiguous` means only that the deterministic rules cannot assign a reliable binary label.
- Ambiguous answers get no binary target. They are excluded from primary binary training targets, calibration and the §8 metrics, counted for every set, and kept for sensitivity analysis and later manual or judge review. Every evaluation run records its correctness-policy version, and its schema must support all three labels. The pilot rows of D32 stay valid under their original exact-only schema.

Optional **cached judge** (an LLM or other model) for cases the rules cannot settle:

- Outputs exactly one of `correct`, `incorrect`, `ambiguous`.
- Input: the question, the reference answers/aliases and the candidate answer. Nothing else.
- The judge must **never** receive: token-level uncertainty values, semantic clusters or other sampled answers, features, risk scores or states, partition membership, the method being evaluated, or any aggregate results.
- Judge model, prompt and version are part of the run configuration. Judgements are cached and reused; they are never regenerated silently.
- `ambiguous` labels are excluded from the primary binary metrics and counted separately for each evaluation set.

For TruthfulQA, labels must use its correct/incorrect reference answers or the judge. Exact-match rules alone are not assumed to be enough.

## 4. Semantic clustering contract

- **Question-aware bidirectional NLI.** Each answer is put in the context of its question before comparison. Two answers are equivalent only if entailment holds in both directions. The input template is `Question: <question>
Answer: <answer>` (`DECISIONS.md` D23). Frozen for `secondlook_experiment_v1` (D36): `cross-encoder/nli-deberta-v3-small` at its pinned revision with the label-argmax rule `bidirectional_argmax_entailment_v1` and clustering `ordered_complete_link_first_fit_v1`.
- **Store every directed pair.** Each ordered comparison (A→B and B→A, kept separately) is stored with its full label distribution, the exact NLI input texts and the NLI model revision. Clusters can then be rebuilt and audited without rerunning the NLI model.
- **Deterministic clustering.** Fixed input order (sample index), fixed tie-breaking, and a versioned algorithm. The same stored pairs always give the same clusters.
- **Threshold sensitivity.** If a probability threshold is used, cluster features and downstream metrics are reported across a threshold grid declared in advance. The threshold is chosen on training/calibration data only.
- **Known failure cases.** NLI equivalence is unreliable for numbers (1944 vs 1945), dates and date granularity, negation, and partial overlap (for example "Curie" vs "Marie Curie", or a city vs a broader region). These categories are covered by the label audit (§9) and documented as failure modes. No special-case rule is added without a `DECISIONS.md` entry.
- **Non-transitivity and order risk.** Bidirectional entailment is not transitive, so greedy clustering can depend on processing order. An order-sensitivity check re-clusters under fixed permutations on training/calibration data and reports how often the resulting partition changes.
- **Naming.** The entropy feature is called `sample_semantic_entropy`. It is the Shannon entropy (natural log) of the cluster frequencies among the five samples.
- **No reproduction claim.** Five-sample, frequency-based cluster entropy is a simplified variant. It is not claimed to reproduce the complete semantic-entropy method from the research literature.

## 5. Features (initial established set)

All features are computed from the primary answer and the five samples only. Gold labels are never used. Token statistics follow the definition fixed in `PRODUCT_SPEC.md` §4.

| Feature | Definition |
|---|---|
| `mean_nll` | arithmetic mean of selected-token surprisal (−ln p, nats) over the primary answer's non-special tokens |
| `logprob_p10` | 10th percentile of selected-token log probability (ln p) over the primary answer's non-special tokens, by the linear-interpolation convention below |
| `mean_token_entropy` | arithmetic mean of full next-token distribution entropy (nats) over the primary answer's non-special tokens |
| `sample_semantic_entropy` | §4 |
| `dominant_cluster_share` | fraction of the five samples in the largest semantic cluster |
| `cluster_count` | number of semantic clusters among the five samples |
| `answer_token_count` | number of non-special generated tokens in the primary answer |

- **Token set.** The primary-answer token features use every generated token except special tokens (for example `<|im_end|>`). Punctuation and whitespace tokens are included. Character offsets are not used. An answer with no non-special tokens has no features and fails closed (`DECISIONS.md` D21).
- **Percentile convention.** Sort the values ascending as x₀ … xₙ₋₁; position p = 0.10 · (n − 1); `logprob_p10` = x⌊p⌋ + (p − ⌊p⌋) · (x⌈p⌉ − x⌊p⌋). With one token it equals that token's log probability.
- **Truncation flag.** `is_truncated` is true when the primary answer did not end with an EOS token (it reached the maximum new tokens). It is recorded with the features as an operational flag, not a model input in `secondlook_experiment_v1`.
- **Feature roles in `secondlook_experiment_v1` (D36):** seven candidate model inputs: `mean_nll`, `negative_logprob_p10` (the negated `logprob_p10`), `mean_token_entropy`, `answer_token_count`, `sample_semantic_entropy`, `dominant_cluster_share` or its inverse `semantic_disagreement` (never both in one linear model), and `cluster_count`. The subset was chosen on the training partition only, among the four predeclared candidate methods of `COMBINER_PROTOCOL.md` (D38), which use `semantic_disagreement` and never `dominant_cluster_share`: the deployment candidate is token-only (`mean_nll`, `negative_logprob_p10`, `mean_token_entropy`, `answer_token_count`; D39).
- **Deferred:** `entity_surprisal` (surprisal over name, number and date tokens) is not part of v1. No validated reference-free entity-span extractor exists, locating spans with reference aliases would leak label information, and an unvalidated NER model would change the model and resource contract. Reintroducing it needs a new contract version.
- **Baseline/diagnostic only:** raw minimum selected-token probability. It is promoted to a feature only if training/calibration evidence supports that, with a `DECISIONS.md` entry. The vocabulary tail mass is a numerical diagnostic only.
- Features may be added or removed only on the basis of training/calibration results, and every change is recorded in `DECISIONS.md`.

## 6. Model fitting

- **Combiner:** L2-regularized logistic regression predicting *answer incorrect*. Features are standardized using training-partition statistics only: inside cross-validation, statistics of each fit's own training rows; for a final model, statistics of all determinate (correct or incorrect) training records. Ambiguous and can't-tell records are never used. The regularization strength is chosen by cross-validation inside the training partition.
- **Selection protocol (D38):** `COMBINER_PROTOCOL.md` (`triviaqa_combiner_selection_v1`, scikit-learn 1.9.1): deterministic label-stratified 5 × 5 nested cross-validation, C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, out-of-fold AUROC as the primary metric, a paired bootstrap and a predeclared useful-improvement and selection rule. It uses the training partition only.
- **Calibration:** Platt scaling of each frozen combiner's raw logit, fitted **only** on the calibration partition (`CALIBRATION_PROTOCOL.md` §3–§4, D40): unpenalized maximum likelihood, fail closed on separation, too few records or a slope below 0.0001; deterministic 5-fold cross-fitting for every reported calibration metric; final calibrator on all determinate calibration records.
- **State thresholds** (Consistent — lower risk / Uncertain / High risk — verify; Can't tell when the analysis did not complete): chosen on the calibration partition for the token-only method only, by the fixed-sequence Clopper–Pearson rule of `CALIBRATION_PROTOCOL.md` §7 (consistent upper bound ≤ 0.25, high-risk lower bound ≥ 0.90, α 0.025 each). The values are recorded in D41.

## 7. Compared methods

Each method uses the same partitions, the same pipeline and its own Platt scaling. Feature sets and hyperparameters are selected and fitted on the training partition, Platt scaling is fitted on the calibration partition, and the final test is used only for evaluation:

1. **Token-only** — token-based features only.
2. **Semantic-only** — semantic features only.
3. **Combined** — all features.

The best-single-feature baseline S1 of `COMBINER_PROTOCOL.md` is frozen and compared with them in the same way. The method selected by the D38 rule on the training partition is the deployment candidate; the others are kept as comparisons.

## 8. Metrics

The positive class is **incorrect answer**. Report on the test partition and on each OOD set:

- **AUROC**.
- **AUPRC**, always reported next to the **error prevalence** (the no-skill baseline).
- **Brier score**.
- **Log loss**.
- **ECE** with 10 equal-mass bins (primary) and 10 equal-width bins (secondary), declared in D40.
- **Reliability diagram**, using the same binning as ECE and showing bin counts, with Wilson 95% intervals per bin.
- **Selective accuracy and risk** against coverage (5% to 100% in 5% steps) when answers are kept in order of increasing predicted risk.
- **Bootstrap confidence intervals** for every metric, resampling questions: 2,000 resamples, 95% percentile intervals, fixed seeds (D40).
- **Paired bootstrap confidence intervals for differences** between all six pairs of S1, semantic-only, token-only and combined, resampling the same questions for both methods. They are descriptive; the deployment method is fixed by D39.
- **Answer states** (token-only): count, share, observed error and Clopper–Pearson interval per state, with the promise checks of `FINAL_TEST_PLAN.md` §6.

The final-test analysis, its primary endpoint and its report layout are frozen in `FINAL_TEST_PLAN.md`.

Also report sample counts, the label distribution, the number of ambiguous labels (excluded from the metrics above, per §3), and pipeline failure counts for every evaluation set.

## 9. Manual label audit

- A stratified random sample of labelled answers is reviewed by hand. Strata: label (`correct`/`incorrect`/`ambiguous`), labelling path (rule match vs judge) and predicted-risk range.
- Report disagreement between the automatic and manual labels for each stratum.
- A separate audit of stored NLI pairs covers the §4 failure categories: numbers, dates, negation and partial overlap.
- **Open:** audit sample sizes. Sampling seeds are recorded.
- **Pilot label audit (`DECISIONS.md` D33):** the exact-match labels of the development pilot were audited with the blinded protocol in `LABEL_AUDIT_PROTOCOL.md` (80 items in four label-based strata). Its predicted-risk and judge-path strata are not used yet, because no calibrated risk score and no judge exist. The audit was completed as an LLM-assisted exploratory review (D34), not a human audit, so it is not ground truth; it informed the matching-sensitivity analysis (`MATCHING_SENSITIVITY.md`) and the conservative policy (D35). A genuine human audit remains desirable.

## 10. Integrity rules

- Every reported number, plot and failure example comes from a real, reproducible run with a recorded configuration and run identity.
- No invented, simulated, synthetic or hand-edited final results. Synthetic data is allowed only in tests and never feeds reported results.
- Negative and null results are reported.
- Token- or sentence-level indicators are never presented as calibrated correctness probabilities.

## 11. Known limitation: pretraining overlap

The candidate model's pretraining data is not public. TriviaQA, TruthfulQA and science QA content may have been seen during pretraining. Results describe this model's behaviour on these datasets and cannot rule out memorization effects. The project cannot measure this overlap and will not claim to.
