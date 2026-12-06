# Experiment Contract

Status: in use for development work. The 500-question TriviaQA development pilot has been run (`DECISIONS.md` D32; aggregate development diagnostics in `PILOT_RESULTS.md`). Correctness labels follow the tri-state policy in `CORRECTNESS_POLICY.md` (D35) for all new runs. No training, calibration or test partition has been built, nothing has been calibrated, and no evaluation result in the sense of §8 exists yet.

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
- **Pilot (D31):** 500 source-train records chosen by `sha256_ranked_triviaqa_pilot_v1` with seed `secondlook-triviaqa-pilot-v1`. They are development data only and never enter calibration or the final test. Whether they may join the training partition is Open. They are evaluated by the resumable pilot runner (D32), whose AUROCs and summaries are development diagnostics only.
- **Open:** training and calibration sizes and their construction within the source train split, and the size of the final-test draw from source validation.
- A partition manifest (IDs and content hashes) is written once and versioned with the run configuration.
- A check confirms there are no exact duplicates of the normalized question text across partitions.
- The test partition is evaluated only after the feature set, model, calibration, thresholds and analysis plan are frozen. Any later re-run on test must be reported as such.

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
Answer: <answer>` (`DECISIONS.md` D23). **Open:** final NLI model and decision rule (label argmax vs probability threshold).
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
| `entity_surprisal` | surprisal over tokens belonging to names, numbers and dates in the primary answer |
| `sample_semantic_entropy` | §4 |
| `dominant_cluster_share` | fraction of the five samples in the largest semantic cluster |
| `cluster_count` | number of semantic clusters among the five samples |
| `answer_token_count` | number of non-special generated tokens in the primary answer |

- **Token set.** The primary-answer token features use every generated token except special tokens (for example `<|im_end|>`). Punctuation and whitespace tokens are included. Character offsets are not used. An answer with no non-special tokens has no features and fails closed (`DECISIONS.md` D21).
- **Percentile convention.** Sort the values ascending as x₀ … xₙ₋₁; position p = 0.10 · (n − 1); `logprob_p10` = x⌊p⌋ + (p − ⌊p⌋) · (x⌈p⌉ − x⌊p⌋). With one token it equals that token's log probability.
- **Truncation flag.** `is_truncated` is true when the primary answer did not end with an EOS token (it reached the maximum new tokens). It is recorded with the features. Whether it is used as a model input is decided like any other feature.
- **Open:** how entity spans are found for `entity_surprisal`, how it is aggregated over those tokens, and its value when the answer has no such span.
- **Baseline/diagnostic only:** raw minimum selected-token probability. It is promoted to a feature only if training/calibration evidence supports that, with a `DECISIONS.md` entry.
- Features may be added or removed only on the basis of training/calibration results, and every change is recorded in `DECISIONS.md`.

## 6. Model fitting

- **Combiner:** L2-regularized logistic regression predicting *answer incorrect*. Features are standardized using training-partition statistics only. The regularization strength is chosen by cross-validation inside the training partition.
- **Calibration:** Platt scaling of the combiner's output score, fitted **only** on the calibration partition.
- **State thresholds** (Consistent / Uncertain / Can't tell): chosen on the calibration partition. **Open:** the selection criterion and the values.

## 7. Compared methods

Each method uses the same partitions, the same pipeline and its own Platt scaling:

1. **Token-only** — token-based features only.
2. **Semantic-only** — semantic features only.
3. **Combined** — all features.

## 8. Metrics

The positive class is **incorrect answer**. Report on the test partition and on each OOD set:

- **AUROC**.
- **AUPRC**, always reported next to the **error prevalence** (the no-skill baseline).
- **Brier score**.
- **ECE**, with the binning scheme (equal-width or equal-mass) and bin count declared before test evaluation.
- **Reliability diagram**, using the same binning as ECE and showing bin counts.
- **Selective accuracy**: accuracy against coverage when answers are kept in order of increasing predicted risk.
- **Bootstrap confidence intervals** for every metric, resampling questions. The number of resamples and the CI level are declared before test evaluation.
- **Paired bootstrap confidence intervals for differences** between methods (combined vs token-only, combined vs semantic-only, token-only vs semantic-only), resampling the same questions for both methods.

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
