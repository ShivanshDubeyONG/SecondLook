# SecondLook

**Visualizing and Evaluating Uncertainty in Language-Model Answers**

> *A local uncertainty signal, not a truth detector.*

SecondLook is an interactive question-answering system that combines token-level confidence and semantic disagreement to identify answers worth verifying. It calibrates and evaluates that uncertainty signal using held-out QA datasets, while documenting confident mistakes and domain failures.

> **Important:** SecondLook measures **model uncertainty—not factual truth**. A confident answer can still be wrong.

---

## What It Does

When a user asks a question, SecondLook generates an answer from a local language model and exposes two complementary uncertainty signals:

1. **Token Uncertainty**
   - Records next-token probabilities and distribution entropy during generation.
   - Highlights uncertain tokens in a heatmap and shows top next-token alternatives on hover/focus.
2. **Semantic Disagreement**
   - Generates 5 sampled answers for the same question.
   - Groups them by meaning using bidirectional Natural Language Inference (NLI) entailment.

These signals are combined into a calibrated answer-level risk score (logistic regression + Platt scaling on a separate calibration split) and mapped to three honest UI states:

- **Consistent — lower risk:** low risk score and all five samples agree. The calibration data put a group-level upper bound on the error rate of such answers. Any individual answer can still be wrong.
- **Uncertain:** neither of the other states. No error promise.
- **High risk — verify:** high risk score. The calibration data put a group-level lower bound on the error rate of such answers. Any individual answer can still be right.
- **Can't tell:** the analysis did not complete, for example because of a pipeline or NLI failure.

The thresholds were chosen on the calibration partition by a frozen rule (`docs/CALIBRATION_PROTOCOL.md`, `docs/DECISIONS.md` D41). The local API computes the same risk and states for new questions (see below).

---

## Planned Evaluation

- **Datasets:** TriviaQA (train / calibration / untouched test splits) plus out-of-distribution checks on TruthfulQA and Science QA.
- **Metrics:** AUROC, AUPRC (with error prevalence), reliability diagrams, Expected Calibration Error (ECE), Brier score, and selective-accuracy curves with bootstrap confidence intervals.
- **Baselines:** Token probability only vs. semantic disagreement only vs. combined model.
- **Failure Modes:** Dedicated documentation of confident mistakes, valid phrasing uncertainty, NLI clustering errors, tokenization artifacts, and domain shift.

---

## Tech Stack

- **ML Engine:** PyTorch, Hugging Face Transformers (`Qwen2.5-1.5B-Instruct`), `cross-encoder/nli-deberta-v3-small`, scikit-learn
- **Backend & Data:** FastAPI, Pydantic v2, Uvicorn, DuckDB, JSON/JSONL with configuration hashing
- **Frontend (planned, not built):** React, TypeScript, Vite

---

## Running the Local API

The backend serves on loopback only and loads the pinned models offline from the local `hf_cache/`; it never downloads anything. Install the application dependencies into the project `.venv` (`requirements-app.txt`), then:

```powershell
.venv\Scripts\python.exe -m secondlook.app            # http://127.0.0.1:8765
```

Routes, schemas, error codes and storage rules are in `docs/API_CONTRACT.md`; the wording and views a frontend must follow are in `docs/UI_BEHAVIOUR.md`. Saving a result to local history is opt-in per request; saved questions are stored as plain text in `artifacts/app/secondlook_app.duckdb`.

---

## Repository Status

The core Python engine runs one question end to end on a local GPU: a greedy primary answer with token statistics, five sampled answers, directed NLI scores, provisional semantic clusters and features, and DuckDB storage of the result. Seven of the eight planned initial features are implemented; `entity_surprisal` is deferred from the v1 experiment contract. An exact alias matcher for correctness labels exists. A TriviaQA adapter reads the pinned local source, and a deterministic 500-question pilot has been selected from the source train split. The pilot has been run through the full analysis and labelled by exact alias matching; its aggregate development diagnostics are in `docs/PILOT_RESULTS.md`. They are not calibrated and are not evaluation results.

A blinded, resumable audit tool for the pilot's exact-match labels has been built (`docs/LABEL_AUDIT_PROTOCOL.md`). Its 80 items were reviewed as an LLM-assisted exploratory review, not a human audit, and are not ground truth. A development-only matching-sensitivity analysis compared exact matching with whole-token containment rules (`docs/MATCHING_SENSITIVITY.md`). The resulting conservative correctness policy keeps exact matching as the only automatic route to `correct` and labels forward containment `ambiguous`, which is excluded from binary targets and metrics (`docs/CORRECTNESS_POLICY.md`).

The experiment configuration is frozen as `secondlook_experiment_v1`, and deterministic TriviaQA partitions are built (`docs/DECISIONS.md` D36): 8,000 training records (the 500 pilot records first), 4,000 calibration records and an 11,313-record final test drawn from source validation. The frozen pipeline has been run over all 8,000 training records with tri-state correctness labels (`docs/DECISIONS.md` D37); the first 500 reproduce the pilot exactly, and aggregate development diagnostics are in `docs/TRAINING_RUN_RESULTS.md`. All 4,000 calibration records have since been analyzed (`docs/DECISIONS.md` D41), and all 11,313 final-test records were analyzed once, in the single final-test run (D43).

A training-only protocol for choosing the feature combiner was frozen before any fit (`docs/COMBINER_PROTOCOL.md`, `docs/DECISIONS.md` D38). It compares a best-single-feature baseline, token-only, semantic-only and combined L2 logistic regressions with deterministic nested cross-validation and a predeclared improvement rule. It has been run on the 7,771 determinate training records (`docs/DECISIONS.md` D39, aggregate results in `docs/COMBINER_SELECTION_RESULTS.md`). By the frozen rule the token-only model is the deployment candidate: the combined model was better on out-of-fold AUROC by less than the predeclared 0.005 margin, so under that rule it does not add useful value. All four models are frozen under `data/combiners/`. Their outputs are uncalibrated development scores: no Platt scaling has been fitted and no threshold chosen.

The calibration protocol, the answer-state rule and the final-test analysis plan were frozen before any calibration-partition inference (`docs/CALIBRATION_PROTOCOL.md`, `docs/FINAL_TEST_PLAN.md`, `docs/DECISIONS.md` D40). The protocol has been run once on the calibration partition (`docs/DECISIONS.md` D41, aggregate results in `docs/CALIBRATION_RESULTS.md`). Four Platt calibrators and the token-only state thresholds are frozen under `data/calibrators/` and `data/state_policies/`. On the calibration partition, the lower-risk group's error rate had a one-sided upper bound of 0.2407 (target ≤ 0.25), and the high-risk group's error rate had a one-sided lower bound of 0.9031 (target ≥ 0.90). These are calibration-development results: they are group-level, and the final test may not reproduce them.

The final test has been run once with the frozen executor (`docs/FINAL_TEST_EXECUTION.md`, `docs/DECISIONS.md` D42–D43; aggregate results in `docs/FINAL_TEST_RESULTS.md`). On the 11,008 determinate final-test answers (305 ambiguous answers excluded, 0 can't tell), the token-only deployment method had calibrated AUROC 0.8596 [0.8525, 0.8668] and equal-mass ECE 0.0158 [0.0121, 0.0235]. Both state promises held at group level: the lower-risk group's error rate had a one-sided upper bound of 0.2057 (target ≤ 0.25; observed error 0.1831, so about one in five such answers was still labelled incorrect), and the high-risk group's error rate had a one-sided lower bound of 0.9008 (target ≥ 0.90, met by under 0.001). The combined model ranked slightly better (ΔAUROC +0.0030) but is a descriptive comparison only; token-only stays the deployment method. These results are in-distribution (TriviaQA), use automatic labels, cannot rule out pretraining overlap, and say nothing about out-of-distribution questions.

A local application backend now applies the frozen token-only risk to new questions (`docs/API_CONTRACT.md`, `docs/DECISIONS.md` D44–D45). It loads the frozen combiner, calibrator and thresholds with hash checks, reproduces the calibration-run probabilities and states for all 4,000 calibration records (`experiments/check_live_risk_parity.py`), and serves a versioned result over a loopback-only FastAPI server with opt-in local history. Its evaluation context comes from the final-test report. A live answer's risk is an estimate for that kind of answer, not a verdict on it.

Not built yet: out-of-distribution evaluation, a human label audit and the frontend. The NLI clustering rule is a provisional baseline and has not been validated. See `docs/DECISIONS.md` for details.
