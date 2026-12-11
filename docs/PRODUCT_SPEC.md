# Product Specification

Status: partly implemented. The core engine produces the primary answer with token statistics, the five samples, directed NLI scores, provisional clusters and semantic features, and stores results (`DECISIONS.md` D18–D28). Seven of the eight planned initial features exist; `entity_surprisal` is deferred from the v1 experiment contract (D36). The training-partition combiners are frozen (D39). The calibration protocol, the answer-state policy and the final-test plan are frozen (D40, `CALIBRATION_PROTOCOL.md`, `FINAL_TEST_PLAN.md`). The calibrators and state thresholds have been fitted on the calibration partition (D41, `CALIBRATION_RESULTS.md`). The frozen pipeline has been evaluated once on the untouched TriviaQA final test (D43, `FINAL_TEST_RESULTS.md`); no out-of-distribution result exists yet. A local backend API applies the frozen token-only risk and states to new questions (D44–D45, `API_CONTRACT.md`); the wording and views a frontend must follow are in `UI_BEHAVIOUR.md`. A local frontend is implemented and served from the same origin as the API (D46–D48): Analyze, Results, How it works and Failure lab.

## 1. Claim

SecondLook shows how uncertain a local language model is about a short answer, and estimates how likely that answer is to be wrong based on held-out evaluation. It is **a local uncertainty signal, not a truth detector**.

It does not detect hallucinations, check facts, verify truth or guarantee correctness. A model that is consistently and confidently wrong can receive a low-risk result.

## 2. User workflow

1. The user enters a short factual question.
2. The system generates one **primary answer** with a local open-weight model.
3. The system generates **five sampled answers** to the same question under controlled sampling settings.
4. The UI shows:
   - the primary answer, with token-level uncertainty highlighting;
   - the five samples, grouped into meaning clusters;
   - an answer-level state (Consistent — lower risk / Uncertain / High risk — verify / Can't tell) with the calibrated risk and the signals behind it;
   - a permanent limitations notice.
5. The user decides whether the answer is worth verifying elsewhere. SecondLook does not do that verification.

## 3. Local answer generation

- Runs locally on open weights: `Qwen2.5-1.5B-Instruct` at a pinned revision, fixed in the frozen experiment configuration `secondlook_experiment_v1` (`DECISIONS.md` D36).
- Targets short answers (an entity, number, date or short phrase), not long-form text.
- The five samples use stochastic sampling with fixed, recorded settings and seeds.
- The primary answer uses deterministic greedy decoding (`DECISIONS.md` D19). Its maximum new tokens (32) and number of next-token alternatives are fixed in the frozen v1 configuration (D36); they were not tuned for output quality.
- The primary answer and all five samples use one versioned prompt, `concise_short_answer_v1` (`DECISIONS.md` D25): a fixed system message asking for only the shortest direct answer, and the question exactly as entered. The prompt controls the form of the response only; it does not make answers more likely to be correct. Its effect on the signals is still to be evaluated on training/calibration data.
- The prompt template, decoding parameters, seeds and model revision are part of the run configuration.

## 4. Token-level uncertainty

For each generated token of the primary answer (prompt tokens and special tokens excluded), record:

| Field | Definition |
|---|---|
| token text | decoded text of the selected token |
| probability | p(selected token) from the model's next-token distribution |
| log probability | ln p(selected token) |
| surprisal | −ln p(selected token), in nats |
| entropy | Shannon entropy of the **full** next-token distribution over the vocabulary, in nats |
| next-token alternatives | top-k tokens with their probabilities at that position (k from config) |
| character offsets | start/end offsets of the token in the final answer string, for highlighting; absent for special tokens, and absent for the whole answer (with a recorded reason) when they cannot be verified (`DECISIONS.md` D20) |

These statistics are computed from the **raw logits**, before any generation processor (temperature, top-k/top-p and similar) changes them (`DECISIONS.md` D13, D18).

**Invariant:** the selected-token probability and the entropy must have one mathematically explicit definition: which logits, which softmax, which vocabulary, which log base. That same definition is used in generation, caching and evaluation, and it is recorded in the run configuration.

Token values describe the model's next-token distribution only. They are **not** correctness probabilities for the token, phrase or sentence. Any token or sentence colouring in the UI is labelled exactly:

> "Local uncertainty indicator—not a calibrated sentence correctness probability."

## 5. Semantic disagreement (five samples)

- The five sampled answers are compared pairwise with a natural-language-inference (NLI) model.
- Comparisons are **question-aware**: each answer is placed in the context of the question before the NLI model compares it, so short answers such as "Paris" are judged as answers to that question.
- Two answers are treated as equivalent only if entailment holds **in both directions**.
- Answers are grouped into clusters by a deterministic procedure: fixed input order and fixed tie-breaking, so the same inputs always give the same clusters.
- Clusters show that answers agree in meaning. They say nothing about whether those answers are correct.

The full clustering contract, including stored NLI pairs, threshold sensitivity, known failure cases and the entropy definition, is in `EXPERIMENT_CONTRACT.md` §4. The NLI model and the entailment decision rule are fixed in the frozen v1 configuration (D36). They are not validated.

## 6. Answer-level calibrated risk

- Features from token uncertainty and semantic disagreement are combined by a model fitted on the training partition and calibrated on a separate calibration partition (`EXPERIMENT_CONTRACT.md`).
- The output is the **estimated probability that the primary answer is incorrect**, as measured on held-out data from the evaluation distribution (TriviaQA).
- The calibration holds only roughly, and only for questions like those in the evaluation data. The UI must say that it can degrade on other kinds of questions.

## 7. Answer states

| State (UI label) | Meaning |
|---|---|
| **Consistent — lower risk** | The analysis completed, the token-only risk score is at or below the lower threshold, and all five samples fall in one meaning cluster. On the calibration partition this group's error rate has a one-sided 97.5% upper bound of at most 0.25. That is a group-level statement; it does not mean this answer is correct. |
| **Uncertain** | The analysis completed and the answer is in neither other state. No error promise. |
| **High risk — verify** | The analysis completed and the token-only risk score is at or above the upper threshold. On the calibration partition this group's error rate has a one-sided 97.5% lower bound of at least 0.90. That is a group-level statement; it does not mean this answer is wrong. |
| **Can't tell** | The analysis did not complete (a failure in generation, NLI, clustering or feature extraction), or it completed but its risk could not be computed (`risk_failure`, `API_CONTRACT.md`). No risk is estimated. |

- The rule, the targets and the selection procedure are frozen in `CALIBRATION_PROTOCOL.md` §7 (D40). Thresholds are selected on the calibration partition only, never on the test partition. Their values were fixed on the calibration partition (D41). A state whose bound cannot be met on the calibration data stays empty and is never shown.
- **Can't tell** is shown exactly when the analysis did not complete or its risk could not be computed. Every other completed analysis gets one of the other three states. A short or truncated answer is scored normally and keeps its truncation flag.
- Any pipeline failure maps to **Can't tell**, never to Consistent.
- On the untouched TriviaQA final test (D43, `FINAL_TEST_RESULTS.md`) both group-level bounds held. The observed error rates shown to users with each state come from that report, are served by the backend and are never hard-coded in a frontend (`UI_BEHAVIOUR.md`).
- The bounds hold only under the assumption that new questions resemble the calibration questions (TriviaQA). They are not guarantees about future questions. Agreement between samples is not correctness.

## 8. Frontend views

1. **Ask view** — question input, primary answer, state badge, calibrated risk and the limitations notice.
2. **Token view** — the primary answer with each token highlighted by a selectable measure (surprisal or entropy). Hover or keyboard focus shows that token's probability, entropy and next-token alternatives. The colouring carries the label from §4. Colour is never the only way information is shown.
3. **Samples view** — the five sampled answers grouped by cluster, with cluster sizes, and whether the primary answer falls in the largest cluster.
4. **Evaluation view** — reliability diagrams, selective-accuracy curves and metric tables with confidence intervals, loaded only from real evaluation outputs.
5. **Failure view** — documented real failure cases (for example confident mistakes, NLI clustering errors, tokenization artifacts), loaded from real runs.
6. **History** — results the user chose to save, replayed from local storage and labelled as saved results; no model is run on replay (`UI_BEHAVIOUR.md`).

The Phase 7A backend serves the data for views 1–3 and 6. Current status (D48): view 4 is the Results area, generated at build time from the tracked final-test, combiner-selection and calibration reports and their figures, with no API. View 5 is the Failure lab: it uses labelled illustrative examples and the documented development smoke example (D26), with aggregate final-test counts; no illustration is presented as a result and no final-test record is shown. How it works explains the pipeline in plain language.

## 9. Public demo strategy

- **Primary mode: replay.** The demo mainly plays back pre-computed results from real model runs. It labels the model, the configuration and the fact that results are pre-computed.
- **Optional: slower live analysis.** Where hardware allows, the demo may also run the full pipeline on a new question. It is labelled as live and slower.
- No synthetic or hard-coded results are ever presented as evaluation evidence.
- Replay examples are chosen by a documented rule and must include failures and confident mistakes, not only successes.
- The application is local-only, served on loopback (D44). A public deployment target for this replay demo is Open.
- Separately, a synthetic interface preview is hosted as a static site (D63). It runs no model, shows only labelled synthetic fixtures and is not the replay demo described here.

## 10. Visible limitations (shown in the UI)

- Measures model uncertainty, not factual truth.
- Confident, consistent answers can be wrong.
- Calibration was measured on a specific dataset and model, and can degrade on other kinds of questions.
- Token colouring is a local uncertainty indicator, not a calibrated correctness probability.
- The model may have seen evaluation questions during pretraining (see `EXPERIMENT_CONTRACT.md`).

## 11. Non-goals

- Hallucination detection, fact-checking or truth verification.
- Retrieval-augmented generation, vector databases or retrieval benchmarking.
- Fine-tuning the language or NLI model.
- Agents or tool-using workflows.
- Long-form or multi-turn chat answers.
- Sentence-level calibrated correctness scores.
- Product features unrelated to uncertainty display and evaluation.
