# SecondLook

SecondLook runs a small language model on your own computer, answers a short factual question, and measures how uncertain the model was about that answer.

**It is a local uncertainty signal, not a truth detector.** It does not look anything up, check facts or detect hallucinations, and a model that is consistently and confidently wrong can still get a low-risk result.

## What it does

- **Local answer generation.** Qwen2.5-1.5B-Instruct writes one concise answer with greedy decoding. Nothing leaves the computer.
- **Token uncertainty.** For each generated token: the probability of the chosen token, its surprisal, the entropy of the full next-token distribution and the top next-token alternatives.
- **Five-answer meaning agreement.** The model answers five more times with sampling. A language-inference model (`cross-encoder/nli-deberta-v3-small`) groups the answers by meaning.
- **Calibrated risk and a state.** A frozen token-only logistic model, Platt-calibrated on separate questions, estimates the risk of an incorrect answer. Frozen thresholds plus an agreement guard turn it into one of four states: **Consistent — lower risk**, **Uncertain**, **High risk — verify** or **Can't tell**.
- **System evidence.** An Evidence page shows the frozen final-test evaluation, generated from the tracked reports and checked against them.

Token colouring is a local uncertainty indicator, not a calibrated correctness probability, and agreement among samples is not proof of truth.

## What was measured

The frozen pipeline was run once on an untouched TriviaQA final test of 11,313 questions. All analyses completed. 11,008 answers had a determinate automatic label; 305 ambiguous answers are excluded from the binary metrics. The incorrect prevalence is 0.7198 [0.7116, 0.7279]; incorrect is the positive class.

These numbers describe the deployed token-only risk in aggregate. They say nothing certain about any individual answer.

| Metric (deployed token-only risk) | Final test [95% interval] |
|---|---|
| AUROC | 0.8596 [0.8525, 0.8668] |
| AUPRC (a random ranking would score about the prevalence, 0.7198) | 0.9386 [0.9342, 0.9428] |
| ECE, equal-mass bins | 0.0158 [0.0121, 0.0235] |
| Brier score | 0.1320 [0.1282, 0.1355] |
| Log loss | 0.4087 [0.3985, 0.4187] |

Observed error by state on the same test:

| State | Determinate answers | Labelled incorrect | Observed error |
|---|---|---|---|
| Consistent — lower risk | 1,240 | 227 | 0.1831 |
| Uncertain | 3,328 | 1,849 | 0.5556 |
| High risk — verify | 6,440 | 5,848 | 0.9081 |
| Can't tell | 0 | — | — |

About one in five Consistent answers was still labelled incorrect.

Intervals are paired bootstrap percentile intervals (2,000 resamples) for the metrics and Clopper–Pearson intervals for the states. Source: [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md).

**Why token-only.** Four candidate methods were compared on the training partition only, under a rule fixed in advance: a more complex method would be used only if it improved AUROC by at least 0.005 over every simpler one. Combining token and sample-agreement features gained only +0.00241 on training, so token-only was deployed ([`docs/COMBINER_SELECTION_RESULTS.md`](docs/COMBINER_SELECTION_RESULTS.md)). On the final test combined was 0.0030 higher in AUROC; that is reported, not acted on, and the deployed method was not changed after the results were seen. Sample agreement still gates the Consistent state and stays visible as evidence.

**Per answer vs aggregate.** Each analysis shows its own token readings, sample groups, raw risk score and state. The metrics above are group-level results from the final test; the app labels them as such and never presents them as a property of one answer.

## Product flow

```
question ─► one answer ─► token readings ─┐
        └─► five samples ─► meaning groups ┴─► calibrated risk ─► state
```

The person types a question and presses **Analyze**. They read the answer, its state, the estimated risk of an incorrect answer and a short explanation. They can then open the evidence: Token uncertainty, Five sampled answers and Technical details. **Evidence** shows the frozen evaluation. **Learn** explains how the signal works and how it can mislead.

## Run locally

Prerequisites (Windows):

- Python 3.11 in a project `.venv` with `requirements-app.txt` and `requirements-storage.txt` installed;
- Node.js 22;
- an NVIDIA GPU with about 4 GB of free VRAM;
- the two pinned models in the local `hf_cache/`.

The models need a one-time download: [`experiments/README.md`](experiments/README.md#reproduction). The application itself never downloads anything.

```powershell
cd frontend
npm ci
cd ..
powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1
```

Open http://127.0.0.1:8765/. The launcher builds the page if no build exists, then starts the loopback-only server. Pass `-Rebuild` to rebuild the page after a frontend change. It never installs packages. The models take about a minute to load, and Analyze stays unavailable until they are ready. Press Ctrl+C to stop.

The PyTorch and Transformers versions used are recorded in [`experiments/README.md`](experiments/README.md#tested-environment) but are not yet in a pinned manifest.

## Tests

| What | Command |
|---|---|
| Python engine, API and documentation tests | `.venv\Scripts\python.exe -m pytest` |
| Lint and format | `.venv\Scripts\python.exe -m ruff check .` and `.venv\Scripts\python.exe -m ruff format --check .` |
| Strict type check | `.venv\Scripts\python.exe -m mypy` |
| Frontend: API types, served copy, fixtures, results, types, lint, unit tests, build | `cd frontend; npm run check` |
| Browser checks with accessibility (axe), against a synthetic fake API | `cd frontend; npm run e2e` |
| The live app against the real models | `.venv\Scripts\python.exe experiments\smoke_live_app.py` |

The frontend unit tests cover the analysis views, history, navigation, the colour roles and the generated results. The browser checks cover every area at 1440, 390 and 320px in both themes, keyboard use, reduced motion, dialogs and horizontal overflow. Fixture mode (`cd frontend; npm run dev`) uses an invented, clearly labelled fake API and runs no model.

## Repository structure

| Path | Contents |
|---|---|
| `src/secondlook/` | Engine: generation, token statistics, NLI grouping, features, frozen risk and state policy. No web framework. |
| `src/secondlook/app/` | Loopback-only FastAPI layer that serves the API and the built page |
| `frontend/` | React and TypeScript interface, fake API for fixture mode, unit and browser tests |
| `experiments/` | Dataset, training, calibration and final-test runners with byte-identical `verify` commands; feasibility probes |
| `data/` | Tracked partition manifests and the frozen combiner, calibrator and state-policy artifacts (no raw data) |
| `docs/` | Specifications, protocols, result reports, figures and the decision log |
| `tests/` | Python tests and small hand-written fixtures |
| `scripts/` | The local launcher |

## Limitations

- It measures model uncertainty, not factual truth. A confident, consistent answer can still be wrong.
- It is calibrated and evaluated on TriviaQA only, with one model, prompt and sampling seed. No out-of-distribution result exists, and the risk can degrade on other kinds of question.
- Correctness labels are automatic, with no human label audit, and the model may have seen TriviaQA during pretraining.
- Answers are deliberately concise. The meaning-grouping rule is a provisional baseline.
- It runs locally, one analysis at a time. Saved history is plain text on the computer.

The six permanent limitations shown in the app are in [`docs/UI_BEHAVIOUR.md`](docs/UI_BEHAVIOUR.md#6-permanent-limitations-served-honestylimitations). The limits of the evaluation are in [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md).

## Evidence and design documentation

- **Results:** [`FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md), [`CALIBRATION_RESULTS.md`](docs/CALIBRATION_RESULTS.md), [`COMBINER_SELECTION_RESULTS.md`](docs/COMBINER_SELECTION_RESULTS.md), [`TRAINING_RUN_RESULTS.md`](docs/TRAINING_RUN_RESULTS.md), [`PILOT_RESULTS.md`](docs/PILOT_RESULTS.md), [`MATCHING_SENSITIVITY.md`](docs/MATCHING_SENSITIVITY.md) and the figures in [`docs/figures/final_test/`](docs/figures/final_test/).
- **Protocols:** [`EXPERIMENT_CONTRACT.md`](docs/EXPERIMENT_CONTRACT.md), [`CORRECTNESS_POLICY.md`](docs/CORRECTNESS_POLICY.md), [`COMBINER_PROTOCOL.md`](docs/COMBINER_PROTOCOL.md), [`CALIBRATION_PROTOCOL.md`](docs/CALIBRATION_PROTOCOL.md), [`FINAL_TEST_PLAN.md`](docs/FINAL_TEST_PLAN.md), [`FINAL_TEST_EXECUTION.md`](docs/FINAL_TEST_EXECUTION.md) and [`LABEL_AUDIT_PROTOCOL.md`](docs/LABEL_AUDIT_PROTOCOL.md).
- **Product and interface:** [`PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md), [`UI_BEHAVIOUR.md`](docs/UI_BEHAVIOUR.md), [`DESIGN.md`](docs/DESIGN.md), [`API_CONTRACT.md`](docs/API_CONTRACT.md) and [`ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- **Decisions:** [`DECISIONS.md`](docs/DECISIONS.md), a dated decision log.
- **Provenance of the Evidence page:**
  - `frontend/src/results/results.gen.ts` is generated by `npm run results:sync` from `docs/FINAL_TEST_RESULTS.md`, `docs/COMBINER_SELECTION_RESULTS.md`, `docs/CALIBRATION_RESULTS.md` and the three final-test figures.
  - It records each source's SHA-256 hash.
  - `npm run results:check` and the unit tests fail if any source changes.
- **Partitions:** training (8,000 questions), calibration (4,000) and the final test (11,313) are disjoint TriviaQA partitions. Nothing was fitted, tuned or selected on the final test, and it has been run once.

## Author and license

Shivansh Dubey. Project code and documentation are under the [MIT License](LICENSE). The license does not cover third-party models, datasets or packages; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model weights and raw datasets are not distributed with this repository.
