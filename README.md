# SecondLook

SecondLook runs a small language model on your own computer, answers a short factual question, and measures how uncertain the model was about that answer.

**It is a local uncertainty signal, not a truth detector.** It does not look anything up, check facts or detect hallucinations, and a model that is consistently and confidently wrong can still get a low-risk result.

## Contents

- [What it does](#what-it-does)
- [What was measured](#what-was-measured)
- [Using the app](#using-the-app)
- [Setup](#setup)
- [Run locally](#run-locally)
- [Development](#development)
- [Tests](#tests)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Author and license](#author-and-license)

## What it does

- **Local answer generation.** Qwen2.5-1.5B-Instruct writes one concise answer with greedy decoding. Nothing leaves the computer.
- **Token uncertainty.** For each generated token: the probability of the chosen token, its surprisal, the entropy of the full next-token distribution and the top next-token alternatives.
- **Five-answer meaning agreement.** The model answers five more times with sampling. A language-inference model (`cross-encoder/nli-deberta-v3-small`) groups the answers by meaning.
- **Calibrated risk and a state.** A frozen token-only logistic model, Platt-calibrated on separate questions, estimates the risk of an incorrect answer. Frozen thresholds plus an agreement guard turn it into one of four states: **Consistent — lower risk**, **Uncertain**, **High risk — verify** or **Can't tell**.
- **System evidence.** An Evidence page shows the frozen final-test evaluation, generated from the tracked reports and checked against them.

Token colouring is a local uncertainty indicator, not a calibrated correctness probability, and agreement among samples is not proof of truth.

```
question ─► one answer ─► token readings ─┐
        └─► five samples ─► meaning groups ┴─► calibrated risk ─► state
```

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

**Partitions.** Training (8,000 questions), calibration (4,000) and the final test (11,313) are disjoint TriviaQA partitions. Nothing was fitted, tuned or selected on the final test, and it has been run once.

## Using the app

| Area | What it shows |
|---|---|
| **Analyze** | Type one precise factual question and press **Analyze**. The result shows the model answer, its state, the estimated risk of an incorrect answer and a short explanation. Token uncertainty, Five sampled answers and Technical details open on request. A two-lane illustration of the method assembles over about four seconds each time the page appears; under reduced motion it is shown finished. |
| **Evidence** | The frozen final-test results: headline metrics with intervals, observed error by state, why the deployed model is token-only, and two report figures (selective risk and equal-mass reliability). Not an analysis of your question. |
| **Learn → How it works** | The three readings, the pipeline and the main design choices, with exact definitions behind disclosures. |
| **Learn → Failure lab** | Known ways the signal can mislead, such as consistent but wrong answers and correct but high-risk ones, with clearly labelled illustrative examples. |
| **History** | Results you chose to save, replayed without running the model. They are stored as plain text in `artifacts/app/secondlook_app.duckdb` on this computer. |

Light and dark themes are available, every area works with the keyboard, and the six permanent limitations open from "Limitations · 6" in every page footer. The exact wording, states and rules are in [`docs/UI_BEHAVIOUR.md`](docs/UI_BEHAVIOUR.md); the visual system is in [`docs/DESIGN.md`](docs/DESIGN.md).

## Setup

Windows 11 is the tested platform. You need:

- Python 3.11 in a project-local `.venv`;
- Node.js 22 (or 24) for the frontend;
- an NVIDIA GPU with about 4 GB of free VRAM (tested on an 8 GB RTX 4060 Laptop GPU);
- about 4 GB of disk for the two models.

**1. Python packages.** Create the environment and install the pinned application packages. PyTorch, Transformers and their companions are not yet in a pinned manifest; install the versions recorded in [`experiments/README.md`](experiments/README.md#tested-environment), with a CUDA build of PyTorch.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt -r requirements-storage.txt
```

| File | Needed for |
|---|---|
| `requirements-app.txt` | The local API server (FastAPI, Uvicorn, Pydantic) |
| `requirements-storage.txt` | Result storage and local history (DuckDB) |
| `requirements-app-test.txt` | The application API tests |
| `requirements-analysis.txt` | Re-running combiner selection and calibration (scikit-learn); not needed for the app |

For the Python checks, also install `pytest`, `ruff` and `mypy` into the same `.venv`.

**2. Frontend packages.**

```powershell
cd frontend
npm ci
cd ..
```

**3. Models, once.** The application never downloads anything. Download the two pinned model revisions into the git-ignored `hf_cache/` with the command in [`experiments/README.md`](experiments/README.md#reproduction); this needs network access once. Raw datasets are needed only to rerun the experiments, not for the app.

## Run locally

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1
```

Open http://127.0.0.1:8765/. The launcher builds the page if no build exists, then starts the loopback-only server that serves both the page and the API. It never installs packages. The models take about a minute to load, and Analyze stays unavailable until they are ready. Press Ctrl+C to stop.

| Option | Effect |
|---|---|
| `-Rebuild` | Rebuild the page after a frontend change |
| `-Port 8800` | Use another port on 127.0.0.1 (default 8765) |
| `-ApiOnly` | Serve only the API, without building the page |

## Development

| Task | Command (in `frontend/` unless noted) |
|---|---|
| Interface against an invented, clearly labelled fake API (no model runs) | `npm run dev` |
| Interface against the real local backend | From the repository root, start the backend with `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m secondlook.app`, then run `npm run dev:real` |
| Regenerate the API types from the tracked OpenAPI snapshot | `npm run api:types` |
| Regenerate the Evidence data from the tracked reports | `npm run results:sync` |
| Regenerate the fake API's copy of the served wording | `npm run about:sync` |

The HTTP API is specified in [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md). The engine in `src/secondlook/` never imports a web framework; the API in `src/secondlook/app/` is a thin layer over it.

## Tests

| What | Command |
|---|---|
| Python engine, API and documentation tests | `.venv\Scripts\python.exe -m pytest` |
| Lint and format | `.venv\Scripts\python.exe -m ruff check .` and `.venv\Scripts\python.exe -m ruff format --check .` |
| Strict type check | `.venv\Scripts\python.exe -m mypy` |
| Frontend: API types, served copy, fixtures, results, types, lint, unit tests, build | `cd frontend; npm run check` |
| Browser checks with accessibility (axe), against a synthetic fake API | `cd frontend; npm run e2e` |
| Live risk reproduces the calibration run | `.venv\Scripts\python.exe experiments\check_live_risk_parity.py` |
| The live app against the real models | `.venv\Scripts\python.exe experiments\smoke_live_app.py` |

The frontend unit tests cover the analysis views, history, navigation, the colour roles, the first-visit illustration and the generated results. The browser checks cover every area at several widths down to 320px in both themes, keyboard use, reduced motion, dialogs, layout stability and horizontal overflow. GitHub Actions runs the frontend checks on every push to `main` and on pull requests ([`.github/workflows/frontend.yml`](.github/workflows/frontend.yml)).

The experiment runners' `verify` commands recompute the tracked reports and require identical bytes. They need the local run stores and are listed in [`experiments/README.md`](experiments/README.md#verifying-the-tracked-results).

## Repository structure

| Path | Contents |
|---|---|
| `src/secondlook/` | Engine: generation, token statistics, NLI grouping, features, frozen risk and state policy. No web framework. |
| `src/secondlook/app/` | Loopback-only FastAPI layer that serves the API and the built page |
| `frontend/` | React and TypeScript interface, fake API for fixture mode, unit and browser tests |
| `experiments/` | Dataset, training, calibration and final-test runners with byte-identical `verify` commands; the early feasibility probes |
| `data/` | Tracked partition manifests and the frozen combiner, calibrator and state-policy artifacts (no raw data) |
| `docs/` | Specifications, protocols, result reports, figures and the decision log |
| `tests/` | Python tests and small hand-written fixtures |
| `scripts/` | The local launcher |

Not tracked: `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `hf_cache/` (models), `data/raw/` and `data/processed/` (datasets), and `artifacts/` (run stores and local history).

## Limitations

- It measures model uncertainty, not factual truth. A confident, consistent answer can still be wrong.
- It is calibrated and evaluated on TriviaQA only, with one model, prompt and sampling seed. No out-of-distribution result exists, and the risk can degrade on other kinds of question.
- Correctness labels are automatic, with no human label audit, and the model may have seen TriviaQA during pretraining.
- Answers are deliberately concise. The meaning-grouping rule is a provisional baseline.
- It runs locally, one analysis at a time. Saved history is plain text on the computer.

The six permanent limitations shown in the app are in [`docs/UI_BEHAVIOUR.md`](docs/UI_BEHAVIOUR.md#6-permanent-limitations-served-honestylimitations). The limits of the evaluation are in [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md).

## Documentation

| Document | What it covers |
|---|---|
| **Product and interface** | |
| [`PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md) | User-facing behaviour, states, views, limitations and non-goals |
| [`UI_BEHAVIOUR.md`](docs/UI_BEHAVIOUR.md) | Exact wording, state rules, the data each view needs and the product areas |
| [`DESIGN.md`](docs/DESIGN.md) | Visual system: type, colour roles, layout, illustrations and motion |
| [`API_CONTRACT.md`](docs/API_CONTRACT.md) | The local HTTP API |
| [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Component boundaries, data flow and measured memory and latency |
| **Protocols** | |
| [`EXPERIMENT_CONTRACT.md`](docs/EXPERIMENT_CONTRACT.md) | Datasets, partitions, labelling, model fitting and metrics |
| [`CORRECTNESS_POLICY.md`](docs/CORRECTNESS_POLICY.md) | The tri-state automatic correctness labels |
| [`LABEL_AUDIT_PROTOCOL.md`](docs/LABEL_AUDIT_PROTOCOL.md) | The protocol for auditing the pilot's exact-match labels |
| [`COMBINER_PROTOCOL.md`](docs/COMBINER_PROTOCOL.md) | Training-only method selection and its fixed rule |
| [`CALIBRATION_PROTOCOL.md`](docs/CALIBRATION_PROTOCOL.md) | Platt scaling and state thresholds on the calibration partition |
| [`FINAL_TEST_PLAN.md`](docs/FINAL_TEST_PLAN.md), [`FINAL_TEST_EXECUTION.md`](docs/FINAL_TEST_EXECUTION.md) | How the single final-test run was authorised and executed |
| **Results** | |
| [`FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) | The untouched final test, with figures in [`docs/figures/final_test/`](docs/figures/final_test/) |
| [`CALIBRATION_RESULTS.md`](docs/CALIBRATION_RESULTS.md) | Calibrators and the frozen state policy |
| [`COMBINER_SELECTION_RESULTS.md`](docs/COMBINER_SELECTION_RESULTS.md) | Why token-only was selected |
| [`TRAINING_RUN_RESULTS.md`](docs/TRAINING_RUN_RESULTS.md) | The 8,000-question training run |
| [`PILOT_RESULTS.md`](docs/PILOT_RESULTS.md), [`MATCHING_SENSITIVITY.md`](docs/MATCHING_SENSITIVITY.md) | The 500-question pilot and the answer-matching sensitivity analysis |
| **Decisions and experiments** | |
| [`DECISIONS.md`](docs/DECISIONS.md) | Dated decision log, D1–D61 |
| [`experiments/README.md`](experiments/README.md) | Every runner, the tested environment, model download and verification |

**Provenance of the Evidence page.** `frontend/src/results/results.gen.ts` is generated by `npm run results:sync` from `docs/FINAL_TEST_RESULTS.md`, `docs/COMBINER_SELECTION_RESULTS.md`, `docs/CALIBRATION_RESULTS.md` and the three final-test figures, and records each source's SHA-256 hash. `npm run results:check` and the unit tests fail if any source changes, and a unit test checks that the numbers in this README match the generated results.

## Author and license

Shivansh Dubey. Project code and documentation are under the [MIT License](LICENSE). The license does not cover third-party models, datasets or packages; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model weights and raw datasets are not distributed with this repository.
