# SecondLook

**A local uncertainty signal for short language-model answers — not a truth detector.**

SecondLook asks a small local language model a short factual question, then measures how uncertain the model was about its own answer and turns that into a calibrated risk estimate and a plain answer state. It does not look anything up, check facts or detect hallucinations. A model that is consistently and confidently wrong can still get a low-risk result.

## What the user does

1. Types a short factual question.
2. Presses **Analyze**. The local model (Qwen2.5-1.5B-Instruct) writes a concise answer; nothing leaves the computer.
3. Reads the answer, its state (**Consistent — lower risk**, **Uncertain**, **High risk — verify** or **Can't tell**), the estimated risk of an incorrect answer and a short explanation.
4. Optionally opens the evidence: **Token uncertainty**, **Five sampled answers** and **Technical details**.

The app also has **Results** (the frozen evaluation), **How it works** and a **Failure lab** describing how the signal can mislead.

## What SecondLook measures

- **Token uncertainty** of the answer: how likely each chosen token was, its surprisal, and the entropy of the full next-token distribution, with the top next-token alternatives.
- **Sampled-answer disagreement**: the model answers five more times with sampling; a language-inference model (`cross-encoder/nli-deberta-v3-small`) groups the answers by meaning.
- **Calibrated risk**: a frozen token-only logistic model, fitted on training questions and Platt-calibrated on separate questions, estimates how often answers like this one were labelled incorrect.
- **State**: frozen thresholds on that risk, plus an agreement guard (all five samples in one meaning group) for the lower-risk state.

Token colouring is a local uncertainty indicator, not a calibrated correctness probability, and agreement among samples is not proof of truth.

## Main final-test result

The frozen pipeline was run once on an untouched TriviaQA final test of 11,313 questions (all analyses complete; 11,008 with a determinate automatic label, 305 ambiguous excluded; incorrect prevalence 0.7198 [0.7116, 0.7279]). The deployed token-only risk had:

| Metric | Value [95% interval] |
|---|---|
| AUROC (incorrect = positive class) | 0.8596 [0.8525, 0.8668] |
| AUPRC | 0.9386 [0.9342, 0.9428] |
| Brier score | 0.1320 [0.1282, 0.1355] |
| Log loss | 0.4087 [0.3985, 0.4187] |
| ECE, equal-mass bins | 0.0158 [0.0121, 0.0235] |

Paired bootstrap intervals, 2,000 resamples. These are aggregate, in-distribution results; they say nothing certain about any individual answer. Full report: [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) (decision D43).

## State performance (final test)

| State | Records | Labelled correct | Labelled incorrect | Ambiguous | Observed error (determinate) | Group promise |
|---|---|---|---|---|---|---|
| Consistent — lower risk | 1,249 | 1,013 | 227 | 9 | 0.1831 (227 of 1,240) | upper bound 0.2057 ≤ 0.25: met |
| Uncertain | 3,414 | 1,479 | 1,849 | 86 | 0.5556 (1,849 of 3,328) | none |
| High risk — verify | 6,650 | 592 | 5,848 | 210 | 0.9081 (5,848 of 6,440) | lower bound 0.9008 ≥ 0.90: met narrowly |
| Can't tell | 0 | — | — | — | — | none |

One-sided Clopper–Pearson bounds (alpha 0.025), fixed on the calibration partition before the test. About one in five Consistent answers was still labelled incorrect.

## Why token-only was selected

Four candidate combiners — best single feature, semantic-only, token-only and combined — were compared on the training partition only, before calibration or test, under a predeclared rule: a more complex method is used only if it improves AUROC by at least 0.005 over every simpler one, with a paired interval above zero and no worse log loss. Combined beat token-only by only +0.00241 on training, so **token-only** was selected ([`docs/COMBINER_SELECTION_RESULTS.md`](docs/COMBINER_SELECTION_RESULTS.md), D39). On the final test combined was 0.0030 higher in AUROC; that is reported, not acted on, and the deployment was not changed after seeing it. Sample agreement still gates the Consistent state and stays visible as evidence.

## Architecture

```
browser ── http://127.0.0.1:8765 ──► FastAPI app (secondlook.app, loopback only)
                                       ├─ /           built React frontend (same origin)
                                       └─ /v1/*       JSON API
                                             └─► engine (secondlook.*, no web framework)
                                                   Qwen2.5-1.5B-Instruct: answer + 5 samples
                                                   NLI DeBERTa-v3-small: meaning groups
                                                   frozen token-only combiner + Platt calibrator + thresholds
                                                   optional local history (DuckDB)
```

- **Engine** (`src/secondlook/`): generation, token statistics, NLI grouping, features, frozen risk. It never imports a web framework.
- **API** (`src/secondlook/app/`): thin FastAPI layer, loopback only, host-checked, strict CSP and no CORS ([`docs/API_CONTRACT.md`](docs/API_CONTRACT.md)).
- **Frontend** (`frontend/`): React 19 + TypeScript + Vite, no external assets. The Results page is generated from the tracked reports and checked against them.
- **Evaluation** (`experiments/`): the frozen training, calibration and final-test runners with byte-identical verifiers.

## Local quickstart (Windows)

Requirements: Python 3.11 in a project `.venv`, Node.js 22, an NVIDIA GPU with about 4 GB free VRAM, and the two pinned models in the local `hf_cache/` (one-time download: [`experiments/README.md`](experiments/README.md#reproduction)). The application never downloads anything.

```
cd frontend
npm ci
cd ..
powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1
```

Open http://127.0.0.1:8765/. The launcher builds the frontend if needed (it never installs packages) and starts the server; the models take about a minute to load. Press Ctrl+C to stop. Without a frontend build the server still answers the API and `/` explains how to build the page.

Python dependency note: the application, storage and analysis layers are pinned in `requirements-app.txt`, `requirements-storage.txt`, `requirements-analysis.txt` and `requirements-app-test.txt`. The PyTorch, Transformers and tooling versions used are recorded in [`experiments/README.md`](experiments/README.md#tested-environment) but are not yet in a manifest; a complete dependency manifest is a planned follow-up.

## Development commands

| Purpose | Command |
|---|---|
| Python tests | `.venv\Scripts\python.exe -m pytest` |
| Lint and format | `.venv\Scripts\python.exe -m ruff check .` and `ruff format --check .` |
| Type check (strict) | `.venv\Scripts\python.exe -m mypy` |
| API only, directly | `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m secondlook.app` |
| Frontend with synthetic fixtures (no model) | `cd frontend; npm run dev` → http://127.0.0.1:5173/ |
| Frontend against the real backend | start the backend, then `cd frontend; npm run dev:real` |
| All frontend checks | `cd frontend; npm run check` |

Fixture mode uses an invented, clearly labelled fake API and runs no model; its scenario selector never ships in a production build.

## Experiments and reproducibility

- [`docs/EXPERIMENT_CONTRACT.md`](docs/EXPERIMENT_CONTRACT.md): datasets, partitions, labelling, features.
- [`docs/COMBINER_PROTOCOL.md`](docs/COMBINER_PROTOCOL.md) and [`docs/COMBINER_SELECTION_RESULTS.md`](docs/COMBINER_SELECTION_RESULTS.md): training-only model selection.
- [`docs/CALIBRATION_PROTOCOL.md`](docs/CALIBRATION_PROTOCOL.md) and [`docs/CALIBRATION_RESULTS.md`](docs/CALIBRATION_RESULTS.md): Platt calibration and state thresholds.
- [`docs/FINAL_TEST_PLAN.md`](docs/FINAL_TEST_PLAN.md), [`docs/FINAL_TEST_EXECUTION.md`](docs/FINAL_TEST_EXECUTION.md) and [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md): the single final-test run.
- [`docs/DECISIONS.md`](docs/DECISIONS.md): dated decision log (D1–D48).
- [`experiments/README.md`](experiments/README.md): every runner and its `verify` command.

Training (8,000 questions), calibration (4,000) and the final test (11,313) are disjoint TriviaQA partitions. Nothing was fitted, tuned or selected on the final test, and it has been run once.

## Limitations

- Measures model uncertainty, not factual truth; a confident, consistent answer can still be wrong.
- Calibrated and evaluated on TriviaQA only, with one model, prompt and seed. No out-of-distribution evaluation exists yet; risk can degrade on medical, legal, niche or other kinds of question.
- Correctness labels are automatic (exact alias matching, with forward containment marked ambiguous); there is no human label audit.
- The model may have seen TriviaQA during pretraining.
- Answers are deliberately concise; paragraph answers are not supported by the current calibration.
- The meaning-grouping rule is a provisional, unvalidated baseline.
- Local only: one analysis at a time; saved history is plain text on this computer.

## Repository map

| Path | Contents |
|---|---|
| `src/secondlook/` | Engine: generation, token statistics, NLI, features, combiner, calibration, state policy, live risk |
| `src/secondlook/app/` | Local FastAPI application and same-origin frontend serving |
| `frontend/` | React/TypeScript frontend, fake API for fixture mode, tests |
| `experiments/` | Dataset, training, calibration and final-test runners and verifiers; feasibility spikes |
| `data/` | Tracked manifests and frozen combiner, calibrator and state-policy artifacts (no raw data) |
| `docs/` | Specifications, protocols, result reports, figures and the decision log |
| `tests/` | Python tests and small hand-written fixtures |
| `scripts/start_secondlook.ps1` | Local launcher |

## License and third-party terms

Project code and documentation: [MIT License](LICENSE). The license does not cover third-party models, datasets or packages; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model weights and raw datasets are not distributed by this repository.

Screenshots are deferred to the later visual-design pass.
