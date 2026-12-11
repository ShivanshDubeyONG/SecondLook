# SecondLook

**A local uncertainty signal for language-model answers — not a truth detector.**

SecondLook runs a small language model on your own computer, answers a short factual question, and measures how uncertain the model was about that answer. It does not look anything up, check facts or detect hallucinations, and a consistently confident wrong answer can still get a low-risk result. Nothing leaves the computer.

## Results

The frozen pipeline was run once on an untouched TriviaQA final test of 11,313 questions. All analyses completed. 11,008 answers had a determinate automatic label; 305 ambiguous answers are excluded from the binary metrics. The incorrect prevalence is 0.7198 [0.7116, 0.7279]; incorrect is the positive class.

| Metric (deployed token-only risk) | Final test [95% interval] |
|---|---|
| AUROC | 0.8596 [0.8525, 0.8668] |
| AUPRC (a random ranking would score about the prevalence, 0.7198) | 0.9386 [0.9342, 0.9428] |
| ECE, equal-mass bins | 0.0158 [0.0121, 0.0235] |
| Brier score | 0.1320 [0.1282, 0.1355] |
| Log loss | 0.4087 [0.3985, 0.4187] |

| State | Determinate answers | Labelled incorrect | Observed error |
|---|---|---|---|
| Consistent — lower risk | 1,240 | 227 | 0.1831 |
| Uncertain | 3,328 | 1,849 | 0.5556 |
| High risk — verify | 6,440 | 5,848 | 0.9081 |
| Can't tell | 0 | — | — |

- **The states separate risk clearly:** observed error rises from 18% (Consistent) to 56% (Uncertain) to 91% (High risk). About one in five Consistent answers was still labelled incorrect.
- **Low calibration error in aggregate:** equal-mass ECE of 0.0158 on questions never used for fitting.
- **No peeking:** training (8,000), calibration (4,000) and final test (11,313) are disjoint. The method was chosen on training under a rule fixed in advance: combining token and sample-agreement features gained only +0.00241 on training, below the 0.005 bar, so token-only was deployed. On the final test combined was 0.0030 higher in AUROC; that is reported, not acted on.

These are aggregate results; they say nothing certain about any single answer. Intervals: paired bootstrap (2,000 resamples) for metrics, Clopper–Pearson for states. Full report: `docs/FINAL_TEST_RESULTS.md`.

## How it works

```
question ─► one answer ─► token readings ─┐
        └─► five samples ─► meaning groups ┴─► calibrated risk ─► state
```

1. **Answer:** Qwen2.5-1.5B-Instruct writes one concise answer (greedy decoding).
2. **Token readings:** probability, surprisal, entropy and the top next-token alternatives for every token.
3. **Meaning agreement:** five sampled answers are grouped by meaning with an NLI model (`cross-encoder/nli-deberta-v3-small`).
4. **Risk and state:** a frozen, Platt-calibrated token-only model estimates the risk of an incorrect answer; frozen thresholds and an agreement guard give **Consistent — lower risk**, **Uncertain**, **High risk — verify** or **Can't tell**.

The app has four areas: **Analyze** (ask and read the result, with token and sample evidence on request), **Evidence** (the final-test results above), **Learn** (how it works and how it can mislead) and **History** (saved results, replayed without running the model).

## Quality and tests

| Check | Scope |
|---|---|
| 1,683 Python tests | Engine, API, experiment runners and documentation |
| 277 frontend unit tests | Views, history, navigation, colour roles, illustration, generated results |
| 121 browser checks with axe | Every area at 1440–320px, both themes, keyboard, reduced motion, layout stability, accessibility |
| ruff, mypy (strict), ESLint, TypeScript (strict) | Lint, format and types |
| Byte-identical `verify` runs | Every tracked report, figure and frozen model artifact is recomputed and compared |
| Results sync check | The Evidence page and this README must match the tracked reports |

Counts as of December 2026. Frontend checks run in GitHub Actions on every push.

## Run it

Windows 11, Python 3.11, Node.js 22, an NVIDIA GPU with about 4 GB free VRAM.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt -r requirements-storage.txt
cd frontend; npm ci; cd ..
powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1
```

Then open http://127.0.0.1:8765/. Models load in about a minute. PyTorch and Transformers versions, and the one-time model download, are in `experiments/README.md`. Launcher options: `-Rebuild`, `-Port`, `-ApiOnly`.

Tests: `.venv\Scripts\python.exe -m pytest`, `ruff check .`, `mypy`, and in `frontend/`: `npm run check` and `npm run e2e`.

## Limitations

- Measures model uncertainty, not truth: a confident, consistent answer can still be wrong.
- Calibrated and tested on TriviaQA only, with one model, prompt and seed.
- Correctness labels are automatic, with no human label audit.
- Runs locally, one analysis at a time; saved history is plain text on the computer.

## Repository

`src/secondlook/` engine (no web framework) · `src/secondlook/app/` local API · `frontend/` React interface and tests · `experiments/` frozen runners · `data/` frozen model artifacts and manifests · `docs/` specs, protocols, reports and the decision log (`DECISIONS.md`) · `tests/` Python tests

## License

© 2026 Shivansh Dubey. MIT License (see `LICENSE`); third-party models, datasets and packages are covered in `THIRD_PARTY_NOTICES.md`. Model weights and raw datasets are not included.
