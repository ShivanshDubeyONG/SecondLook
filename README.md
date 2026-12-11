# SecondLook

SecondLook is a local uncertainty signal for language-model answers. It is not a truth detector.

<img width="1692" height="977" alt="image" src="https://github.com/user-attachments/assets/c179a784-ae19-4a37-b0c2-e663a87d0d01" />


You type a short factual question. A small language model running on your own computer answers it, and SecondLook measures how uncertain the model was about that answer. The result is one of four states, an estimated risk that the answer is incorrect, and the evidence behind it. Nothing leaves your computer.

SecondLook does not look anything up, check facts or detect hallucinations. A model that is consistently and confidently wrong can still get a low-risk result.

<img width="1676" height="977" alt="image" src="https://github.com/user-attachments/assets/4390c3fd-091b-42e9-8aba-b35e2f73cc32" />


## Results

The frozen pipeline was run once on an untouched TriviaQA final test of 11,313 questions. All analyses completed. 11,008 answers had a determinate automatic label; 305 ambiguous answers are excluded from the binary metrics. The incorrect prevalence is 0.7198 [0.7116, 0.7279]; incorrect is the positive class.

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

<img width="1250" height="978" alt="image" src="https://github.com/user-attachments/assets/7b11b036-1305-4bf8-adf7-a1147782f3f5" />


What this shows:

- The states separate risk clearly. Observed error rises from 18% for Consistent answers to 56% for Uncertain and 91% for High risk. About one in five Consistent answers was still labelled incorrect, so Consistent never means correct.
- The risk estimate has low calibration error in aggregate (equal-mass ECE 0.0158) on questions that were never used for fitting.
- The final test stayed untouched. Training (8,000 questions), calibration (4,000) and the final test (11,313) are disjoint TriviaQA partitions, and nothing was fitted, tuned or selected on the final test.

The method was chosen on the training partition under a rule fixed in advance: a more complex model would be used only if it improved AUROC by at least 0.005. Combining token and sample-agreement features gained only +0.00241 on training, so the simpler token-only model was deployed. On the final test combined was 0.0030 higher in AUROC; that is reported, not acted on, and the deployed method was not changed after the results were seen.

These are aggregate results. They say nothing certain about any single answer. Intervals are paired bootstrap intervals (2,000 resamples) for the metrics and Clopper–Pearson intervals for the states. The full report is in docs/FINAL_TEST_RESULTS.md.

<img width="1395" height="882" alt="image" src="https://github.com/user-attachments/assets/a15bb6ed-a182-4fca-9236-98b10a07264e" />


## How it works

1. Qwen2.5-1.5B-Instruct writes one concise answer with greedy decoding.
2. For every generated token, SecondLook records the probability of the chosen token, its surprisal, the entropy of the next-token distribution and the top next-token alternatives.
3. The model answers five more times with sampling, and an NLI model (cross-encoder/nli-deberta-v3-small) groups the sampled answers by meaning.
4. A frozen token-only logistic model, Platt-calibrated on separate questions, estimates the risk of an incorrect answer.
5. Frozen thresholds turn that risk into a state. Consistent also requires all five samples to agree in meaning; otherwise the answer is Uncertain or High risk. Can't tell is shown when the pipeline cannot assess an answer.

Token colouring is a local uncertainty indicator, not a calibrated correctness probability, and agreement among samples is not proof of truth.

<img width="1481" height="797" alt="image" src="https://github.com/user-attachments/assets/0e5f9926-7e01-42c0-af59-b046f0076d51" />


## The app

- Analyze: ask a question and read the answer, its state, the estimated risk and a short explanation. Token uncertainty, the five sampled answers and technical details open on request.
- Evidence: the final-test results above, with the selective-risk and reliability figures.
- Learn: how the signal works, and the known ways it can mislead.
- History: results you chose to save, replayed without running the model.

The interface works in light and dark themes, with the keyboard and with reduced motion, and the app's limitations are one click away on every page.

## Interface preview

A browser-only preview of the interface runs without the model or the backend, so it can be hosted for free. Every question in it returns a prepared synthetic example: nothing it shows is model output, and a bar at the top of every page says so. The same bar switches between example states, such as Consistent, Uncertain, High risk, Can't tell, models loading and an unreachable backend; `?state=high-risk` in the address opens one directly. The Evidence and Learn pages are the same as in the app, with the real final-test results.

To build and view it locally:

```powershell
cd frontend
npm ci
npm run build:demo
npm run preview:demo
```

Then open http://127.0.0.1:4173/. The build is written to frontend/dist-demo.

To host it on Render, create a Blueprint from this repository (render.yaml describes a free static site), or create a Static Site by hand with the build command `cd frontend && npm ci && npm run build:demo` and the publish directory `frontend/dist-demo`. Only the preview can be hosted this way: the app itself needs a GPU and the local models, and serves only on 127.0.0.1.

## Testing and verification

- 1,683 Python tests cover the engine, the API, the experiment runners and the documentation.
- 300 frontend unit tests cover the views, history, navigation, colours, the illustration, the generated results and the interface preview.
- 122 browser checks, with axe accessibility scans, cover every area from 1440px down to 320px wide, in both themes, by keyboard and with reduced motion.
- Lint and strict type checks run on both the Python and the TypeScript code.
- Every experiment runner has a verify command that recomputes its report, figures and frozen model files and requires them to be byte-identical.
- The Evidence page and the numbers in this README are generated from, or checked against, the tracked reports.

Counts are as of December 2026. The frontend checks run in GitHub Actions on every push.

<img width="621" height="767" alt="image" src="https://github.com/user-attachments/assets/9ff64786-67d3-4ee6-8be5-0d91a7f31bc6" />


## Running it

You need Windows 11, Python 3.11, Node.js 22 and an NVIDIA GPU with about 4 GB of free VRAM.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt -r requirements-storage.txt
cd frontend
npm ci
cd ..
powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1
```

Then open http://127.0.0.1:8765/. The models take about a minute to load. Add -Rebuild to the last command after changing the frontend.

PyTorch and Transformers are installed separately. Their tested versions and the one-time model download are described in experiments/README.md. The app itself never downloads anything.

<img width="843" height="976" alt="image" src="https://github.com/user-attachments/assets/7a2e9ad3-7e0c-452d-bff2-33693e2d6742" />


To run the tests:

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy
cd frontend
npm run check
npm run e2e
```

## Limitations

- It measures model uncertainty, not truth. A confident, consistent answer can still be wrong.
- It was calibrated and tested on TriviaQA only, with one model, one prompt and one sampling seed. It may behave differently on other kinds of question.
- Correctness labels are automatic, with no human label audit, and the model may have seen TriviaQA during pretraining.
- It runs locally, one analysis at a time. Saved history is stored as plain text on the computer.

<img width="902" height="976" alt="image" src="https://github.com/user-attachments/assets/84904c75-645e-45ac-9669-80fdd11df3fd" />

## Repository

- src/secondlook: the engine, with no web framework
- src/secondlook/app: the local API that serves the app
- frontend: the React interface and its tests
- experiments: the dataset, training, calibration and final-test runners
- data: the frozen model files and partition manifests
- docs: the specifications, protocols, result reports and decision log
- tests: the Python tests

## License

Copyright 2026 Shivansh Dubey. Released under the MIT License (see LICENSE). Third-party models, datasets and packages keep their own licenses (see THIRD_PARTY_NOTICES.md). Model weights and raw datasets are not included.
