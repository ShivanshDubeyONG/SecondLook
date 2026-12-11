# CLAUDE.md

Persistent instructions for working in this repository. Specifications live in `docs/`; do not duplicate them here.

## What SecondLook is

SecondLook exposes an **uncertainty signal for language-model answers, not a truth detector**.

- Never describe it as detecting hallucinations, fact-checking, verifying truth or guaranteeing correctness — in code, comments, UI text, docs or commit messages.
- A consistently confident wrong answer can look low-risk. Consistency is not truth.
- Token-level or sentence-level indicators are not calibrated correctness probabilities. Do not claim sentence-level calibration without sentence-level labels. Token or sentence colouring is labelled exactly: "Local uncertainty indicator—not a calibrated sentence correctness probability."
- Say "next-token alternatives", never "alternative facts".

## Reference documents

- `docs/PRODUCT_SPEC.md` — user-facing behaviour, states, views, limitations, non-goals.
- `docs/EXPERIMENT_CONTRACT.md` — datasets, partitions, labelling, model fitting, metrics.
- `docs/ARCHITECTURE.md` — component boundaries and data flow (provisional).
- `docs/DECISIONS.md` — dated decision log. Add an entry when a decision is made; do not rewrite past entries.

Read the relevant document before changing behaviour it governs. If a change conflicts with a document, stop and ask instead of silently diverging.

## Scope

Out of scope unless the user explicitly changes it: RAG, vector databases, retrieval benchmarking, fine-tuning, agents, unrelated product features.

## Engineering rules

- The core Python engine must not import FastAPI or any web framework. The API is a thin layer over the engine.
- Inspect existing code before changing structure. Do not introduce a folder layout, framework or abstraction the task does not need.
- Work in small, testable, reviewable tasks.
- Before declaring a task complete, run the relevant tests, lint and type checks that exist in the repository and report their real output. If none exist yet for the touched code, say so.
- Keep configuration deterministic: seeds, decoding parameters, model revisions and prompt templates come from config, not hard-coded literals scattered through code.

## Evaluation integrity

- Never invent, simulate, estimate or hard-code metrics, benchmark results, plots or failure examples. Every reported number must come from a real, reproducible run.
- Preserve the training / calibration / untouched-test separation defined in `docs/EXPERIMENT_CONTRACT.md`. Never fit, tune, select thresholds or choose features using the test partition.
- Placeholder or synthetic data is allowed only in tests and must be clearly marked as such; it must never feed reported results.

## Repository hygiene

- Never commit secrets, credentials, `.env` files, datasets, model weights, caches or generated artifacts. Check `git status` before proposing a commit.
- Small hand-written fixtures under `tests/fixtures/` may be committed.
- Commits must be authored only by the repository owner. Never add `Co-authored-by`, `Generated-by`, Claude or AI attribution trailers to commit messages or pull request descriptions.

## Actions that need explicit approval

Ask first, every time, before:

- adding, removing or upgrading dependencies (including anything in `.venv`);
- downloading models or datasets;
- commits, pushes, branch deletion, pull requests;
- deployments;
- expensive runs (full dataset generation, large evaluation sweeps, long GPU jobs).

Never run destructive Git operations (`reset --hard`, force push, history rewriting, `clean -f`, discarding uncommitted work).

## Environment

- Windows 11, Python 3.11 in a project-local `.venv`. Do not use global Python installations or their packages.
- GPU: NVIDIA RTX 4060 Laptop, 8 GB VRAM. Treat VRAM as a hard constraint.
- Call the interpreter directly; do not rely on shell activation or execution-policy changes:

```powershell
.venv\Scripts\python.exe -m pip list
```

## Commands

Only commands that work today are listed here. Add test, lint, type-check and run commands when they actually exist; do not document planned commands.

| Purpose | Command |
|---|---|
| Project interpreter | `.venv\Scripts\python.exe` |
| Installed packages | `.venv\Scripts\python.exe -m pip list` |
| Dependency consistency | `.venv\Scripts\python.exe -m pip check` |
| Tests | `.venv\Scripts\python.exe -m pytest` |
| Lint | `.venv\Scripts\python.exe -m ruff check .` |
| Format check | `.venv\Scripts\python.exe -m ruff format --check .` |
| Type check | `.venv\Scripts\python.exe -m mypy` |
| Start the local application (builds the page if missing, serves it and the API at http://127.0.0.1:8765/, loads models) | `powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1` |
| Run the local API directly (loopback only, loads models; needs `src` on `PYTHONPATH`) | `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m secondlook.app` |
| Frontend checks (in `frontend/`) | `npm run check` |
| Build / view the synthetic interface preview, no model or backend (in `frontend/`) | `npm run build:demo` / `npm run preview:demo` |
| Regenerate / check the Results page data from the tracked reports (in `frontend/`) | `npm run results:sync` / `npm run results:check` |
| Live-risk parity with the calibration run | `.venv\Scripts\python.exe experiments\check_live_risk_parity.py` |
| Real-model application smoke test (loads models) | `.venv\Scripts\python.exe experiments\smoke_live_app.py` |
