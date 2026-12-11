# Experiments

This folder holds two kinds of script:

- **The frozen runners**, each marked "Not a spike" below: dataset building, the pilot and label audit, training, combiner selection, calibration, the final test and the live-risk parity check. Their aggregate outputs are the tracked reports in `docs/`, and the frontend's Evidence page is generated from those reports (`docs/DECISIONS.md` D48). Each has a `verify` command that requires byte-identical outputs.
- **Three early feasibility probes** (`generation_spike.py`, `generation_perf_probe.py`, `nli_spike.py`) that checked the pipeline fits the target laptop. They back the measurements below and in `docs/ARCHITECTURE.md` §6, and are not production code.

The engine in `src/secondlook/` never imports from this folder.

**The feasibility measurements are not final benchmarks.** Each number below comes from a small number of runs on one machine in one system state. Timings varied by 10–20% between runs of the same configuration.

## Scripts

| Script | Purpose |
|---|---|
| `generation_spike.py` | Loads Qwen offline. Measures load time, RAM/VRAM and greedy generation speed, plus a batched five-sample run. Checks that per-step raw logits and processed scores can be recovered, and measures probability mass on model-vocabulary IDs with no tokenizer entry. |
| `generation_perf_probe.py` | Compares single-sequence generation speed with no returned tensors, `output_scores`, `output_logits` and both. Every run is forced to exactly 64 tokens, and the mode order is interleaved. Also times a five-sequence batch. |
| `nli_spike.py` | Runs question-aware, bidirectional NLI on hand-written answer pairs and on six answers to one question (30 directed pairs). Measures latency, RAM and VRAM for the NLI model alone, then with Qwen resident on the same GPU. The hand-written cases are a smoke test only and do not establish accuracy. |
| `inspect_triviaqa.py` | Not a spike. Pins TriviaQA `unfiltered.nocontext` to a commit, downloads its three Parquet files with hash checks into the git-ignored `data/raw/`, and writes a deterministic inspection report to the git-ignored `artifacts/dataset_inspection/` (`docs/DECISIONS.md` D30). Subcommands `pin`, `download`, `inspect`; it loads no model. It is linted, type-checked and tested like the engine. |
| `build_triviaqa_pilot.py` | Not a spike. Thin command line over `secondlook.datasets.triviaqa` (`docs/DECISIONS.md` D31). `validate-source` checks size, SHA-256 and schema of all three source splits, loads train and validation, and confirms test has no aliases; `build` writes the 500-question pilot to the git-ignored `data/processed/` and its aggregate manifest to `data/manifests/triviaqa_pilot_v1.json`; `verify` regenerates both in memory and requires identical bytes. Local files only; no network, SQL or model. Paths resolve against `--root` (default: the repository). |
| `run_triviaqa_pilot.py` | Not a spike. Runs the pilot evaluation (`docs/DECISIONS.md` D32). `preflight` re-verifies the pilot against its source and reports RAM, VRAM and the model-cache digest; `run` loads both models once, offline, and analyzes, stores, labels and checkpoints each record (resumable; `--limit N` for a smoke run with separate `--analysis-db`/`--evaluation-db`); `report` writes the git-ignored summary and audit queue under `artifacts/evaluation/`, and with `--write-doc` the tracked aggregate-only `docs/PILOT_RESULTS.md`; `verify` re-checks stores, labels and the tracked report in a fresh process. `--help` imports no torch. |
| `audit_triviaqa_labels.py` | Not a spike. Blinded manual audit of the pilot's exact-match labels (`docs/DECISIONS.md` D33, `docs/LABEL_AUDIT_PROTOCOL.md`). `build-selection` re-checks every ledger row against the stored analyses and writes the deterministic 80-item selection to the git-ignored `artifacts/evaluation/`; `start`/`resume` run the interactive review, which shows only the question, primary answer and aliases before a judgement is saved; `status`, `show-current`, `undo-last --yes`, `verify` (fresh rebuild and integrity checks) and `summarize` (counts only, ignored JSON). Loads no model and downloads nothing; only `build-selection` and `verify` open the analysis store, whose module imports torch. |
| `analyze_matching_sensitivity.py` | Not a spike. Development-only matching-rule sensitivity analysis (`docs/DECISIONS.md` D34). `run` checks the pilot, ledger, audit selection, decisions and provenance against their expected IDs and hashes, applies the exact rule and three predeclared whole-token containment candidates to the 500 pilot records and the 80 LLM-assisted audit items, and writes a git-ignored per-record JSON file under `artifacts/evaluation/`; `--write-doc` also writes the tracked aggregate-only `docs/MATCHING_SENSITIVITY.md`; `verify` recomputes and requires both outputs to be byte-identical. The exact matcher stays authoritative and no rule is selected. Loads no model and downloads nothing; `--help` imports no torch, transformers or DuckDB. |
| `apply_correctness_policy.py` | Not a spike. Applies the tri-state correctness policy `exact_with_forward_containment_ambiguity_v1` (`secondlook.correctness`, `docs/DECISIONS.md` D35) to the 500 stored pilot answers without inference. `run` checks the pilot, ledger, audit files and matching-sensitivity artifact against their expected IDs and hashes, requires the label counts to equal those implied by D34, and writes a git-ignored per-record JSON file under `artifacts/evaluation/`; `--write-doc` also writes the tracked aggregate-only `docs/CORRECTNESS_POLICY.md`; `verify` recomputes and requires byte-identical outputs. Neither DuckDB file is written. `--help` imports no torch, transformers or DuckDB. |
| `build_triviaqa_partitions.py` | Not a spike. Builds the frozen `triviaqa_partitions_v1` partitions (`secondlook.datasets.partitions`, `docs/DECISIONS.md` D36) from the verified local source train and validation files and the existing pilot. `build` writes the training, calibration and final-test JSONL files to the git-ignored `data/processed/` and the aggregate-only manifest to `data/manifests/triviaqa_partitions_v1.json`, refusing to replace different outputs without `--rebuild`; `verify` regenerates everything in memory and requires identical bytes; `summarize` prints counts and digests and checks the stored files against the manifest without reading the source. Source test is never read. No network or model; `--help` imports no torch, transformers or DuckDB. |
| `run_triviaqa_training.py` | Not a spike. Runs the frozen `secondlook_experiment_v1` pipeline over the 8,000-record training partition (`secondlook.partition_evaluation`, `docs/DECISIONS.md` D37). `preflight` checks the tracked partition manifest, the training JSONL and pilot prefix, the frozen configuration against live defaults, ignored output paths, stores, lock, CUDA, model cache, disk, RAM and VRAM without loading a model; `run` loads both models once, offline, behind a network-blocking audit hook and a lock file, and analyzes, stores, assesses with the tri-state policy and checkpoints each record (resumable; the first 500 records must reproduce the pilot exactly); `report` writes the git-ignored summary and audit queue under `artifacts/evaluation/`, and with `--write-doc` the tracked aggregate-only `docs/TRAINING_RUN_RESULTS.md`; `verify` re-checks stores, labels, pilot prefix, summary and report in a fresh process. Only the training partition can be opened. `--limit N` with explicit store paths is for smoke runs. `--help` imports no torch, transformers, DuckDB or socket. |
| `select_triviaqa_combiner.py` | Not a spike. Training-only combiner selection under the frozen protocol `triviaqa_combiner_selection_v1` (`secondlook.combiner`, `secondlook.combiner_selection`, `docs/COMBINER_PROTOCOL.md`, `docs/DECISIONS.md` D38). `preflight` checks the pinned scikit-learn stack, the frozen protocol ID, the tracked manifest's training entry and the completed training ledger without fitting; `run` performs deterministic 5 × 5 nested cross-validation of S1, semantic-only, token-only and combined L2 logistic regressions, the paired bootstrap and the predeclared selection rule, and writes ignored per-record outputs under `artifacts/combiner/` and the four tracked frozen-model artifacts under `data/combiners/`, never replacing a different existing file; `report` renders the tracked aggregate-only `docs/COMBINER_SELECTION_RESULTS.md` from the stored summary and artifacts (written with `--write-doc`) and fits nothing; `verify` recomputes in a fresh process and requires byte-identical outputs, including that report. Reads no partition JSONL and has no option for calibration, final test, reserve or source test; fits no Platt scaling or threshold. `--help` imports no scikit-learn, torch, transformers or DuckDB. Run once on the real training ledger (`docs/DECISIONS.md` D39). |
| `run_triviaqa_calibration.py` | Not a spike. Runs the frozen `secondlook_experiment_v1` pipeline over the 4,000-record calibration partition (`docs/CALIBRATION_PROTOCOL.md`, `docs/DECISIONS.md` D40); the only caller the partition loader accepts for calibration. `preflight` checks the tracked manifest, the calibration JSONL, the frozen configuration, ignored outputs, stores, lock, CUDA, model cache, disk, RAM and VRAM without loading a model, and checks the final-test file by size and mtime only; `run` loads both models once, offline, behind a network-blocking audit hook and a lock file, and analyzes, stores, assesses and checkpoints each record (resumable; no pilot prefix); `report` writes the git-ignored summary and audit queue under `artifacts/evaluation/`; `verify` re-checks stores, labels, digests, model cache, network and files opened in a fresh process. Every command appends the files it opened to an ignored access log. No option selects another partition; fits nothing. `--help` imports no torch, transformers, DuckDB, scikit-learn or socket. Run once on the calibration partition (`docs/DECISIONS.md` D41). |
| `calibrate_triviaqa_combiners.py` | Not a spike. Calibration-partition Platt scaling and token-only state thresholds under the frozen protocol `triviaqa_calibration_v1` (`secondlook.calibration`, `secondlook.state_policy`, `docs/CALIBRATION_PROTOCOL.md`, `docs/DECISIONS.md` D40). `preflight` checks packages, the protocol ID, the four D39 combiners, the manifest's calibration entry and the completed calibration ledger without fitting; `run` cross-fits and fits the four calibrators, runs the paired bootstrap and the fixed-sequence threshold rule, and writes ignored per-record outputs under `artifacts/calibration/`, the four tracked calibrators under `data/calibrators/` and the tracked state policy under `data/state_policies/`, never replacing a different existing file; `report` renders the tracked aggregate-only `docs/CALIBRATION_RESULTS.md` (written with `--write-doc`); `verify` recomputes in a fresh process and requires byte-identical outputs. Reads no partition JSONL. `--help` imports no scikit-learn, torch, transformers or DuckDB. Run once on the real calibration ledger (`docs/DECISIONS.md` D41). |
| `run_triviaqa_final_test.py` | Not a spike. The frozen final-test executor `triviaqa_final_test_execution_v1` (`secondlook.final_test`, `secondlook.final_test_report`, `docs/FINAL_TEST_EXECUTION.md`, `docs/DECISIONS.md` D42); the only caller the partition loader accepts for the final test, and only after `secondlook.final_test.authorize` has checked the plan, protocol and executor IDs, the D39 combiners, the D41 calibrators and state policy, package versions, the manifest entry, the ledger, the network guard and the exclusive lock. `preflight` opens the manifest and the nine artifact files only (the final-test file by size and mtime); `run` analyzes, labels and checkpoints each record (resumable, write-once); `report` applies the frozen artifacts and writes the ignored summary, scores and audit queue under `artifacts/final_test/` plus the tracked report and SVG figures, refusing until all 11,313 ordinals are resolved; `verify` recomputes everything in a fresh process and requires byte-identical outputs. The only option is `--root`; fits nothing and selects no threshold. `--help` imports no torch, transformers, DuckDB, scikit-learn or socket. Run once on the final test (`docs/DECISIONS.md` D43). |
| `check_live_risk_parity.py` | Not a spike. Checks that the application's live risk (`secondlook.live_risk`, `docs/DECISIONS.md` D44) reproduces the calibration run (D41): for each of the 4,000 calibration records it scores the stored analysis and compares the logit, Platt probability, dominant-cluster share and state with the stored calibration scores. Opens the two calibration stores read-only and reads only the needed score fields; an audit hook refuses files under `data/raw/`, `data/processed/` and `artifacts/final_test/` and any network access. Hashes its inputs before and after, fits nothing and prints aggregate counts only; exits 0 on parity. Loads no model. |
| `smoke_live_app.py` | Not a spike, and not part of pytest. Opt-in real-model smoke test of the local application (D44–D45): serves the real app with Uvicorn on a free `127.0.0.1` port, waits for the offline model load, analyzes one question written for the smoke test (not a TriviaQA record), checks a concurrent request gets 409, saves, lists, replays and deletes the result in a temporary history database, and checks responses contain no local path, the model-cache listing is unchanged and no network access was attempted. Loads both models onto the GPU. |

The three spike scripts load with `trust_remote_code=False`, `use_kernels=False` and `USE_HUB_KERNELS=NO`, pinned to a revision, with `local_files_only=True` and the Hub set to offline mode. They never download anything. Model files go in the git-ignored `hf_cache/` folder in the repository.

## Tested models

| Model | Revision | dtype |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | bfloat16 |
| `cross-encoder/nli-deberta-v3-small` | `fa2804872c3b4bd748f38c0185cc85775361e735` | float32 (stored dtype) |

The NLI label order is read from the checkpoint's config at runtime: `{0: contradiction, 1: entailment, 2: neutral}`.

## Tested environment

- **Hardware:** NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM, driver 610.91. Windows 11.
- **Python:** 3.11.9 in the project `.venv`.
- **Packages:** torch 2.15.0+cu132, transformers 5.26.0, accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3, huggingface_hub 2.6.0, psutil 7.2.2, numpy 2.4.6.

## Measured results (approximate)

| Measurement | Result |
|---|---|
| Qwen load time | About 6–14 s, depending on cache and system state |
| Single-sequence generation (greedy, batch size 1) | About 9.5–10 tokens/s (about 100–105 ms per token) |
| Collecting raw logits or processed scores | No material slowdown: within run-to-run noise |
| Five batched 64-token sequences | About 5–6 s |
| Qwen VRAM | About 3.0 GiB |
| NLI, 30 directed pairs in one batch | About 43 ms |
| Qwen and NLI resident together | About 3.7 GiB reserved VRAM |

- **System RAM was the tighter resource.** About 2.1–2.5 GB of system RAM was available during the runs, while VRAM stayed well below 8 GB.
- **The 9.5–10 tokens/s rate is not a hardware ceiling.** A five-sequence batch took less time per decoding step than a single sequence did. That points to per-step overhead, which has not been diagnosed or optimised.

## Not committed

Generated artifacts (`artifacts/`) and model caches (`hf_cache/`) are intentionally not committed and are ignored by `.gitignore`. Each script writes its full results as JSON to `artifacts/feasibility/`, or prints them to the console.

## Reproduction

Run all commands from the repository root in PowerShell.

**1. Download the pinned model files once (needs network access):**

```powershell
$env:HF_HOME = "$PWD\hf_cache"; $env:HF_HUB_DISABLE_XET = "1"
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', allow_patterns=['*.json','*.safetensors','merges.txt']); d('cross-encoder/nli-deberta-v3-small', revision='fa2804872c3b4bd748f38c0185cc85775361e735', allow_patterns=['*.json','model.safetensors','spm.model'])"
```

**2. Run the scripts (fully offline):**

```powershell
.venv\Scripts\python.exe experiments\generation_spike.py
.venv\Scripts\python.exe experiments\generation_perf_probe.py
.venv\Scripts\python.exe experiments\nli_spike.py
```

Each script accepts `--help`, which prints its description without loading any model.

## Verifying the tracked results

Each runner's `verify` subcommand recomputes its outputs in a fresh process from the local, git-ignored stores and requires the tracked report, artifacts and figures to be byte-identical. None loads a model, runs inference, fits or selects anything. They need the local stores from the original runs, so they work only on the machine that holds them.

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe experiments\run_triviaqa_training.py verify
.venv\Scripts\python.exe experiments\select_triviaqa_combiner.py verify
.venv\Scripts\python.exe experiments\run_triviaqa_calibration.py verify
.venv\Scripts\python.exe experiments\calibrate_triviaqa_combiners.py verify
.venv\Scripts\python.exe experiments\run_triviaqa_final_test.py verify
.venv\Scripts\python.exe experiments\check_live_risk_parity.py
```

From `frontend/`, `npm run results:check` confirms that the Results page still matches `docs/FINAL_TEST_RESULTS.md`, `docs/COMBINER_SELECTION_RESULTS.md`, `docs/CALIBRATION_RESULTS.md` and the three final-test figures.
