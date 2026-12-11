# Architecture

> **Provisional.** This document defines conceptual boundaries only. §6 was revised on 2026-12-05 with memory and latency measured in the feasibility spikes on the target machine. Output quality has not yet been evaluated. It does not prescribe a folder layout.

## 1. Principles

- **Engine first.** The core engine is a Python library that runs without FastAPI. The CLI and the API both call it; neither contains model or evaluation logic.
- **One process at first.** No microservices, queues or separate model servers.
- **Deterministic and reproducible.** Every output is tied to a run identity derived from its full configuration.
- **Fail closed.** Errors become an explicit failure result (shown as "Can't tell"), never a silent default.

## 2. Components

| Component | Responsibility | Must not |
|---|---|---|
| Generation | Load the language model; produce the primary answer and five samples with recorded decoding settings and seeds; expose per-step logits for the primary answer. | Compute labels or risk. |
| Token uncertainty | Turn per-step logits into probability, log probability, surprisal, full-distribution entropy, top-k next-token alternatives and character offsets, using the single definition in `PRODUCT_SPEC.md` §4. | Present values as correctness probabilities; use a different definition from the one cached or evaluated. |
| Semantic comparison / clustering | Run question-aware bidirectional NLI; store every directed pair; produce deterministic clusters (`EXPERIMENT_CONTRACT.md` §4). | Use gold answers. |
| Feature extraction | Build the documented feature vector from token and semantic outputs. | Use gold answers or partition information. |
| Correctness labelling | Alias-aware normalized matching; optional cached judge. Offline evaluation only. | Run during live question answering; receive uncertainty signals. |
| Calibration | Fit the combiner on training data and Platt scaling on calibration data; store the fitted parameters as versioned artifacts. | Touch the test partition. |
| Evaluation | Compute metrics, bootstrap CIs, reliability and selective-accuracy data from stored predictions and labels. | Produce numbers without a source run. |
| Storage / cache | Store generations, NLI results, features, labels, fitted models and evaluation outputs, keyed by run identity. | Overwrite or mix incompatible results. |
| CLI | Entry points for generation, labelling, fitting and evaluation runs. | Contain engine logic. |
| API | Thin FastAPI layer that serves engine results and stored evaluation outputs to the frontend. | Contain engine logic; be imported by the engine. |
| Frontend | React/TypeScript views described in `PRODUCT_SPEC.md`. | Compute or alter metrics. |

## 3. Conceptual data flow

**Implemented live analysis** (`secondlook.analysis`, `DECISIONS.md` D26). Each stage runs once, in order; a failure stops the flow and returns `cant_tell` with a reason code:

```
question
  -> validate question                                        (invalid_question)
  -> greedy primary answer + token statistics + token features (primary_generation_failed,
                                                                 empty_primary_answer)
  -> 5 samples, same prompt, isolated seed                    (sampling_failed,
                                                                 wrong_sample_count, empty_sample)
  -> NLI answers: primary, sample-0 ... sample-4
  -> 30 directed NLI scores                                   (nli_scoring_failed)
  -> clustering + semantic features, samples only             (clustering_failed)
  -> cross-stage consistency checks                           (incompatible_component_output)
  -> CompleteAnalysis (status "complete") with deterministic analysis_id and timings

optional, called explicitly by the caller:
  result -> AnalysisStore.save -> DuckDB row (canonical JSON + query columns)   (D28)
```

`complete` means the pipeline ran and its outputs are consistent; it does not mean the answer is correct. `cant_tell` here is an operational state, not a risk category. Persisted results are not calibrated, and agreement between stored samples is not factual correctness. The canonical JSON in each row is authoritative; the other columns are query aids. The analyzer never looks up stored results: automatic cache reuse is not implemented. The combiners are frozen (D39). Platt scaling, the state policy and the final-test plan are implemented and frozen (D40). The calibrators and thresholds were fitted on the calibration partition (D41). Live risk and states are computed by the local application (below), which also serves the frontend (D47–D48).

**Implemented local application** (`secondlook.app`, `secondlook.live_risk`, `DECISIONS.md` D44–D45, `API_CONTRACT.md`):

```
startup (background thread, after the server is listening; /v1/ready reports loading)
  -> load frozen risk artifacts: SHA-256 of each file, strict loaders, protocol and run links
                                                              (risk_artifacts_invalid)
  -> check the live analysis config against the frozen experiment config
                                                              (frozen_config_mismatch)
  -> check both models are in the local cache, load offline   (models_not_cached,
                                                                 model_load_failed)

POST /v1/analyze (one at a time: a second request gets 409 analyzer_busy)
  -> validate question (length, control characters)          (422 codes)
  -> SecondLookAnalyzer.analyze(question).to_dict()           (engine, unchanged)
  -> live_risk.score_analysis: token-only features in frozen order, combiner logit checked
     against an independent fsum logit, Platt probability, frozen thresholds, agreement guard
                                                              (risk_failure -> Can't tell)
  -> build the curated, versioned AppResult (never the raw engine dict)
  -> optional save to the separate application history DuckDB (artifacts/app/)
  -> JSON response
```

**Implemented frontend and same-origin serving** (`frontend/`, `DECISIONS.md` D46–D48, `API_CONTRACT.md` §10):

```
browser -> http://127.0.0.1:8765/
  /v1/*        -> the API above (never served from disk; unknown routes are JSON 404s)
  / and files  -> FrontendFiles (ASGI layer outside /v1): frontend/dist, GET/HEAD only,
                  listed file types, no fallback, same security headers and CSP
                  no build -> API-only mode, / answers 404 frontend_not_built

frontend build (npm run build)
  React + TypeScript; areas Analyze, Results, How it works, Failure lab
  Results data <- scripts/sync-results.mjs <- tracked docs/*RESULTS.md and final-test SVGs
               (checked by npm run results:check and tests; nothing recomputed)
```

`scripts/start_secondlook.ps1` builds the frontend when needed and starts the server. The frontend computes no metric; it shows served values and the generated report data.

The engine never imports `secondlook.app`, FastAPI or Pydantic. `secondlook.live_risk` imports neither torch nor a web framework. The application never opens experiment databases, partition files or labels.

Conceptual flow (provisional):

```
Live (per question):
  question
    -> generation (primary + 5 samples)
    -> token uncertainty (primary)
    -> semantic comparison / clustering (samples, primary)
    -> feature extraction
    -> fitted combiner + Platt scaling (loaded artifacts)
    -> risk + state
    -> API -> frontend

Offline (per dataset partition):
  partition manifest
    -> same pipeline as live, cached per question
    -> correctness labelling (gold aliases, optional judge)
    -> fit combiner (training) -> fit Platt (calibration) -> thresholds (calibration)
    -> evaluation (test, OOD) -> stored results -> evaluation/failure views
```

## 4. Configuration and run identity

- A run is defined by a configuration that includes:
  - model IDs and revisions;
  - prompt template version;
  - decoding parameters and seeds;
  - NLI model and decision rule;
  - dataset IDs, revisions and the partition manifest hash;
  - feature set version;
  - code version (Git commit);
  - key library versions.
- The **run identity** is a hash of the canonical, serialized configuration. Results carry their run identity and a schema version.
- **Implemented for live analysis** (`DECISIONS.md` D27): the `analysis_id` is the SHA-256 of canonical JSON of the result schema version, the manual `analysis_pipeline_version`, the question, the prompt record, the full analysis configuration and the execution fingerprint (Python, OS, torch, transformers, tokenizers, CUDA runtime, devices and GPUs). The manual pipeline version stands in for the code version; the Git commit is not used. Dataset, partition and feature-set identity will be added for offline runs.
- The same configuration and inputs should give the same results. Known sources of GPU nondeterminism are documented rather than hidden.

## 5. Cache rules

- **Atomic writes:** write to a temporary file in the same directory, then rename it into place. A crash must never leave a partial record readable as valid. In the DuckDB result store (`DECISIONS.md` D28) the same guarantee comes from transactions: schema creation and each save commit fully or roll back.
- **Never overwrite:** a stored result is returned unchanged when an identical one (ignoring timing fields) is saved again; different content under the same identity is an error.
- **Reject incompatible caches:** a cache entry whose run identity or schema version does not match the requested configuration is rejected with an explicit error. It is never reused silently.
- Caches and generated artifacts are local and git-ignored.

## 6. GPU and memory strategy (8 GB VRAM)

Measured in the feasibility spikes (`experiments/README.md`, `DECISIONS.md` D12–D15). These are feasibility measurements, not final benchmarks.

- **Both models may stay resident.** Qwen2.5-1.5B-Instruct (bf16) and `cross-encoder/nli-deberta-v3-small` (fp32) together reserved about 3.7 GiB on `cuda:0`. No load/unload swapping is needed for live or offline runs.
- **Directed NLI pairs are evaluated as one batch.** The 30 directed pairs for six answers ran in about 43 ms as one batch. Batched and one-at-a-time probabilities matched to within 4e-6.
- **Raw logits are kept only as long as needed.** Generation requests `output_logits` and holds the raw per-step logits only until the derived token statistics (probability, log probability, surprisal, entropy, top-k next-token alternatives) are computed, then releases them.
- **Full-vocabulary tensors are not cached.** The cache stores only derived per-token statistics and the top-k alternatives.
- **The live application keeps both models resident.** It runs one analysis at a time under a lock, so peak memory is that of one analysis (measured by `experiments/smoke_live_app.py`, D45).
- **System RAM needs monitoring.** System RAM, not VRAM, was the tighter resource: about 2.1–2.5 GB stayed available during the spikes. Long runs should record process and system RAM.

## 7. Unresolved decisions

Resolved since this list was written: the generation, sampling and NLI settings, the NLI model and the clustering rule are frozen for the v1 experiment as `secondlook_experiment_v1` (D36); offline datasets, labels and evaluation outputs are stored as JSONL and DuckDB (D36–D43); fitted models are versioned JSON artifacts (D39, D41); the application is local-only on loopback (D44). Frozen is not validated: the clustering rule and entailment threshold are still unvalidated baselines.

Still open:

- Exact primary generation defaults (maximum new tokens, number of next-token alternatives) and sampling parameters; greedy primary decoding (`DECISIONS.md` D19) and the prompt `concise_short_answer_v1` (D25) are decided.
- Final entropy and vocabulary policy for token statistics (`DECISIONS.md` D14).
- Final NLI model choice (`DECISIONS.md` D15 names only the initial candidate) and entailment decision rule (label argmax vs probability threshold). The input template is fixed (`DECISIONS.md` D23).
- Clustering algorithm and entailment threshold. Neither has been validated (`DECISIONS.md` D17).
- Storage formats for offline datasets, labels, fitted models and evaluation outputs. Live analysis results are stored in DuckDB (`DECISIONS.md` D28).
- Automatic cache reuse of stored analysis results, and a policy for replacing a stored transient `cant_tell`.
- Deployment target for the public replay demo. The synthetic interface preview is a static site (`DECISIONS.md` D63).
