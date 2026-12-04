# Architecture

> **Provisional.** This document defines conceptual boundaries only. It will be revised after the feasibility spike measures memory, latency and output quality on the target machine. It does not prescribe a folder layout.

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
- The same configuration and inputs should give the same results. Known sources of GPU nondeterminism are documented rather than hidden.

## 5. Cache rules

- **Atomic writes:** write to a temporary file in the same directory, then rename it into place. A crash must never leave a partial record readable as valid.
- **Reject incompatible caches:** a cache entry whose run identity or schema version does not match the requested configuration is rejected with an explicit error. It is never reused silently.
- Caches and generated artifacts are local and git-ignored.

## 6. GPU memory strategy (8 GB VRAM)

- Sequential model loading is one candidate strategy: run generation for a batch of questions, release the language model, then load the NLI model for comparison. Offline runs can stage work this way; live mode may need both models resident or a swap.
- Rough sizing: a 1.5B-parameter model in 16-bit precision needs about 3 GB for weights alone, before activations and KV cache. The NLI model's footprint depends on which model is chosen.
- The feasibility spike must measure real peak VRAM and latency before this strategy is fixed.

## 7. Unresolved decisions

- Primary decoding (deterministic or not), exact generation parameters, and whether token statistics use raw logits or processed logits.
- NLI model choice, input template, entailment decision rule (label argmax vs probability threshold) and clustering algorithm version.
- State thresholds and the method for selecting them.
- Exact storage formats and schema (README candidates: DuckDB, Parquet, JSON/JSONL).
- Deployment target for the public demo.
- Whether live mode keeps both models loaded or swaps them.
