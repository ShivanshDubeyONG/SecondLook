# Decision Log

Each entry records a decision, why it was made, and what follows from it. New entries go at the bottom. Superseded entries stay in place and are marked as superseded by a later entry.

This log was first written on 2026-12-05. Entries marked "established before implementation" were agreed before that date. No earlier date is given for them.

---

### D1 — Honest uncertainty claim (established before implementation)

- **Decision:** SecondLook is positioned as "a confidence signal, not a truth detector". It never claims hallucination detection, fact-checking, truth verification or guaranteed correctness.
- **Reason:** Uncertainty and self-consistency are imperfect proxies for correctness. A model can be confidently and consistently wrong.
- **Consequence:** UI text, documentation and results must show this limitation. Token- and sentence-level indicators are never presented as calibrated correctness probabilities.

### D2 — Initial language model candidate (established before implementation)

- **Decision:** `Qwen2.5-1.5B-Instruct` is the initial candidate model. It is not permanently frozen.
- **Reason:** A small open-weight instruct model that is likely to fit an 8 GB laptop GPU with room for an NLI model.
- **Consequence:** The feasibility spike must confirm memory, latency and answer quality. Any change of model is a new entry here and invalidates cached results for the old model.

### D3 — Two complementary signals (established before implementation)

- **Decision:** Combine token-level uncertainty from the primary answer with semantic disagreement across five samples, measured by question-aware bidirectional NLI clustering.
- **Reason:** Token probabilities capture local generation confidence. Semantic disagreement captures uncertainty about meaning that token-level measures miss when the same answer is phrased in different ways.
- **Consequence:** Evaluation compares token-only, semantic-only and combined methods (`EXPERIMENT_CONTRACT.md` §7).

### D4 — Strict partition separation (established before implementation)

- **Decision:** Separate training, calibration and untouched test partitions. Platt scaling and thresholds are fitted on calibration only. Test is used only for final evaluation.
- **Reason:** Calibration and threshold quality cannot be measured honestly on data used to fit them.
- **Consequence:** Partition manifests are fixed and versioned. Any re-run on test is reported as such.

### D5 — Python 3.11 in a project-local virtual environment (2026-12-05)

- **Decision:** Use Python 3.11 (3.11.9, per-user install) in `.venv`. Global Python installations (3.10, 3.13) and their packages are not used.
- **Reason:** A pinned interpreter isolated from the global CPU-only PyTorch and other global packages.
- **Consequence:** All project commands use `.venv\Scripts\python.exe`.

### D6 — CUDA PyTorch build (2026-12-05)

- **Decision:** `torch==2.15.0+cu132` from the official PyTorch CUDA 13.2 index, installed alone in `.venv`. No CUDA Toolkit is installed.
- **Reason:** Latest stable build on that index. It was verified on the RTX 4060 Laptop GPU (8 GB, compute capability 8.9, driver 610.91): CUDA available, bf16 supported, and a matrix multiplication ran on `cuda:0`.
- **Consequence:** The wheel brings its own CUDA runtime. Future dependency additions must not replace it with a CPU build.

### D7 — No extra MCP servers or tooling initially (2026-12-05)

- **Decision:** No additional MCP servers, agent frameworks or development tooling beyond what the task needs. GitHub CLI is not installed.
- **Reason:** Keep the setup small and reviewable. Git over HTTPS with Git Credential Manager already works.
- **Consequence:** Tooling is added only when a concrete task needs it, and that addition is recorded here.

### D8 — Architecture is provisional (2026-12-05)

- **Decision:** `ARCHITECTURE.md` defines conceptual boundaries only, until a feasibility spike has measured VRAM, latency and output quality.
- **Reason:** Model co-residency, NLI choice and storage design depend on numbers that have not been measured.
- **Consequence:** No detailed folder tree or storage schema is fixed yet. The architecture is revised after the spike. Primary decoding, exact generation parameters, and raw vs processed logits for token statistics also stay provisional until then.

### D9 — Initial feature set (established before implementation)

- **Decision:** Eight features: `mean_nll`, `logprob_p10`, `mean_token_entropy`, `entity_surprisal` (names, numbers, dates), `sample_semantic_entropy`, `dominant_cluster_share`, `cluster_count`, `answer_token_count`. Raw minimum token probability is a baseline/diagnostic only.
- **Reason:** A small, interpretable mix of token-level and semantic signals. Percentile and mean statistics are less dominated by a single token than the raw minimum.
- **Consequence:** The definitions are in `EXPERIMENT_CONTRACT.md` §5. Promoting the minimum probability, or any other change to the set, needs training/calibration evidence and a new entry.

### D10 — Public demo strategy (established before implementation)

- **Decision:** The demo mainly replays pre-computed results from real model runs, with optional slower live analysis. No synthetic or hard-coded results are presented as evaluation evidence. The deployment target is Open.
- **Reason:** Live inference needs a GPU, and replay keeps the demo honest and cheap to host.
- **Consequence:** Replayed results carry their run identity and configuration (`PRODUCT_SPEC.md` §9).

### D11 — Evaluation labelling conventions (established before implementation)

- **Decision:** An incorrect answer is the positive class. `ambiguous` judge labels are excluded from the primary binary metrics and counted separately. The science OOD dataset and containment matching remain Open.
- **Reason:** The system estimates the risk of an incorrect answer. Forcing ambiguous cases into a binary label would distort the metrics.
- **Consequence:** Every evaluation set reports its ambiguous count next to its metrics (`EXPERIMENT_CONTRACT.md` §3, §8).
