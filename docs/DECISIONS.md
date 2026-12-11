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

### D12 — Qwen generation is feasible at a measured ~9.5–10 tokens/s (2026-12-05)

- **Decision:** Keep `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, bf16, `cuda:0`) as the generation model. Record about 9.5–10 tokens/s (about 100–105 ms per token) as the honest measured single-sequence speed.
- **Reason:** In the feasibility spikes (`experiments/README.md`), the model loaded offline in about 6–14 s, used about 3.0 GiB VRAM, generated at 9.5–10 tokens/s with batch size 1, and produced five batched 64-token sequences in about 5–6 s. These are feasibility measurements from a few runs, not final benchmarks. A five-sequence batch took less time per step than a single sequence, so the single-sequence rate reflects undiagnosed per-step overhead, not a hardware limit.
- **Consequence:** Latency estimates and the live demo use the measured speed, not a theoretical one. Speed optimisation is deferred and needs its own measurement and entry.

### D13 — Raw logits are the minimum required generation output (2026-12-05)

- **Decision:** Token statistics are computed from raw logits (`output_logits=True`). `output_scores` is not required.
- **Reason:** `output_scores` returns logits after the generation processors have changed them. For example, `min_new_tokens` suppresses EOS in the processed scores. Requesting scores, logits or both caused no material slowdown: the medians stayed within run-to-run noise.
- **Consequence:** Resolves the "raw vs processed logits" item left provisional in D8 and `PRODUCT_SPEC.md` §4. Raw logits are held only until derived statistics are computed, and full-vocabulary tensors are not cached (`ARCHITECTURE.md` §6).

### D14 — Full model-vocabulary entropy is the likely definition; final policy pending (2026-12-05)

- **Decision:** Entropy over the full model vocabulary (151,936 logits) remains the likely definition. The final policy is not fixed.
- **Reason:** The model vocabulary has 271 more IDs than the tokenizer (151,665–151,935). In the generation spike, those extra IDs carried about 1e-10 of the probability mass, and entropy with or without them matched at float32 precision. That was checked on one prompt only.
- **Consequence:** The final entropy and vocabulary policy awaits checks on broader prompts and sampled answers. Whatever policy is chosen is recorded in the run configuration.

### D15 — Initial NLI candidate: `cross-encoder/nli-deberta-v3-small` (2026-12-05)

- **Decision:** `cross-encoder/nli-deberta-v3-small` (revision `fa2804872c3b4bd748f38c0185cc85775361e735`, fp32) is the initial NLI candidate. It is not a final choice.
- **Reason:** It loads offline with Transformers alone (no extra packages and no remote code). Its label order is read from its config (`{0: contradiction, 1: entailment, 2: neutral}`). With Qwen resident, both models reserved about 3.7 GiB of VRAM, and a batch of 30 directed pairs took about 43 ms.
- **Consequence:** Input format for the spikes: `Question: <question>\nAnswer: <answer>`. Directed pairs are scored as one batch. Changing the NLI model is a new entry and invalidates cached NLI results.

### D16 — The NLI smoke test showed asymmetric behaviour (2026-12-05)

- **Decision:** Record the known failure modes from the 14 hand-written cases. These cases do not measure accuracy.
- **Reason:** These directions were judged neutral rather than entailment:
  - shorter names to the full name ("Armstrong" → "Neil Armstrong"; "Da Vinci" → "Leonardo da Vinci");
  - partial or less specific answers to fuller ones ("Spain" → "Spain and Portugal"; "1989" → "November 9, 1989").

  The reverse directions were mostly entailment. "Spain and Portugal" → "Spain" was the exception (neutral, entailment 0.23). Unrelated answers gave contradiction in one direction and neutral in the other ("Leonardo da Vinci" ↔ "The speed of light"), and "Photosynthesis" → "Paris" was contradiction at only 0.67.
- **Consequence:** Under strict bidirectional entailment, a short or partial form of the same answer would be split into its own cluster. The contradiction probability is not stable across directions. Both points must be addressed and evaluated before any clustering rule is adopted.

### D17 — No entailment threshold or clustering rule validated yet (2026-12-05)

- **Decision:** No entailment threshold, decision rule or clustering algorithm has been selected or validated.
- **Reason:** The only NLI evidence so far is a hand-written smoke test (D16), which cannot establish accuracy or support choosing a threshold.
- **Consequence:** These stay Open (`EXPERIMENT_CONTRACT.md` §4). Any choice is made on training/calibration data only, with sensitivity reported across a threshold grid declared in advance, and is recorded as a new entry.

### D18 — Token statistic definition implemented in the engine (2026-12-05)

- **Decision:** `secondlook.token_stats.compute_token_statistic` computes, per generation step, from raw logits (D13) cast to float32: `log p = log_softmax(logits)` over the **full model vocabulary**; probability `p[selected]`; log probability and surprisal in nats; entropy `-Σ p log p` over the full model vocabulary; vocabulary-tail mass `Σ p[i]` for `i ≥ len(tokenizer)`; and the top-k next-token alternatives among tokenizer IDs other than the selected one, ordered by probability then ascending ID, with probabilities from the same full-vocabulary distribution (not renormalized). Selected IDs outside the tokenizer and non-finite inputs or outputs are rejected with an error. Field names: `TokenStatistic` has `token_id`, `token_text`, `selected_probability`, `selected_log_probability`, `surprisal`, `entropy`, `top_alternatives`, `is_special_token`, `vocab_tail_probability_mass`; each `TokenAlternative` has `token_id`, `token_text`, `probability`, `log_probability`, `is_special_token`.
- **Reason:** This follows the likely definition in D14 and makes it explicit in one place, as `PRODUCT_SPEC.md` §4 requires. Recording the tail mass on every token lets the D14 check on broader prompts be made from real runs.
- **Consequence:** D14's final vocabulary policy is still open; if it changes, this function and every cached statistic change with it under a new entry. Character offsets are not implemented yet.

### D19 — Primary answer: one greedy generation with a clean generation config (2026-12-05)

- **Decision:** `secondlook.generation.QwenGenerator` produces the primary answer from `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (bf16, `cuda:0`), loaded from a caller-supplied cache directory with `trust_remote_code=False`, Hub kernels disabled and local-only loading by default. Decoding is greedy (`do_sample=False`, one beam, `repetition_penalty=1.0`), requesting raw logits only. The prompt is the tokenizer's chat template with its default system prompt, tokenized without extra special tokens. The model's own sampling defaults (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1) are replaced at load so they cannot be merged into greedy decoding. `max_new_tokens=32` and five next-token alternatives are provisional defaults.
- **Reason:** With no logits processors, every generated token must equal the argmax of its raw-logit row. The generator checks this at every step and fails on a mismatch, which catches both misalignment and a processor silently changing the choice. Transformers 5.26 does not report the loaded commit hash, so the revision must be a full commit SHA, which pins the exact cached snapshot.
- **Consequence:** Resolves the "primary decoding" item left provisional in `PRODUCT_SPEC.md` §3 and `ARCHITECTURE.md` §7 in favour of deterministic greedy decoding. Special tokens keep their statistics but are excluded from the displayed answer text. `max_new_tokens`, the system prompt and the alternative count remain provisional and are recorded with every result.
- **Superseded in part by D25:** the chat template's default system prompt is replaced by `concise_short_answer_v1`.

### D20 — Character offsets are verified by re-encoding, or omitted (2026-12-05)

- **Decision:** Answer text is the non-special generated IDs decoded with `skip_special_tokens=False` and `clean_up_tokenization_spaces=False`. Offsets come from re-encoding that exact text with the fast tokenizer (`return_offsets_mapping=True`, no added special tokens). They are used only if the re-encoded IDs equal the generated non-special IDs and every span is in bounds, starts in non-decreasing order, leaves no gap, reaches the end of the text, and equals the token's own decoded text whenever that text has no U+FFFD. Spans may overlap only on characters that take more than one UTF-8 byte. Special tokens get no span. Otherwise every span is omitted and a machine-readable reason is recorded (`reencoded_ids_mismatch`, `offset_count_mismatch`, `invalid_offset_spans`, `offsets_unsupported`).
- **Reason:** Qwen's byte-level BPE splits some characters across tokens (emoji and some CJK characters, for example `🦘` as three tokens and `北` as two). The tokenizer reports the whole character's span for every fragment, and the fragments decode to U+FFFD on their own. Refusing all overlap would drop offsets for any such answer; allowing it only on multi-byte characters keeps those spans honest. A model can also emit a non-canonical tokenization (for example `Ġ` + `Can` + `berra` instead of `ĠCanberra`), which cannot be mapped reliably.
- **Consequence:** Offsets are never estimated. The UI must handle answers without offsets and tokens that share a character. Statistics and answer text are unaffected when offsets are unavailable.

### D21 — Answer-level token feature definitions (2026-12-05)

- **Decision:** `secondlook.features` computes `mean_nll`, `logprob_p10`, `mean_token_entropy`, `answer_token_count`, `minimum_selected_probability_diagnostic` and `is_truncated` from the primary answer's non-special generated tokens, as defined in `EXPERIMENT_CONTRACT.md` §5. Means are arithmetic (`math.fsum` / n). The 10th percentile uses linear interpolation at position 0.10 · (n − 1) of the ascending values. `is_truncated` = not stopped on EOS. The minimum selected probability is diagnostic only, as §5 already requires. An answer with no non-special tokens, or any non-finite input or result, is rejected; the generator then fails closed.
- **Reason:** §5 named these features without fixing which tokens count, the percentile convention or the empty-answer case. Special tokens such as `<|im_end|>` describe stopping, not the answer content. Punctuation and whitespace tokens are part of the answer the model produced, so they are kept.
- **Consequence:** These definitions are fixed for cached and evaluated features; changing them is a new entry. `entity_surprisal` stays Open and is not implemented. No feature has yet been evaluated on training or calibration data.

### D22 — Sampled answers: explicit sampling configuration and reproducibility scope (2026-12-05)

- **Decision:** `secondlook.sampling.generate_samples` produces the sampled answers in one batched `generate` call. It reuses the loaded primary model and tokenizer and the same prompt path (`QwenGenerator.encode_prompt`). Every parameter is passed explicitly: `do_sample=True`, one beam, `num_return_sequences=1` (the prompt is repeated once per sample), `temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.1`, `max_new_tokens=32`, EOS IDs `[151645, 151643]`, pad ID `151643`. Five samples and base seed `0` are the defaults. No logits or scores are requested. Each row is split from the prompt and trimmed after its first EOS; only padding may follow that EOS, otherwise the batch is rejected. Special tokens are excluded from sample text.
- **Reason:** The temperature, top_p, top_k and repetition_penalty values are those in the pinned revision's cached `generation_config.json`. They match the defaults D19 records as removed from greedy decoding, so D19 needs no correction. Stating them in `SamplingConfig` means they are recorded with every result and are never inherited silently. `max_new_tokens` matches the primary default (D19) and is equally provisional.
- **Reproducibility method:** The call runs inside `torch.random.fork_rng` over the CPU and every visible CUDA device, after `torch.manual_seed(seed)`. All RNG states are restored on exit, including when generation fails, so sampling does not change unrelated global RNG state.
- **Reproducibility scope:** The same question, complete `SamplingConfig` (including `num_samples` and `max_new_tokens`, which change the batch and therefore every sample), model revision, prompt path, hardware, driver and library versions reproduced identical token IDs in the smoke test on this machine (RTX 4060 Laptop, torch 2.15.0+cu132, transformers 5.26.0). Reproducibility is **not** claimed across different GPUs, drivers, CUDA, torch or transformers versions, or batch compositions.
- **Consequence:** The sampling seed is part of the run configuration. The provisional 32-token limit truncated most samples for an open-ended smoke question; whether it suits short TriviaQA answers is still to be checked on training data.

### D23 — Production directed NLI scoring (2026-12-05)

- **Decision:** `secondlook.nli.NLIScorer` scores every ordered non-self pair of answers with `cross-encoder/nli-deberta-v3-small` at revision `fa2804872c3b4bd748f38c0185cc85775361e735` (float32, `cuda:0`, local files only, no remote code, Hub kernels disabled). Each answer is formatted as `Question: <question>
Answer: <answer>`; for A→B the premise is A's text and the hypothesis is B's. Pairs are produced in source order, then target order, and n answers give exactly n × (n − 1) records (30 for one primary and five samples). Each record keeps the exact premise and hypothesis, all three probabilities (float32 softmax) and the argmax label. A→B and B→A are never merged. Label indices are read from the checkpoint's `id2label`, normalized for case and whitespace, and must contain exactly one each of contradiction, entailment and neutral. Inputs are never truncated: a pair longer than `max_length` (512) is rejected. Blank questions or answers, duplicate IDs, malformed outputs and non-finite or non-normalized probabilities raise `NLIError`.
- **Reason:** `EXPERIMENT_CONTRACT.md` §4 requires every directed pair to be stored with its full distribution, exact inputs and model revision, so clusters can be rebuilt without rerunning NLI. The two directions can differ sharply: in the smoke test one primary→sample pair had entailment 0.007 (neutral) and the reverse 0.967. Truncation would change the stored input silently.
- **Consequence:** No equivalence rule, threshold or clustering is chosen here (D17 stands); the argmax label is diagnostic only. The primary answer may be scored against the samples so the UI can relate it to their clusters, but cluster frequencies, `dominant_cluster_share`, `cluster_count` and `sample_semantic_entropy` are computed from the five stochastic samples only; the greedy primary answer does not contribute to them. A blank sampled answer is rejected rather than dropped; orchestration must turn that into "Can't tell".

### D24 — Provisional semantic clustering and sample-only semantic features (2026-12-05)

- **Decision:** `secondlook.clustering.cluster_samples` clusters the five stochastic samples from a stored `DirectedScoringResult` (D23) without rerunning NLI.
  - Equivalence rule `bidirectional_argmax_entailment_v1`: two answers are equivalent only if A→B and B→A both have argmax label `entailment`. No probability threshold is used. Both directional entailment probabilities are stored for every unordered sample pair, so threshold sensitivity can be evaluated later.
  - Algorithm `ordered_complete_link_first_fit_v1`: samples are processed in ascending `sample_index`; each joins the first existing cluster (in creation order) whose every member it is equivalent to, otherwise it starts a new cluster. Because equivalence is not transitive, a chain A~B, B~C, A≁C gives [A, B], [C]; connected components are not used. The result is deterministic for a fixed sample order, but another order can give a different partition, so sample-index order is part of the contract.
  - Features, with N = 5 samples and cluster sizes n_c, p_c = n_c / N: `sample_semantic_entropy = -Σ p_c ln p_c` (`math.fsum`; only rounding-level negatives are clamped to 0), `dominant_cluster_share = max n_c / N`, `cluster_count`, and `sample_count = N`.
  - The primary answer is never clustered and never affects clusters or features. Its bidirectional matches with samples, and the clusters it matches completely, are recorded as diagnostic metadata only.
  - Inputs and outputs are re-validated (answer set, all 30 directed pairs in canonical order, labels, probabilities, cluster membership, pairwise equivalence inside clusters, feature consistency); any inconsistency raises `SemanticClusteringError`.
- **Reason:** A deterministic, versioned baseline is needed to build and audit sample-only semantic features from stored NLI pairs. This rule is a provisional baseline, **not** a rule selected or validated under D17. In the real smoke test, five samples that all named Albert Einstein formed four clusters, because longer or truncated samples were judged to entail shorter ones in one direction only.
- **Consequence:** The final decision rule and any probability threshold stay Open (D17) and must be chosen on training/calibration data with a threshold grid declared in advance. Changing either version string invalidates cached cluster features. Clusters describe agreement in meaning under this rule, not correctness.

### D25 — Concise short-answer prompt `concise_short_answer_v1` (2026-12-05)

- **Decision:** The primary answer and every sample use one versioned prompt, `concise_short_answer_v1` (`secondlook.prompting`), built by the single `QwenGenerator.encode_prompt` path. It sends exactly two chat messages:
  - system: `You answer factual questions with only the shortest direct answer. Do not explain, justify, or restate the question.`
  - user: the question exactly as supplied (not trimmed or rewritten; blank or non-string questions are rejected).

  No `Question:`/`Answer:` labels, examples or other text are added, so the chat template's default system prompt is never used. The system text is frozen per version: an unknown version or changed text is rejected. Results record the prompt version and both exact messages alongside the rendered prompt, and are rejected if these disagree with each other or with the question. Greedy primary decoding (D19), the sampling parameters (D22) and `max_new_tokens=32` are unchanged and remain provisional; 32 tokens is now a safety ceiling.
- **Reason:** SecondLook targets short-answer QA. With the default prompt, five samples that all named Albert Einstein formed four clusters because they added varying detail and two were truncated at 32 tokens (D24). In a 10-question offline smoke run with this prompt, all 60 outputs ended with EOS in at most 5 tokens, none explained or restated the question, and the Einstein samples formed one cluster (entropy 0).
- **Consequence:** The prompt controls the response format only; it does not make answers more likely to be correct. Its effect on token and semantic signals, including the much lower variation between samples seen in the smoke run, must be evaluated on training/calibration data. Changing the prompt text requires a new version.

### D26 — Orchestrated analysis result, deterministic analysis ID and failure policy (2026-12-05)

- **Decision:** `secondlook.analysis.SecondLookAnalyzer.analyze(question)` runs one question through the implemented live stages in a fixed order, each exactly once: validate question → greedy primary answer (D19, D21, D25) → five samples (D22) → NLI answers `primary`, `sample-0` … `sample-4` with their exact, untrimmed texts → 30 directed NLI scores (D23) → sample-only clustering (D24). Loaded components are injected; `SecondLookAnalyzer.load` loads both pinned models once from the local cache, offline.
  - `AnalysisConfig` bundles `PrimaryGenerationConfig`, `SamplingConfig`, `NLIConfig`, the expected prompt version, the sample count (5), the equivalence-rule version and the clustering-algorithm version. It rejects incompatible combinations (different prompt version, different `max_new_tokens` for primary and samples, a sample count other than 5, an unpinned NLI revision, or version strings other than those implemented).
  - Every component output is re-checked against the configuration and against the other outputs (question, prompt record and prompt token IDs, model revision, sample indices 0–4, exact NLI IDs and texts, n × (n − 1) unique pairs, cluster membership and features recomputed from cluster sizes, clustering evidence equal to the NLI pairs).
  - The result is `CompleteAnalysis` (`status="complete"`) or `CannotAnalyze` (`status="cant_tell"`), with schema version `secondlook.analysis.v1`. Per-stage and total wall-clock timings are recorded separately from the outputs.
- **Analysis ID:** SHA-256 of canonical JSON (sorted keys, compact separators, UTF-8, no NaN) of the schema version, the exact question, the exact prompt record and the full requested configuration (model IDs and revisions, device, dtype, decoding and sampling parameters, seed, NLI settings, rule and algorithm versions). Timings and generated outputs are excluded, so repeating an analysis gives the same ID, and changing any of those inputs gives a new one. It identifies the requested analysis, not a cache entry, and does not yet include the code version or library versions required for a full run identity (ARCHITECTURE §4).
- **Failure policy:** Expected runtime or model-output failures return `CannotAnalyze` with one reason code: `invalid_question`, `primary_generation_failed`, `empty_primary_answer`, `sampling_failed`, `wrong_sample_count`, `empty_sample`, `nli_scoring_failed`, `clustering_failed` or `incompatible_component_output`. It carries a fixed, user-safe message, the failed stage, any outputs completed before the failure, and timings; it never contains exception text, stack traces or paths, and never partial semantic features. Later stages never run after a failure: NLI does not run after an empty sample, and clustering does not run after an NLI failure. Configuration errors, mismatched injected components, non-finite timings or serialized values, and unexpected exception types (programming errors) raise `AnalysisError`, keeping the original exception as `__cause__`.
- **Reason:** One validated record per question is needed before caching, feature assembly, calibration or an API can be built, and failures must close to "Can't tell" rather than to a default (PRODUCT_SPEC §5). Separating expected failures from bugs keeps bugs visible instead of hiding them as "Can't tell".
- **Smoke result (not evaluation evidence):** A real offline run of five questions on this machine (RTX 4060 Laptop) completed every analysis. Repeating a question gave the same ID and identical outputs apart from timings, and seed 1 gave a different ID. Process RSS was about 1.9 GiB and peak allocated VRAM about 3.6 GiB. For "Name a country that borders both Germany and France." the primary answer and four of five samples were "Denmark" (one sample: "Belgium"); Denmark borders Germany but not France. This is a consistent wrong answer: low sample disagreement is not correctness.
- **Consequence:** `complete` means only that every stage ran and the outputs are consistent with each other; it does not mean the answer is correct. `cant_tell` here is an operational state, not a risk category. The risk-based states (Consistent / Uncertain / Can't tell from a calibrated risk) need a fitted combiner, Platt scaling and thresholds, none of which exist yet. Caching, calibration, thresholds and deployment stay Open.

### D27 — Execution fingerprint and manual pipeline version in the analysis ID (2026-12-05)

- **Decision:** `secondlook.fingerprint.ExecutionFingerprint` records the runtime that produced an analysis:
  - `analysis_pipeline_version`;
  - Python implementation and version;
  - OS name, OS release and machine architecture;
  - torch, transformers and tokenizers versions;
  - the CUDA runtime torch was built with;
  - for each distinct requested device, the device name plus, for `cuda:<index>` devices only, the GPU name and compute capability.

  `capture_execution_fingerprint` inspects the local runtime: torch is imported only when it is called, library versions come from package metadata, and transformers is never imported. `SecondLookAnalyzer.load` captures the fingerprint after loading the models, so a missing GPU still fails in the loaders as before. Tests inject explicit synthetic fingerprints.

  Validation rejects:
  - empty fields and fields with outer whitespace;
  - path separators and control characters;
  - GPU fields on `cpu`, and missing GPU fields on a CUDA device;
  - device names other than `cpu` or `cuda:<index>`;
  - unsorted or duplicate devices;
  - a CUDA device without a CUDA runtime.

  The analyzer rejects a fingerprint whose pipeline version is not the implemented one or whose devices differ from the configured devices.
- **Pipeline-version policy:** `ANALYSIS_PIPELINE_VERSION = "analysis_pipeline_v1"` is set by hand. It must be incremented whenever a code change can alter generated answers, token statistics, NLI scores, clustering or serialized scientific output without otherwise changing the configuration. The Git commit is not used: Git may be unavailable where the package runs, and a dirty working tree makes a commit hash unreliable. No commit is recorded, even as optional metadata.
- **Analysis ID (revises D26):** the SHA-256 of the canonical JSON of:
  - `analysis_schema_version`;
  - `analysis_pipeline_version`;
  - the exact question;
  - the prompt record;
  - the full `AnalysisConfig`;
  - the complete execution fingerprint.

  Still excluded: timings, generated outputs, timestamps, random identifiers and local paths. The result schema is now `secondlook.analysis.v2`. `CompleteAnalysis` and `CannotAnalyze` both carry `execution_fingerprint`. `CannotAnalyze` now also carries `config` and checks its `analysis_id`. Only `invalid_question` results have no question and no ID. v1 has no compatibility alias, because no storage format had been released. A question that cannot be encoded as UTF-8 (lone surrogates) is now `invalid_question` rather than a crash.
- **Reason:** The ID is about to become a storage key. Results from a different library, CUDA runtime or GPU are not guaranteed to be identical (D22), so they must not share a key.
- **Consequence:** Upgrading torch, transformers, tokenizers, CUDA, Python or the GPU produces new IDs, so earlier results are not matched. NVIDIA driver and cuDNN versions are not recorded. `platform.release()` reports `10` on this Windows 11 machine, so the OS release is coarse.

### D28 — DuckDB persistence of analysis results (2026-12-05)

- **Dependency:** `duckdb==2.0.1`, the newest stable release on PyPI on 2026-12-05. It has no dependencies of its own and was installed alone in `.venv`. The version is recorded in `requirements-storage.txt`, because `pyproject.toml` does not list dependencies yet. Opening a store disables extension auto-install and auto-load, so it cannot download anything.
- **Decision:** `secondlook.storage.AnalysisStore` stores one row per result in a DuckDB file. The default path is `artifacts/secondlook.duckdb`, relative to the working directory and git-ignored. Its parent directory must already exist.
  - Schema version 1 is created in one transaction: table `secondlook_metadata` (`storage_schema_version` = `1`), plus table `analysis_results` with an index on `created_at`. A newer version, an older version (no migrations exist), a foreign database, or an altered `analysis_results` column set is rejected with `StorageError`. Nothing is migrated or deleted.
  - `analysis_results` columns:
    - `analysis_id` (VARCHAR primary key, 64 lowercase hex);
    - `result_status` (`complete` or `cant_tell`);
    - `question`, `result_schema_version`, `analysis_pipeline_version`, `prompt_version`;
    - `generation_model_id` and `generation_model_revision`;
    - `nli_model_id` and `nli_model_revision`;
    - `sampling_seed` (BIGINT);
    - `equivalence_rule_version` and `clustering_algorithm_version`;
    - `sample_semantic_entropy` and `dominant_cluster_share` (DOUBLE) and `cluster_count` (INTEGER), which are null exactly for `cant_tell`;
    - `failed_stage` and `failure_reason_code`, which are null exactly for `complete`;
    - `created_at` (TIMESTAMP in UTC, from an injectable clock);
    - `canonical_result_json`, `canonical_config_json` and `execution_fingerprint_json`, stored as VARCHAR so the exact text is kept.

    A CHECK constraint enforces the null rules.
  - **Canonical JSON is authoritative:** sorted keys, compact separators, UTF-8 (not ASCII-escaped). NaN, infinity, non-string keys, non-JSON types and text that is not valid UTF-8 are rejected before writing. Every other column is a query aid derived from that JSON. It is checked against the result object before writing and against the JSON again on every read. A disagreement raises `StorageError` and is never repaired. The `analysis_id` is recomputed from the result's question, configuration and fingerprint before writing.
  - All SQL is constant text with `?` parameters. No per-token or per-NLI-pair tables exist; that data stays inside the JSON until evaluation queries need it.
  - Results without an `analysis_id` (`invalid_question`) cannot be stored and are rejected.
- **Idempotency and collisions:** the comparison payload is the serialized result with exactly these fields removed:
  - `timings`;
  - `primary.generation_seconds` and `primary.token_statistics_seconds`;
  - `samples.generation_seconds`;
  - `nli.scoring_seconds`.

  The storage timestamp is a column, not part of the JSON. When `save` finds the ID already stored:
  - an identical comparison payload returns the existing record unchanged, including its original timings and `created_at`;
  - a different payload raises an identity-collision `StorageError` and leaves the row untouched. This includes `complete` against `cant_tell`.

  There is no `INSERT OR REPLACE`. A save runs in one transaction (look up, insert, read back, verify) and is rolled back on any failure.
- **Reads:**
  - `get(id)` returns the record or `None`;
  - `exists(id)`;
  - `list_recent(limit)` returns newest `created_at` first, ties by `analysis_id` ascending, with `limit` between 1 and 1000.

  `StoredAnalysis` exposes the indexed columns, `created_at` (timezone-aware UTC), the canonical JSON, and a fresh parsed `result` dict. Nested dataclasses are not reconstructed. Read-only stores need an existing, initialized file and refuse writes.
- **Reason:** Results need a durable, queryable record keyed by the strengthened ID (D27) before caching, labelling or evaluation can be built. Keeping the full JSON avoids committing to per-token or per-pair tables before the queries are known.
- **Consequence:** Persistence does not imply calibration. A stored result carries no risk score. Agreement between stored samples is not factual correctness. Automatic cache reuse (looking up an ID before running the models) is not implemented. A transient `cant_tell` (for example out of memory) stored under an ID blocks a later different result for the same ID; there is no replacement policy yet. DuckDB allows one writing process per file.

### D29 — Exact alias matching for correctness labels (2026-12-06)

- **Decision:** `secondlook.matching.match_answer_aliases(prediction, aliases)` labels a primary answer `correct` only when its normalized text is exactly equal to the normalized text of at least one supplied alias, and `incorrect` otherwise. No other rule can produce `correct`.
  - **Normalization `nfkc_casefold_unicode_punctuation_articles_v1`,** in this order: require a `str` that encodes as UTF-8 (lone surrogates are rejected); Unicode NFKC; Unicode casefolding; replace every character whose Unicode category starts with `P` with one space; split on whitespace; drop tokens exactly equal to `a`, `an` or `the`; join with one ASCII space. Punctuation becomes a separator ("New-York" → "new york"). Symbols (categories `S*`, for example `+`, `$`, `°`), digits and letters, including accented and non-Latin letters, are kept. There is no stemming, transliteration, number conversion or synonym handling.
  - **Matching:** aliases must be a materialized sequence (list or tuple; strings, bytes, sets, mappings and one-use iterators are rejected) with at least one entry. Input order is kept. The first matching alias in input order is reported, and every alias is recorded with its original and normalized text, including aliases that normalize to the same text.
  - **Validation:** a non-string prediction or alias, a blank alias, an alias that normalizes to an empty string, and lone surrogates raise `MatchingError`. A blank prediction, or one that normalizes to an empty string ("the", "..."), is allowed and labelled `incorrect`. Result records re-check their own consistency on construction.
  - **Serialization:** `to_dict` has a fixed key order with `rule_version`, `label` (`correct` or `incorrect`), `is_correct`, the prediction and alias records, and the matched alias index, original and normalized text (null when there is no match).
- **Reason:** `EXPERIMENT_CONTRACT.md` §3 names alias-aware normalized matching as the primary label but did not fix the normalization. One explicit, versioned rule makes labels reproducible and auditable before any dataset is ingested.
- **Scope:** only the primary answer is labelled; sampled answers are not correctness labels, and NLI is not used as a judge. Containment matching, the optional judge, `ambiguous` labels and manual review remain Open; `ambiguous` is not produced by this rule. A `correct` label means only that the answer matched a supplied alias; it says nothing about truth beyond those aliases. The rule has not been compared with TriviaQA's official evaluator and is not claimed to reproduce it.
- **Not for questions:** this normalizer must not be reused automatically for question deduplication (§2). That needs its own rule and entry.
- **Known collisions and limitations,** shown by tests with hand-written examples only:
  - "C#" and "C" both normalize to "c", because `#` is punctuation. "C++" does not collide with "C", because `+` is a symbol.
  - "Vitamin A" and "Vitamin" both normalize to "vitamin", because a lone `a` is an article.
  - "50%" matches "50", and "3.14" matches "3 14".
  - "U.S." ("u s") does not match "US"; "Spain and Portugal" does not match "Spain, Portugal".
  - "½" becomes "1⁄2" with a fraction slash (a symbol), which does not match "1/2" ("1 2").
  - A title made only of articles, such as "The The", normalizes to an empty string and cannot be used as an alias.

  No special cases are added. Any change is a new rule version and a new entry. The label audit (§9) must check how often these collisions affect real labels.

### D30 — TriviaQA source: `unfiltered.nocontext`, pinned and local-only (2026-12-06)

- **Decision:** The primary dataset is TriviaQA `unfiltered.nocontext` from Hugging Face `mandarjoshi/trivia_qa` at commit `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`. SecondLook answers open-domain questions without evidence passages, and the TriviaQA authors describe the unfiltered data as the open-domain version; the `nocontext` conversion keeps the question and answer metadata only.
  - Exactly three files were downloaded (38,364,033 bytes in total), through revision-pinned URLs, never `main`. Each was checked against its size and Hugging Face LFS SHA-256.
    - `train-00000-of-00001.parquet`: 33,210,864 bytes, `0a7253ec32dbf5b6fb07d71ce344d028e38f9cf86a27082033ce8957f5709100`;
    - `validation-00000-of-00001.parquet`: 4,390,956 bytes, `58925ac87e2e2031154899e9c1226f15d81e1675237da1a308e234b77b7bdcaf`;
    - `test-00000-of-00001.parquet`: 762,213 bytes, `0d33d414c43dba22c6dced6c8508f72e7e90f2931f072c1c61f1957a51292569`.
  - `experiments/inspect_triviaqa.py` pins, downloads and inspects them. The tracked manifest `data/manifests/triviaqa_unfiltered_nocontext.json` records the revision, URLs, sizes, hashes, row counts, column types and retrieval time.
- **Raw data policy:** Raw files stay in the git-ignored `data/raw/triviaqa/<revision>/unfiltered.nocontext/`. The full inspection report, including a ten-record sample per split, stays in the git-ignored `artifacts/dataset_inspection/`. The repository tracks only hashes, schema and aggregate statistics; it does not redistribute questions or aliases.
- **Copyright caution:** The dataset card lists the license as `unknown`, and the questions come from third-party trivia websites. TriviaQA is used locally for research and evaluation only. Questions and answers must not be republished, including in the demo, without checking the source terms.
- **Original aliases are authoritative:** `answer.aliases` are the correctness references for `secondlook.matching` (D29). The provided `answer.normalized_aliases` are a diagnostic only and never replace the originals.
- **Question deduplication is separate:** question keys use `nfkc_casefold_whitespace_v1` (NFKC, casefold, whitespace collapse; punctuation and articles kept). The answer normalizer (D29) is not used for questions.
- **Inspection findings** (from `inspect_triviaqa_v1`; aggregates only):
  - Rows: train 87,622; validation 11,313; test 10,832. Question IDs are present and unique in every split. No split has blank questions or duplicate questions, exactly or after conservative normalization.
  - No ID, exact question text or conservatively normalized question text is shared between any two splits.
  - The `entity_pages` and `search_results` columns exist, but no row in any split holds any value in them. The only field outside the question and answer is `question_source`.
  - **The test split has no answers:** every test record has an empty alias list and an empty answer type. It cannot be labelled locally.
  - Train and validation: every record has at least one alias (median 8; maximum 438 in train, 230 in validation). The answer types are WikipediaEntity, FreeForm, Numerical and Range.
  - **Records the exact matcher rejects:** 281 train aliases and 10 validation aliases normalize to an empty string under D29. Examples are punctuation-only variants such as "@" or "?" and alias pairs such as "A'a". Because the matcher rejects a record when any alias is invalid, 55 train and 4 validation records would currently be rejected, although each still has other usable aliases.
  - Our normalized alias set equals the provided one for 96.0% of train records (84,087 of 87,622) and 96.1% of validation records (10,869 of 11,313). The differences come from dashes, `ß`, symbols such as `+` and `$`, and similar characters.
- **Open:** how to treat records with some rejected aliases (exclude the record, or drop the rejected aliases with a recorded count); which splits feed the training, calibration and test partitions; and the subset sizes. Because the Hugging Face test split carries no answers, the held-out test partition must come from labelled data (validation is the natural candidate). That choice is not made here.

### D31 — TriviaQA adapter, split roles and the 500-question pilot (2026-12-06)

- **Adapter:** `secondlook.datasets.triviaqa` reads only the local files named in the tracked source manifest (D30). Before reading, each file must match the manifest's revision-pinned URL, repository-relative path, size and SHA-256, and its columns and DuckDB types must equal the pinned schema exactly. Queries are static, with the file path as the only parameter. The context columns and `answer.normalized_aliases` are never read. Records are processed in file order. A null or blank question ID, a duplicate question ID, or a non-list alias field fails the whole load.
- **Split roles:**
  - source `train` is the development pool;
  - source `validation` is reserved as the untouched final-test pool;
  - source `test` is excluded from any label-bearing use because it has no answer aliases. The adapter refuses to load it as labelled data.
- **Alias policy:**
  - The original `answer.aliases` are authoritative.
  - Each alias is checked individually against the D29 matcher. An alias the matcher would reject is dropped with a stable reason (`blank_alias`, `normalizes_to_empty`, `invalid_unicode`, `invalid_alias_type`) and its index, and is recorded on the example.
  - The usable aliases keep their source order and duplicates.
  - A record is rejected (`blank_question`, `missing_aliases` or `no_usable_alias`) only when its question is blank or no usable alias remains.
  - The strict matcher itself is unchanged. Questions are kept exactly and never answer-normalized.
- **Load results** (real run, adapter `triviaqa_adapter_v1`):
  - train: 87,622 rows, all usable, with 1,199,327 valid aliases; 281 aliases dropped (all `normalizes_to_empty`) in 55 records; 0 records rejected.
  - validation: 11,313 rows, all usable, with 158,671 valid aliases; 10 aliases dropped in 4 records; 0 records rejected.
  - test: 10,832 rows, 0 with any alias.
- **Pilot:** 500 records from source train only, chosen by `sha256_ranked_triviaqa_pilot_v1` with seed `secondlook-triviaqa-pilot-v1`.
  - Every usable record is ranked by the SHA-256 of the canonical JSON object `{algorithm_version, seed, dataset_revision, configuration, source_split, question_id}` (sorted keys, compact separators, UTF-8).
  - Records are sorted by that digest ascending, then by question ID, and the first 500 are kept.
  - Question text, aliases and row position do not affect the selection.
  - Ordered-ID digest (pilot order): `6553cf7f893a614fea9556e77e7b4a976588e2443481f44129896f0c3f859b43`. Membership digest (sorted IDs): `32a66bebc5c9103e416be407202d8c8e5b021bd1f12771a22f131838c352f4df`.
  - None of the 500 records has a dropped alias.
- **Role of the pilot:** development data for checking throughput, truncation and labelling on real questions. It never enters calibration or the final test. Whether it may join the training partition is Open.
- **Outputs:**
  - The full pilot (questions, aliases, answers) is written only to the git-ignored `data/processed/triviaqa/<revision>/pilot_v1.jsonl`, as canonical JSON lines.
  - The tracked `data/manifests/triviaqa_pilot_v1.json` holds only versions, hashes, counts and relative paths. It contains no question ID, question, alias or answer value, and no timestamp.
  - Regeneration is byte-identical. An existing output with different content is never replaced without an explicit rebuild.
  - Raw and processed dataset content is never committed.
- **Open:** training and calibration sizes and their construction, the size of the final-test draw from validation, and whether the pilot joins training. `analysis_pipeline_version` is unchanged: the adapter does not affect live analysis output.

### D32 — Resumable pilot evaluation runner, ledger and labelling stage (2026-12-06)

- **Scope:** the 500-question pilot (D31) only, with the existing model revisions, prompt, sampling, NLI, clustering and matching settings unchanged. No source validation or test record is processed. `analysis_pipeline_version` is unchanged: the runner does not alter analysis output.
- **Code:** `secondlook.evaluation` (pilot loading, run identity, labelling, flattening, statistics and audit queue), `secondlook.evaluation_storage` (the ledger) and `experiments/run_triviaqa_pilot.py` (`preflight`, `run`, `report`, `verify`). Neither module imports a web framework.
- **Two git-ignored DuckDB files:**
  - `artifacts/evaluation/triviaqa_pilot_v1_analyses.duckdb` is an ordinary D28 `AnalysisStore`, unchanged in schema. It holds the authoritative `complete`/`cant_tell` analysis JSON.
  - `artifacts/evaluation/triviaqa_pilot_v1_evaluations.duckdb` is the evaluation ledger (schema version 1): run identity and configuration, one row per pilot record (ordinal, question ID, analysis ID, status, failure stage and reason, label, matched alias index, flattened features and timings, canonical record JSON), and one row per runner session (counts, wall time, model load time, peak RSS and VRAM, minimum free RAM, `hf_cache` listing digest before and after). Columns are re-checked against the record JSON on every read.
- **Evaluation run ID:** SHA-256 of the canonical JSON of the evaluator and matching-rule versions, the pilot identity (source revision, selection algorithm and seed, ordered-ID and membership digests, pilot JSONL hash, adapter version), the analysis configuration, the execution fingerprint and the record limit.
- **Order of work per record**, strictly sequential:
  1. skip the record if the ledger already holds it;
  2. otherwise reuse the stored analysis with the expected analysis ID, or run the analyzer and save the result;
  3. label from the **stored** canonical JSON only, by exact D29 matching of the primary answer against that record's usable aliases;
  4. save the ledger row, read it back and compare.
  Labels never reach generation, sampling, NLI, clustering or the analysis JSON. If the ledger save fails after an analysis was saved, the next session reuses that analysis instead of rerunning inference. `cant_tell` analyses are stored with their reason and stage and get no label. Only one analysis result is held in memory at a time.
- **Offline:** the runner sets Hugging Face offline mode and loads from the local `hf_cache/hub` only. The sorted (path, size) listing of `hf_cache` is hashed before and after every session; a change would show a download.
- **Statistics:** exact-match accuracy of complete analyses with a Wilson 95% interval; distributions of cluster count, dominant share and truncated samples; per-feature descriptions for correct and incorrect answers; and tie-aware single-feature AUROCs with incorrect as the positive class. The direction of each feature was declared in code before the run. These are development diagnostics on source-train data: no threshold, feature selection or calibration is chosen from them.
- **Audit queue:** a deterministic, git-ignored JSONL file of records for manual review (every `cant_tell`; incorrect answers with full sample agreement; incorrect answers sharing a normalized token run with an alias; correct answers with dominant share at most 0.4; and ten hash-ranked records per label). It contains dataset text and is never tracked. Only its counts appear in tracked files.
- **Tracked output:** `docs/PILOT_RESULTS.md`, generated from the stored run. It holds aggregates only and is checked to contain no question ID, question, alias, answer or absolute path.
- **Open:** manual audit of the queue, whether exact matching needs a reviewed relaxation, and whether the pilot joins the training partition.

### D33 — Blinded manual audit of the pilot's exact-match labels (2026-12-06)

- **Decision:** `secondlook.label_audit` and `experiments/audit_triviaqa_labels.py` implement a deterministic, blinded and resumable manual audit of the D29 exact-match labels on the 500-question development pilot. The protocol is `docs/LABEL_AUDIT_PROTOCOL.md`, version `triviaqa_label_audit_v1`, seed `secondlook-triviaqa-label-audit-v1`. The audit measures the quality of the exact matcher's labels. It is not a model evaluation, and it changes no stored analysis, automatic label or labelling policy.
- **Selection:** 80 items in four mutually exclusive strata, built from the pilot JSONL, the evaluation ledger and the authoritative analysis store. Every ledger row must first reproduce exactly from its stored analysis. Only `complete` analyses are eligible, and each is assigned in this order:
  - A `alias_overlap_incorrect`: all exact-incorrect records found by the D32 alias-token-overlap diagnostic (27 requested);
  - B `full_agreement_incorrect`: exact-incorrect, not A, `dominant_cluster_share == 1` and `cluster_count == 1` (25);
  - C `other_incorrect`: exact-incorrect, in neither A nor B (13);
  - D `exact_correct`: exact-correct (15).

  Within each stratum, candidates are ranked by the SHA-256 of canonical JSON of the selection version, seed, evaluation run ID, stratum and question ID, then by question ID. A short stratum keeps every eligible record and reports the shortfall; it is never filled from another stratum. Items are reviewed in a separate hash order that interleaves the strata. `audit_selection_id` hashes the version, seed, run ID, pilot digests, stratum definitions and requested counts, the ordering rules, and the ordered and membership digests of the selected IDs. The D32 audit queue is used only for a consistency check, because it shows automatic labels, strata and cluster values.
- **Blinding:** before a judgement is saved, the reviewer sees only the position and total, the question, the primary answer and the original usable aliases. The automatic label, the stratum and, for binary judgements, agreement with the exact label are revealed only after the decision has been written atomically and read back. The reveal never alters the stored decision.
- **Vocabulary:** `acceptable`, `unacceptable`, `ambiguous`, `cannot_determine`, with zero or more of 19 fixed reason codes and an optional one-line note of at most 280 characters. `ambiguous` and `cannot_determine` are never collapsed into binary labels. They differ from the contract's judge label `ambiguous` (`EXPERIMENT_CONTRACT.md` §3), which is still unused.
- **Storage:** the selection, the decisions and the counts-only summary are separate, git-ignored files under `artifacts/evaluation/`. Each decision records the selection and run IDs, the ordinal, the sequence, an opaque item ID, the question ID, a digest of the blinded content, the judgement, reason codes, note, UTC timestamp and tool version, plus the previous decision's digest and its own. Duplicates, content changes, a different selection or run, and edited or malformed histories are refused. `undo-last` removes only the latest decision. Questions, IDs, aliases, answers and judgements are never tracked.
- **Not available yet:** the predicted-risk and judge-path strata of `EXPERIMENT_CONTRACT.md` §9, because no calibrated risk score and no judge exist.
- **Reporting:** the strata oversample deliberately, so raw counts over the 80 items are not an unweighted estimate of the matcher's overall error rate. No naive overall percentage and no weighted estimate are computed. False positives (exact `correct`, human `unacceptable`) and false negatives (exact `incorrect`, human `acceptable`) are counted per stratum, next to the eligible population of each stratum.
- **Consequence:** the matching rule, containment matching and the pilot labels stay unchanged until the audit results have been reviewed and a new entry is recorded. Whether the pilot joins the training partition stays Open.

### D34 — Matching-rule sensitivity analysis; exact matching stays authoritative (2026-12-06)

- **Decision:** `secondlook.matching_sensitivity` and `experiments/analyze_matching_sensitivity.py` compare the production exact matcher with three predeclared whole-token containment candidates on the 500-record development pilot. Aggregate results are in `docs/MATCHING_SENSITIVITY.md`. Per-record results stay in a git-ignored file under `artifacts/evaluation/`.
- **Candidate rules** (all use the D29 normalization unchanged, tokenize only with `str.split()` on the normalized text, compare whole tokens only, validate aliases exactly as `match_answer_aliases()` does, and never match an empty prediction):
  - `exact_v1`: the production rule;
  - `forward_whole_token_containment_v1`: exact, or the alias token sequence occurs contiguously in the prediction;
  - `symmetric_whole_token_containment_v1`: exact, or contiguous containment in either direction;
  - `guarded_symmetric_whole_token_containment_v1`: exact always qualifies; otherwise symmetric containment only when the contained sequence has at least four Unicode alphanumeric characters and the longer sequence has at most three extra tokens.

  An exact alias, if any, is reported first, so exact-correct records keep the production matched alias. Otherwise the first qualifying alias in source order is reported.
- **Exact remains authoritative:** `nfkc_casefold_unicode_punctuation_articles_v1` exact equality is still the only correctness label. `match_answer_aliases()`, the stored analyses, the ledger labels and the audit decisions are unchanged. No correctness rule is selected by this entry.
- **Audit provenance:** the comparison uses the D33 audit, completed as an LLM-assisted exploratory review (positions 1–5 ChatGPT-assisted, positions 6–80 Claude-assisted). It is not human ground truth. Results are reported as agreement with LLM-assisted judgements, never as precision, recall or verified correctness. The strata oversample deliberately, so raw audit proportions are not error rates.
- **Development only:** inputs are the source-train pilot, its evaluation ledger and the ignored audit files, each checked against its expected run ID, selection ID or SHA-256 before use. No validation or test record is read, no model is loaded, and no threshold or combined model is fitted. AUROCs under candidate labels describe label-policy sensitivity, not feature selection.
- **Next step:** human review of the disagreements and uncertain cases is still required before any change to primary labels. Any adopted rule needs a new version and a new entry.

### D35 — Conservative tri-state correctness policy `exact_with_forward_containment_ambiguity_v1` (2026-12-06)

- **Decision:** `secondlook.correctness.assess_answer_correctness(prediction, aliases)` assigns `correct`, `incorrect` or `ambiguous` to one primary answer under policy `exact_with_forward_containment_ambiguity_v1`:
  1. the production exact matcher (D29) runs unchanged, and an exact match is `correct`; an exact alias takes priority over any earlier containment alias;
  2. otherwise, if the complete normalized alias token sequence occurs contiguously inside the normalized prediction (`forward_whole_token_containment_v1`), the label is `ambiguous` with reason `forward_containment_without_exact_match`;
  3. otherwise the label is `incorrect`.

  Exact matching is the only automatic route to `correct`. Normalization and alias validation come only from `match_answer_aliases()`, whose behaviour and serialization are unchanged.
- **Rejected:** reverse containment (prediction inside an alias) and the symmetric and guarded rules of D34. They relabelled more records, and on the LLM-assisted audit they labelled more unacceptable answers correct. Substring, fuzzy, synonym, embedding, NLI, judge and audit-decision labels are not used.
- **Meaning and treatment of `ambiguous`:** the deterministic rules cannot assign a sufficiently reliable binary label. It does not mean the question is ambiguous, the answer is half correct or the risk is 50%. Ambiguous records are counted and reported, get no binary target (`binary_target` returns `None`), are excluded from primary binary training targets, calibration, AUROC, Brier score and ECE, and are kept for sensitivity analysis and later manual or judge review.
- **Evidence:** the decision was made from development sensitivity evidence (D34) on the 500 source-train pilot records only. On the pilot the policy gives 133 `correct`, 18 `ambiguous` and 349 `incorrect`; `docs/CORRECTNESS_POLICY.md` has the aggregates, and the per-record results stay in a git-ignored file. The D33 audit used for cross-checks is an LLM-assisted exploratory review, not ground truth: most forward-contained answers were judged acceptable, but not all, which motivated exclusion rather than promotion. Genuine human review remains desirable.
- **Scope:** no source validation or test record was read; no model was run; neither pilot DuckDB file, the audit files nor `docs/PILOT_RESULTS.md` changed. Old pilot evaluation rows remain valid under their original exact-only schema. New training and calibration runs must record the correctness-policy version and use an evaluation schema that supports all three labels.

### D36 — Frozen experiment contract `secondlook_experiment_v1` and TriviaQA partitions `triviaqa_partitions_v1` (2026-12-06)

- **Decision:** the configuration for all training and calibration runs is frozen as `secondlook_experiment_v1` (`secondlook.datasets.partitions.frozen_experiment_config()`, also recorded in `data/manifests/triviaqa_partitions_v1.json`; a test checks every value against the live component defaults):
  - primary generation: Qwen/Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, bfloat16, prompt `concise_short_answer_v1`, greedy decoding, `max_new_tokens` 32, 5 next-token alternatives;
  - sampling: 5 samples, seed 0, temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.1, `max_new_tokens` 32;
  - token statistics: probabilities from raw logits, entropy over the full vocabulary (natural log), `vocab_tail_probability_mass` as a numerical diagnostic;
  - NLI and clustering: cross-encoder/nli-deberta-v3-small at `fa2804872c3b4bd748f38c0185cc85775361e735`, float32, `bidirectional_argmax_entailment_v1`, `ordered_complete_link_first_fit_v1`;
  - correctness: `exact_with_forward_containment_ambiguity_v1` (D35); the positive class is `incorrect`; `ambiguous` records get no binary target and are excluded from training targets, calibration and binary metrics;
  - `analysis_pipeline_version` stays `analysis_pipeline_v1`.
- **Feature roles:** seven candidate inputs, all non-entity: `mean_nll`, `negative_logprob_p10`, `mean_token_entropy`, `answer_token_count`, `sample_semantic_entropy`, `dominant_cluster_share` or its inverse `semantic_disagreement` (never both in one linear model), and `cluster_count`. The minimum selected-token probability is diagnostic or baseline only; truncation (`primary_is_truncated`, `truncated_sample_count`) is an operational flag; the tail mass is a numerical diagnostic. The final feature subset is **not** selected here; it is chosen later on the training partition only.
- **`entity_surprisal` deferred:** it is removed from v1 because no validated reference-free entity-span extractor exists, finding spans with the reference aliases would leak label information, and adding an unvalidated NER model would change the model and resource contract. Reintroducing it needs a new contract version and entry.
- **Partitions** (`triviaqa_partitions_v1`, algorithm `sha256_ranked_triviaqa_partitions_v1`, seed `secondlook-triviaqa-partitions-v1`, revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, configuration `unfiltered.nocontext`):
  - **training/development (8,000):** the 500 pilot records first, in pilot order (ordered digest `6553cf7f893a614fea9556e77e7b4a976588e2443481f44129896f0c3f859b43`, membership digest `32a66bebc5c9103e416be407202d8c8e5b021bd1f12771a22f131838c352f4df`), then the first 7,500 non-pilot source-train records in ranking order. The pilot joins training and appears nowhere else;
  - **calibration (4,000):** the next 4,000 records in the same ranking;
  - **reserve (75,622):** all remaining usable source-train records; only count and digests are recorded, and its content is not written;
  - **final test (11,313):** every usable source-validation record, in source order, not ranked or sampled;
  - **source test:** excluded; it has no answer aliases and is never read.
- **Ranking:** SHA-256 of the canonical JSON object `{algorithm_version, seed, dataset_revision, configuration, source_split, question_id}` (sorted keys, compact separators, UTF-8), ascending, then question ID. Question text, aliases, answer type, row position, `hash()` and random generators are not used.
- **Validation at build:** exact counts; no duplicate within a partition and no overlap across training, calibration, reserve and final test by question ID, exact question or conservative question key (`nfkc_casefold_whitespace_v1`); the pilot only in training; train partitions together equal the usable source train; final test equals the usable source validation; every record has at least one usable alias. All checks passed with zero overlaps.
- **Outputs:** canonical, atomically written, byte-deterministic JSONL for training, calibration and final test under the git-ignored `data/processed/triviaqa/<revision>/partitions_v1/`. A different existing file is replaced only with `--rebuild`. The tracked manifest holds counts, digests, hashes, configuration and provenance only: no question ID, question, alias, answer value or absolute path. `experiments/build_triviaqa_partitions.py verify` regenerates everything and requires identical bytes.
- **Untouched data:** calibration and final-test records have received no model inference. Final-test inference and evaluation happen only after the combiner, calibrator and state thresholds are frozen; any later re-run on the final test is reported as such.

### D37 — Resumable training-partition evaluation run (2026-12-07)

- **Decision:** the frozen `secondlook_experiment_v1` pipeline (D36) is run once over all 8,000 records of the `triviaqa_partitions_v1` training/development partition, in partition order, by `experiments/run_triviaqa_training.py` (`secondlook.partition_evaluation`, `secondlook.partition_evaluation_storage`). Every scientific setting comes from the frozen configuration and is checked against the live defaults before and after model loading; there are no command-line overrides for them. Calibration, final test, reserve and source test are refused before any file is opened.
- **Run identity:** the run ID is the SHA-256 of canonical JSON of the runner, run-schema and record-schema versions, the frozen experiment configuration, the training partition identity (version, algorithm, seed, source revision and configuration, ordered and membership digests, JSONL SHA-256, expected count 8,000, pilot-prefix digests), the full analysis configuration, the execution fingerprint, the correctness-policy and matching-rule versions, and the record limit (smoke runs only). Timings, timestamps, progress and local paths are excluded.
- **Persistence:** analyses go to a new ignored `AnalysisStore` (unchanged code); tri-state evaluations go to a new ignored ledger (`partition_evaluation_storage_v1`) whose rows hold the policy version, label, nullable binary target, nullable ambiguity reason, the complete assessment JSON, flattened token, semantic, primary-to-cluster, truncation and timing fields, and the authoritative canonical record JSON; every indexed column is re-checked against that JSON on read. SQL is static and parameterized; rows are written once (no `INSERT OR REPLACE`). The pilot databases and reports are not modified.
- **Resume:** before each record the expected analysis ID is derived; a committed evaluation is skipped; otherwise a stored training analysis with that ID is reused or the analyzer runs once and the result is saved; the evaluation is committed in its own transaction and progress counts only committed records. A lock file with process metadata prevents a second runner; a stale lock is never removed automatically and no process is ever signalled.
- **Reproducibility prefix:** the first 500 training records are the pilot. Each recomputed analysis must equal the stored pilot analysis with the same analysis ID in every non-timing field, and its tri-state output must equal the stored correctness-policy artifact; the run stops before record 500 otherwise.
- **Labels:** `exact_with_forward_containment_ambiguity_v1` (D35). `ambiguous` and `cant_tell` records have no binary target and are excluded from binary metrics; correct is 0, incorrect is 1.
- **Scope:** development/training data only. No feature subset, combiner, calibration or threshold is selected or fitted; single-feature AUROCs are diagnostics. Calibration and final-test records receive no inference. `analysis_pipeline_version` is unchanged because the live pipeline is unchanged. Aggregate results: `docs/TRAINING_RUN_RESULTS.md`.

### D38 — Training-only combiner-selection protocol `triviaqa_combiner_selection_v1`, frozen before any fit (2026-12-07)

- **Decision:** feature-set and hyperparameter selection for the risk combiner follows `docs/COMBINER_PROTOCOL.md`, implemented in `secondlook.combiner`, `secondlook.combiner_selection` and `experiments/select_triviaqa_combiner.py`. The protocol ID `b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4` hashes every frozen choice; the code refuses to run if it differs. The protocol was frozen and tested on synthetic data only, before any fit on real data: no real folds, out-of-fold predictions, metrics or fitted parameters exist, and no method has been selected.
- **Partition roles:** model and hyperparameter selection use the training partition only; Platt scaling and state thresholds use the calibration partition only; the final test is evaluation only, with no fitting or selection. The runner reads only the tracked manifest's training entry and the completed D37 training ledger, opens no partition JSONL file and has no option for any other partition or store.
- **Population:** the 7,771 determinate records of D37 run `e0f05a53…be195` (2,193 correct, 5,578 incorrect); the 229 ambiguous records (and any can't-tell record) are excluded from folds, scaling, fitting and binary metrics. Incorrect is the positive class. Counts, digests, field identities and finiteness are checked before fitting.
- **Methods:** S1 (best single candidate input, chosen inside each training fold), semantic-only (`sample_semantic_entropy`, `semantic_disagreement`, `cluster_count`), token-only (`mean_nll`, `negative_logprob_p10`, `mean_token_entropy`, `answer_token_count`) and combined (all seven). `semantic_disagreement` represents the affine pair; `dominant_cluster_share` is never a model input. The minimum selected-token probability is a separate diagnostic baseline, never eligible for S1, selection or deployment. No transforms; z-standardization fitted inside every fit only.
- **Model:** scikit-learn 1.9.1 `StandardScaler` + L2 `LogisticRegression` (`newton-cholesky`, `l1_ratio=0`, tol 1e-8, max_iter 100, unpenalized intercept; scikit-learn's objective mean log loss + ‖w‖²/(2Cn)), C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, float64, warnings (including `ConvergenceWarning`) are failures, one BLAS thread.
- **Design:** deterministic label-stratified 5 × 5 nested cross-validation (`sha256_label_stratified_folds_v1`, seed `secondlook-combiner-selection-v1`); inner selection by mean fold log loss, ties within 1e-12 to the smaller C, then the earlier input. Primary metric out-of-fold AUROC; secondary AUPRC with prevalence, log loss and Brier score; descriptive selective accuracy. Paired question-level bootstrap, 2,000 resamples, PCG64 seeded from `secondlook-combiner-bootstrap-v1`, 95% percentile intervals.
- **Useful improvement and selection:** a more complex method usefully improves on a simpler one when ΔAUROC ≥ 0.005, the paired 95% lower bound of ΔAUROC > 0 and Δlog-loss ≤ 0. With complexity order S1 < semantic-only < token-only < combined, the selected method is the most complex method that usefully improves on every simpler method (S1 if none); combined is selected only if it improves on all three. All 64 outcome combinations are tested.
- **Freezing:** all four methods are refitted on all eligible records (C and the S1 input chosen by 5-fold CV on the outer folds) and frozen as tracked artifacts under `data/combiners/triviaqa_combiner_selection_v1/`, so each can later get its own calibration-partition Platt scaling and final-test comparison; only the selected method is the deployment candidate. Per-record outputs with question IDs stay ignored under `artifacts/combiner/`. Artifacts hold only versions, digests, feature order, scaler and model parameters, C, class order, solver configuration and package versions, with a content hash.
- **Dependencies:** `scikit-learn==1.9.1` installed into `.venv` only, bringing `scipy==1.17.1`, `joblib==1.6.0`, `threadpoolctl==3.8.0`, `narwhals==2.30.0` and `cloudpickle==3.1.3`; NumPy 2.4.6 was already present. Recorded in `requirements-analysis.txt`; `pip check` is clean. mypy ignores missing type information for `sklearn`, `scipy` and `threadpoolctl` only.
- **Limitations:** the single-feature AUROCs of the whole training partition were already reported (D37) and the pilot records informed the correctness policy (D35), so some optimism remains; out-of-fold probabilities are uncalibrated. `analysis_pipeline_version` is unchanged because inference outputs are unchanged.
- **Next:** run the protocol on the real training ledger (preflight, run, fresh-process verify) and record the result, the selected method and the four artifact hashes in a new entry before calibration is touched.

### D39 — Training-only combiner selection result: token-only is the deployment candidate (2026-12-07)

- **Run:** the frozen protocol `triviaqa_combiner_selection_v1` (D38, ID `b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4`) was executed unchanged by `experiments/select_triviaqa_combiner.py` (`preflight`, `run`, `report --write-doc`, fresh-process `verify`) on D37 run `e0f05a53a636f0d4901189cbfa3aae746975b68d662e494768c459513e4be195`: 8,000 records, 2,193 correct, 229 ambiguous, 5,578 incorrect, 0 can't tell; 7,771 eligible determinate records (eligible-data digest `89f2e54c560d02791515be9ee781ae12863ea2273c1816818a7fe14dcfa91f1c`). No fold, feature set, C grid, metric, bootstrap setting, improvement threshold or selection rule was changed after results were seen. The `report` subcommand and its `verify` check were added to render the aggregate document; they fit nothing and do not change the protocol definition or its ID.
- **Out-of-fold results (uncalibrated development outputs):** AUROC S1 0.8322 (input `negative_logprob_p10` in every outer fold), semantic-only 0.7717, token-only 0.8513, combined 0.8537; diagnostic minimum selected-token probability 0.8302 (never eligible). Incorrect prevalence 0.7178. Full tables: `docs/COMBINER_SELECTION_RESULTS.md`.
- **Frozen useful-improvement results:** combined > S1 yes; combined > semantic-only yes; combined > token-only **no** (ΔAUROC +0.00241 < 0.005, although its paired 95% interval [+0.00110, +0.00383] excludes zero and Δlog loss −0.00237 ≤ 0); token-only > S1 yes; token-only > semantic-only yes; semantic-only > S1 no.
- **Selection:** by rule `most_complex_method_improving_on_every_simpler_method_v1`, token-only is justified (usefully improves on S1 and semantic-only) and combined is not (no useful improvement over token-only), so the selected deployment candidate is **`token_only`**. Under the frozen rule the combined model does not add useful value. The decision follows only from the six booleans; no near miss was reinterpreted.
- **Frozen artifacts** (`data/combiners/triviaqa_combiner_selection_v1/`, each final model fitted on all 7,771 eligible records; content hash `artifact_sha256` / SHA-256 of the file bytes):
  - `single_feature.json` (`negative_logprob_p10`, C 1): `ce9bf16ea1d5ccd43da1f014e69f24a17220f2700261f298ee94d0dc6e883fc3` / `3f4c70d4fd1bc02df346134e4296b1816f9a2529c3620eb078ab302710cac57f`
  - `semantic_only.json` (C 10): `bacc4a3e40ad05e33e2a93b45eb3df3288f1087d84b2b85a2b3cfe263db41f30` / `83c94bed2cff1712f1649f60cc36220b748066bb15e376881781fc344ea90940`
  - `token_only.json` (C 10, **deployment candidate**): `81965012ad8d87ff6d2dc817565804873e24ae5122eb0cacfc311537ea38f646` / `0dfb35e347bb5139614d3709fd296899a2e891216cd24b54472ba1f3350377d7`
  - `combined.json` (C 10): `9de379174148d7903d0dfebc25e30b9b5a264d839161de85e9d2069cff118b0a` / `025499cb7da74320928ac52665c409056642ac7cd28f2e79b2011f4e843c6131`

  Calibration code must refuse to start unless each artifact validates and matches these hashes. All four stay frozen for independent calibration-partition Platt scaling and final-test comparison; only token-only is the deployment candidate.
- **Verification:** fresh-process `verify` regenerated the out-of-fold file, summary, four artifacts and the report byte-identically. An independent re-derivation with plain scikit-learn reproduced the outer folds, every inner choice, every out-of-fold score exactly (from fits that exclude the held-out fold), all metrics, the paired bootstrap intervals and the selection, and showed the stored parameters reproduce scikit-learn's probabilities. No network operation occurred, no inference model was loaded, protected inputs and the model-cache listing were unchanged, and the selection run opened no calibration, final-test, reserve or source-test record.
- **Scope and limitations:** training/development evidence only. No Platt scaling was fitted, no state threshold was chosen, and the calibration and final-test partitions have received no inference. The residual optimism noted in D38 applies. Per-record outputs with question IDs stay ignored under `artifacts/combiner/`.
- **Next:** calibration-partition inference and per-method Platt scaling, under a separately approved plan.

### D40 — Calibration protocol, state policy and final-test plan, frozen before calibration inference (2026-12-08)

- **Decision:** calibration-partition Platt scaling, the token-only state thresholds and the final-test analysis follow `docs/CALIBRATION_PROTOCOL.md` (`triviaqa_calibration_v1`, ID `88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9`, state policy `triviaqa_state_policy_v1` / `fixed_sequence_clopper_pearson_v1`) and `docs/FINAL_TEST_PLAN.md` (`triviaqa_final_test_plan_v1`, ID `fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c`). Implemented in `secondlook.calibration`, `secondlook.state_policy`, `secondlook.final_test_plan`, `experiments/run_triviaqa_calibration.py` and `experiments/calibrate_triviaqa_combiners.py`; the code refuses to run if either ID differs. Frozen and tested on synthetic data only: no calibration or final-test record has been analyzed, no real calibrator has been fitted, no threshold selected, and no real calibration artifact exists.
- **Platt scaling:** input is each frozen D39 combiner's raw logit z (`secondlook.combiner.artifact_logit`); incorrect = 1. One calibrator each for S1, semantic-only, token-only and combined; the minimum-probability diagnostic is not calibrated. Unpenalized MLE (`C = inf`, `newton-cholesky`, tol 1e-10), no smoothing or standardization, one BLAS thread, warnings are errors. Fail closed on fewer than 50 records per class, non-finite values, separation by z, non-convergence or slope < 0.0001. The final calibrator is fitted on all determinate calibration records. With a positive slope, calibration changes probability interpretation, not AUROC or any ranking.
- **Cross-fitting:** deterministic label-stratified 5 folds (`sha256_label_stratified_folds_v1`, seed `secondlook-calibration-crossfit-v1`), the same for every method, for diagnostics only. Any fold failure stops the run; no in-sample probability is reported as evidence. Ambiguous and can't-tell records never enter fitting, thresholds or metrics; can't-tell records are counted by stage and reason; truncated primaries are scored and flagged.
- **States:** `consistent` "Consistent — lower risk", `uncertain` "Uncertain", `high_risk` "High risk — verify", `not_assessed` "Can't tell". `not_assessed` exactly when the analysis did not complete; every complete analysis gets exactly one of the other three. The "malformed/too-short output" route to Can't tell is removed: a complete but truncated or short answer is scored normally. Thresholds exist for token-only only (the D39 deployment method, which calibration results cannot change); the other methods are calibrated for descriptive comparison.
- **Threshold rule:** on token-only z over determinate records (n), two one-sided Clopper–Pearson families at α 0.025 each (Bonferroni joint 95%), each tested in fixed grid order, stopping at the first failure, never relaxed. Consistent: guarded group `z ≤ t_low` and `dominant_cluster_share == 1.0`, requested guarded coverage 2.5%–50.0% in 0.5-point steps (size ⌈c·n⌉, ties included, repeated groups tested once), pass when the upper bound ≤ 0.25. High risk: `z ≥ t_high`, coverage 5%–90% in 1-point steps, pass when the lower bound ≥ 0.90, and `t_high > t_low`. A state whose first candidate fails, or that cannot reach its first required size, is empty. The bounds are group-level under sampling and exchangeability assumptions: they do not say an individual lower-risk answer is correct or a high-risk answer is wrong, and promise nothing about future questions.
- **Metrics:** AUROC, AUPRC with prevalence, Brier, log loss, ECE with 10 equal-mass bins (primary) and 10 equal-width bins (secondary), reliability tables with Wilson intervals, selective accuracy and risk at 5%–100% coverage; 2,000 paired bootstrap resamples (PCG64, `secondlook-calibration-bootstrap-v1`, 95% percentile); all six method pairs, descriptive.
- **Final-test plan:** evaluation only, single run, the frozen calibrators and policy checked by hash before any final-test file is opened, primary endpoint token-only calibrated AUROC, equal-mass ECE, Brier and log loss, its own bootstrap seed (`secondlook-final-test-bootstrap-v1`), and a complete ten-section report layout frozen now. Any change after results is reported as post-test analysis. OOD evaluation is a later phase.
- **Artifacts and links:** calibrators under `data/calibrators/triviaqa_calibration_v1/<method>.json` and the policy at `data/state_policies/triviaqa_state_policy_v1.json`, canonical JSON with self-hashes, no IDs, questions, aliases, answers, paths or timestamps. Calibrator → combiner, policy → token-only combiner and calibrator, and final-test inputs → protocol, calibrators, policy and plan ID are linked by content and file hashes. `.gitattributes` forces LF for combiner, calibrator, state-policy and manifest JSON (`core.autocrlf=true` produced a CRLF combiner in a fresh clone, which the hash check refuses); the rule left every tracked byte and recorded hash unchanged.
- **Partition access:** `secondlook.partition_evaluation` now uses an immutable rule table: training keeps its pilot prefix and its exact D37 run identity (regression-tested against the recorded identity); calibration is accepted only from `run_triviaqa_calibration`, without a pilot prefix; final test, reserve and source test are refused. Before authorization the final-test file is checked only by size and `mtime_ns`; runners log every file they open to an ignored access log. The 5A-2 partition-verification snapshot read the calibration and final-test JSONL bytes to compute hashes only: a process departure from this discipline, not leakage (no record was parsed, shown, analyzed or used for any choice).
- **Next:** Phase 5B-3 (calibration inference, then fitting and thresholds under this protocol, then a decision entry with the artifact hashes and thresholds) needs separate approval. `docs/CALIBRATION_RESULTS.md` is written only by that run.

### D41 — Calibration-partition result: four Platt calibrators and the token-only state thresholds (2026-12-08)

- **Run:** the frozen `secondlook_experiment_v1` pipeline was run once over all 4,000 `triviaqa_partitions_v1` calibration records by `experiments/run_triviaqa_calibration.py` (`preflight`, `run`, `report`, fresh-process `verify`, 17/17 checks): evaluation run `a9cda50bd6f32a52a3a8241d071aabc42545270c01b0ef88846e0387a89897a7`, one session, 1,571 s wall time (model load 9.9 s), peak RSS 2.27 GB, minimum available RAM 2.07 GB, peak VRAM 4.46 GB allocated / 4.79 GB reserved, 0 network attempts, model-cache digest unchanged. Before the run, training `verify` (20/20) and combiner-selection `verify` (12/12) passed and the calibration JSONL matched its manifest hash. Then the frozen protocol `triviaqa_calibration_v1` (D40, ID `88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9`) was executed unchanged by `experiments/calibrate_triviaqa_combiners.py` (`preflight`, `run`, `report --write-doc`, fresh-process `verify`, 10/10 byte-identical). No exploratory calibration sample was run; no protocol setting, target, alpha, grid, metric or deployment choice was changed after outputs were seen.
- **Population:** 4,000 records, all complete (0 can't tell); 1,065 correct, 128 ambiguous, 2,807 incorrect; 3,872 determinate records (eligible-data digest `44df162aa970449bccdf4a39e6b0c378c3844a6c7574c8f37c126537cbd46167`), incorrect prevalence 0.7249. 10 truncated primaries (2 ambiguous, 8 incorrect), scored normally. Ambiguous records were excluded from fitting, cross-fitted metrics and threshold selection.
- **Calibrators** (final fit on all 3,872 determinate records; every final and fold fit passed the fail-closed checks; slope / intercept; fold slope range):
  - S1: 1.0431 / 0.0167 (0.9994–1.0749)
  - semantic-only: 1.0792 / −0.0211 (1.0557–1.1136)
  - token-only: 1.0414 / 0.0358 (1.0087–1.0638)
  - combined: 1.0567 / 0.0264 (1.0249–1.0800)
- **Cross-fitted metrics (calibration-development evidence, 95% paired-bootstrap intervals in `docs/CALIBRATION_RESULTS.md`):** AUROC S1 0.8376, semantic-only 0.7856, token-only 0.8576, combined 0.8628; equal-mass ECE 0.0304, 0.0119, 0.0099, 0.0125; Brier 0.1402, 0.1531, 0.1326, 0.1299; log loss 0.4334, 0.4637, 0.4082, 0.4022. Combined minus token-only ΔAUROC is +0.00524 [+0.00319, +0.00738] here. That comparison is descriptive only: the deployment method stays `token_only` (D39), and this result is not a reason to revisit it.
- **Thresholds (`fixed_sequence_clopper_pearson_v1`, token-only raw logit z, n = 3,872):**
  - `consistent`: t_low = −0.7463451139679005 (calibrated P(incorrect) 0.3227 at the threshold). 18 candidates passed and the 19th (115 per mille, size 446, 95 incorrect, upper bound 0.2540) failed. Accepted group: 110 per mille requested, 426 guarded records (0.1100 of determinate), 85 incorrect, observed error 0.1995, one-sided 97.5% upper bound 0.2407 ≤ 0.25: target met on the calibration partition.
  - `high_risk`: t_high = 0.9114991776084105 (calibrated P(incorrect) 0.7281). 54 candidates passed and the 55th (59%, size 2,285, 2,083 incorrect, lower bound 0.8992) failed. Accepted group: 58% requested, 2,246 records (0.5801 of determinate), 2,056 incorrect, observed error 0.9154, one-sided 97.5% lower bound 0.9031 ≥ 0.90: target met on the calibration partition.
  - Neither state is empty; t_high > t_low; no ties crossed a boundary and no repeated group occurred.
- **States on the calibration partition (all 4,000 records):** consistent 429 (426 determinate, 3 ambiguous), uncertain 1,242 (1,200 determinate, 42 ambiguous, observed error 0.5550), high risk 2,329 (2,246 determinate, 83 ambiguous, 10 truncated), not assessed 0.
- **Frozen artifacts** (content hash `artifact_sha256` / SHA-256 of the file bytes; canonical LF JSON; each calibrator linked to its D39 combiner, the protocol and both run IDs; the policy linked to the token-only combiner and calibrator):
  - `data/calibrators/triviaqa_calibration_v1/single_feature.json`: `e6fd2156dd1485a74cf84f9eadf455a247afc6756056784f707bd20738df9c08` / `13342a1cd3b7f95bacae1e0c582aba72206fbb587a74d23a12357466b97457aa`
  - `data/calibrators/triviaqa_calibration_v1/semantic_only.json`: `e93a605280d2aac361502dd789d057dea27d1e9b19aea1da033a2b0c531fe8b2` / `0b0622b4d988c11c339c83b8ad099ba11b78469d0e01b50ffee47536a64d01bf`
  - `data/calibrators/triviaqa_calibration_v1/token_only.json`: `18b2fef438f391fb764891115166068fd86777a8c4f62c918f6ac30a99e50fbc` / `1ac94b7806dddffb0d0c667dc449916bfb8d800e4592b56ca8c2ed7b36f1ee8b`
  - `data/calibrators/triviaqa_calibration_v1/combined.json`: `564a9ce9c841c2a861002bb01ac48524b900f3ccae102415f32adac89f3c6cab` / `521d3f786a68325afa574db49f7eb417832ddd57435743cd16adb8c71973e1fb`
  - `data/state_policies/triviaqa_state_policy_v1.json`: `872a061d182238c83304192aa0c83953936cf667682da8d8791810dfb6260af5` / `f79802d125c551867e2b114e1755cd6045c74b5b5f5f96b5a1fee7ecd8912598`

  These are the values `secondlook.final_test_plan.check_final_test_inputs` must be given. The final-test plan ID `fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c` is unchanged.
- **Verification:** an independent scratch re-implementation (numpy, SciPy and scikit-learn; 65/65 checks) reproduced:
  - the ledger identity and calibration-only membership;
  - the raw logits (largest difference 1.8e-15);
  - the folds;
  - every cross-fitted probability from fits that exclude the held-out fold;
  - the final parameters and scikit-learn probabilities;
  - all metrics;
  - both fixed-sequence traces exactly (on the stored z; on its own z, the same groups with thresholds within 1e-12);
  - every record's state.

  The access log lists only the tracked manifest and the calibration JSONL. The final-test file, the source validation file and the source test file were checked by size and `mtime_ns` only and are unchanged. All 44 pre-existing protected files are byte-identical.
- **Report change:** `render_report` (presentation only; not part of the protocol definition or its ID; it fits nothing) was extended before the report was committed. It now adds the complete fixed-sequence traces, requested and achieved coverage, explicit target-met statements, equal-width reliability tables, selective tables for every method, cross-fit intercept ranges and more precise caveat wording.
- **Limitations:**
  - These are calibration-development results, and no final-test result exists.
  - Both accepted bounds sit just inside their targets (0.2407 vs 0.25; 0.9031 vs 0.90), as the fixed-sequence rule is designed to do. The final test may fail to reproduce them.
  - The bounds are group-level under binomial sampling and exchangeability assumptions. They do not show that any individual answer is correct or wrong.
  - With a 72% incorrect prevalence for this model on TriviaQA, `high_risk` covers 58% of determinate answers, and about one in five `consistent` answers was labelled incorrect.
  - Labels are automatic. ECE bootstrap intervals hold the cross-fitted probabilities fixed, and equal-mass ECE is biased upward.
- **Next:** final-test inference and evaluation under `FINAL_TEST_PLAN.md`, only with separate approval.

### D42 — Final-test executor frozen before any final-test inference (2026-12-08)

- **Decision:** the final test will be run and evaluated only by the executor `triviaqa_final_test_execution_v1` (`docs/FINAL_TEST_EXECUTION.md`, ID `a61df2c473c96d3724f0aa792eef807c44509877ea69c63bca80aa20f3bd5a83`), implemented in `secondlook.final_test`, `secondlook.final_test_report` and `experiments/run_triviaqa_final_test.py`. It implements `triviaqa_final_test_plan_v1` unchanged: the plan ID `fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c`, the calibration protocol ID, the D39 combiners, the D41 calibrators and the D41 state policy are all unchanged and bound by hash.
- **Status:** implemented and tested on invented synthetic data only. The final test is unopened and unrun: no final-test record has been read, analyzed or labelled, the final-test JSONL and the source validation Parquet were not opened or hashed in this phase (size and `mtime_ns` only), and no final-test result exists. Nothing was fitted, and no threshold, state, metric, bin, bootstrap setting or report layout changed.
- **Plan clarifications** (recorded here and in the executor definition, so the plan ID is unchanged):
  1. incorrect prevalence and the diagnostic's AUROC and AUPRC get 95% percentile intervals from the same 2,000 frozen-seed resample index vectors as every method metric; every other interval is exactly that of `calibration.bootstrap`;
  2. the figures are three hand-written deterministic SVG files under `docs/figures/final_test/`: one reliability diagram per binning scheme (four method panels, Wilson intervals, bin counts) and one selective-risk figure with four lines;
  3. the state table's one-sided bound column shows the upper bound for `consistent`, the lower bound for `high_risk`, and "n/a (no promise)" for `uncertain` and `not_assessed`.
- **Run identity:** `partition_evaluation.run_config` with the final-test identity from the tracked manifest, the analysis configuration, the execution fingerprint, the frozen experiment configuration, `record_limit` None and a `final_test_binding` (executor, plan and protocol IDs, every artifact hash, the final-test expectation, the calibration run ID); run ID = SHA-256 of its canonical JSON. The binding is added only for the final test: the training run `e0f05a53…be195` and the calibration run `a9cda50b…97a7` recompute exactly from their stored configurations, and synthetic golden tests pin both loaders' identities and run IDs.
- **Partition access (changes the D40 loader rule for the final test only):** the final test is now loadable, but only by `run_triviaqa_final_test` and only with an authorization from `secondlook.final_test.authorize`. That requires the frozen IDs, the pinned package versions, every artifact and hash link, the frozen manifest entry, the final-test file size (metadata only), no conflicting ledger run, the network guard and the exclusive lock held by the process. The real final-test entry is refused with any other inputs. The loader re-checks the authorization on each call. Reserve and source test stay refused for every caller. Training, calibration and selection code paths cannot load the final test. A guard against accidental use, not a security boundary. `CALIBRATION_PROTOCOL.md` §9 describes the loader as it was during calibration and is left unchanged.
- **Execution rules:** write-once and resumable (no row replacement); a stale lock is never removed by the runner; no record limit, path, partition or setting option; every opened file logged; failures kept as `not_assessed` with stage and reason; `report` refuses until all 11,313 ordinals are resolved and never replaces a different file; `verify` recomputes everything in a fresh process with every fitting and threshold-selection function disabled and requires byte-identical outputs.
- **Next:** Phase 6B (final-test inference, report, verification, `docs/FINAL_TEST_RESULTS.md`, the figures and a results decision entry) needs separate approval.

### D43 — Final-test result: the frozen pipeline on the untouched TriviaQA final test (2026-12-08)

- **Run:** the single primary final-test evaluation. The frozen `secondlook_experiment_v1` pipeline was run once over all 11,313 records of the `triviaqa_partitions_v1` final test (source validation, untouched until this run) by the executor `triviaqa_final_test_execution_v1` (D42, ID `a61df2c473c96d3724f0aa792eef807c44509877ea69c63bca80aa20f3bd5a83`) through `experiments/run_triviaqa_final_test.py` (`preflight`, `run`, `report`, fresh-process `verify`). Final-test evaluation run `112a6a6c8bae4b4cab626b6b88e69c3ba10d9aa35cdaf1d24d432d891e43c58e`. Plan `triviaqa_final_test_plan_v1` ID `fc4dea5074bef704718de1d30b883393998237c2d05e7935e4444944945e1f7c`, calibration protocol ID `88fd3d02be063ec5464227ea22ad13bf9468ebc27597d91d53cc286a09db3eb9`, combiner protocol ID `b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4`, calibration run `a9cda50bd6f32a52a3a8241d071aabc42545270c01b0ef88846e0387a89897a7`. The plan ID is the D40 value and the plan received no change: the D42 clarifications (prevalence and diagnostic intervals, figures, bound column) live in the executor definition. The four D39 combiners, the four D41 calibrators and the D41 state policy were checked by content hash and file SHA-256 before the final-test file was opened (values in D39, D41 and section 1 of `FINAL_TEST_RESULTS.md`); all are byte-identical after the run.
- **Before opening:** training `verify` 20/20, combiner-selection `verify` 12/12, calibration runner `verify` 17/17, calibration fitting `verify` 10/10; final-test `preflight` OK (opened only the manifest and the nine artifacts; final-test file checked by size and `mtime_ns`; outputs ignored; no lock or other runner; models cached; 1,465 tests, Ruff, format and strict mypy clean). The final-test JSONL was then opened only by the authorized runner, which checked its size and SHA-256 against the tracked manifest before any inference. Source validation and source test Parquet files were never opened (size and `mtime_ns` unchanged).
- **Operation:** one process, one session, one lock; 11,313 analyses run, 0 reused, 0 can't tell; 0 network attempts; model-cache digest `8bc7e01b3c07e6a9fdc382fb8afcee011e8d29e2d3b8442fdfe8b790d26659a7` unchanged. Session wall time 19,819 s, of which about 7,826 s was a Windows Modern Standby suspension (idle timeout, 19:05 to 21:15 local time) during which the process was frozen at record 8,800 and then continued in the same process with the same run ID; active time about 11,993 s. Model load 19.5 s. Peak RSS 4.68 GiB, peak VRAM 4.67 GiB allocated / 6.12 GiB reserved, minimum available system RAM 0.49 GiB (much lower than the calibration run's 2.07 GiB; no failure resulted).
- **Population:** 11,313 records, all complete; 3,084 correct, 305 ambiguous, 7,924 incorrect, 0 can't tell; 11,008 determinate; incorrect prevalence 0.7198 [0.7116, 0.7279]. 27 truncated primaries (3 ambiguous, 24 incorrect), scored normally. Answer types: WikipediaEntity 9,768, FreeForm 1,109, Numerical 402, Range 34. Ambiguous records are excluded from every binary metric.
- **Primary endpoint (token-only, calibrated; 95% paired bootstrap, 2,000 resamples, seed name `secondlook-final-test-bootstrap-v1`):** AUROC 0.8596 [0.8525, 0.8668]; equal-mass ECE 0.0158 [0.0121, 0.0235]; Brier 0.1320 [0.1282, 0.1355]; log loss 0.4087 [0.3985, 0.4187].
- **All methods (AUROC; AUPRC; Brier; log loss; ECE equal-mass; ECE equal-width):**
  - S1 (`negative_logprob_p10`): 0.8403; 0.9271; 0.1408; 0.4348; 0.0308; 0.0285
  - semantic-only: 0.7856; 0.8812; 0.1558; 0.4709; 0.0223; 0.0113
  - token-only (deployment): 0.8596; 0.9386; 0.1320; 0.4087; 0.0158; 0.0160
  - combined: 0.8626; 0.9398; 0.1306; 0.4053; 0.0188; 0.0197
  - minimum-probability diagnostic (uncalibrated, never eligible): AUROC 0.8396 [0.8317, 0.8474], AUPRC 0.9265 [0.9211, 0.9315]

  Intervals for every value are in `FINAL_TEST_RESULTS.md` §4.
- **Paired comparisons (descriptive; ΔAUROC, more complex minus simpler):** combined − S1 +0.0222 [+0.0186, +0.0258]; combined − semantic-only +0.0770 [+0.0712, +0.0829]; combined − token-only +0.0030 [+0.0018, +0.0042]; token-only − S1 +0.0193 [+0.0159, +0.0228]; token-only − semantic-only +0.0740 [+0.0674, +0.0808]; semantic-only − S1 −0.0548 [−0.0609, −0.0485]. Combined is slightly better than token-only on AUROC, AUPRC, Brier and log loss (intervals exclude zero) and slightly worse on both ECEs (equal-mass interval includes zero). This does not replace token-only: the deployment method was fixed by D39 before calibration and test, and the final test selects nothing.
- **Answer states (token-only, D41 thresholds unchanged: t_low = −0.7463451139679005, t_high = 0.9114991776084105):**
  - `consistent` "Consistent — lower risk": 1,249 records (1,240 determinate, 0.1126 of determinate; 1,013 correct, 227 incorrect, 9 ambiguous); observed error 0.1831, Clopper–Pearson 95% [0.1619, 0.2057]; one-sided upper bound 0.2057 ≤ 0.25: **promise met**.
  - `uncertain` "Uncertain": 3,414 records (3,328 determinate, 0.3023; 1,479 correct, 1,849 incorrect, 86 ambiguous); observed error 0.5556 [0.5385, 0.5726]; no promise.
  - `high_risk` "High risk — verify": 6,650 records (6,440 determinate, 0.5850; 592 correct, 5,848 incorrect, 210 ambiguous; 27 truncated); observed error 0.9081 [0.9008, 0.9150]; one-sided lower bound 0.9008 (0.90075) ≥ 0.90: **promise met, by a margin of under 0.001**.
  - `not_assessed` "Can't tell": 0.
- **Comparison with calibration (descriptive):** token-only AUROC 0.8596 here vs 0.8576 cross-fitted on calibration; equal-mass ECE 0.0158 vs 0.0099; consistent bound 0.2057 vs 0.2407; high-risk bound 0.9008 vs 0.9031.
- **Tracked outputs** (generated by `report`, regenerated byte-identically by `verify`; SHA-256):
  - `docs/FINAL_TEST_RESULTS.md`: `42b129780413c69e22f7ffa0fb1b3bda6b5b40b1528e258a91cc553f3df0979f`
  - `docs/figures/final_test/reliability_equal_mass.svg`: `a619c194e163a61dac86e3e241062581409a109a574b45c32b7f1a17551a8a6c`
  - `docs/figures/final_test/reliability_equal_width.svg`: `758eda59f7289e3786022146db60816ec06c9e18f89d75756a645a6903229cb2`
  - `docs/figures/final_test/selective_risk.svg`: `85c504a69e442b5b668dacd3da45c72ef10209cd97b4ea4e7c4a081d21d41b05`
- **Verification:** fresh-process `verify` 26/26, including byte-identical regeneration of the summary, scores, report and figures with every fitting and threshold-selection function disabled, reproduction of every evaluation and label from its stored analysis, and an access log holding only the authorized inputs. An independent scratch re-implementation (duckdb, numpy, SciPy and scikit-learn; no project imports; 81/81 checks) reproduced the run identity, ordered and membership digests, disjointness from every training and calibration question ID, every raw logit and calibrated probability exactly, every state, every point metric, reliability row and selective row, all paired and unpaired bootstrap intervals including prevalence and diagnostic intervals (largest difference 8e-15), the state table and both promise outcomes, and found no question ID in the tracked outputs. All 37 other pre-existing protected files are byte-identical; the calibration access log gained one line from the pre-opening calibration `verify`.
- **Departures and disclosures:**
  - The run was suspended by Modern Standby for about 2 h 10 min and resumed in the same process. No row was replaced, no second runner started and nothing was repaired. Afterwards, a separate helper process asked Windows to keep the system awake while the runner was alive (`SetThreadExecutionState`; no power setting changed). It ended with the runner.
  - Throughput was about 40–70 records/min before the suspension and 135–175 records/min after it. The cause was not investigated; it is operational only, and outputs were verified.
  - The runner's progress lines print interim label counts. These were removed from the monitoring log at write time, so no interim label, metric or example was viewed. The runner's code was not changed.
  - No post-test analysis was performed, no record was removed or inspected, and no rerun occurred.
- **Interpretation:**
  - This is the untouched in-distribution final test. Token-only was selected on training before calibration and test. Probabilities were calibrated, and thresholds selected, on the calibration partition only.
  - SecondLook's risk is an uncertainty signal, not factual verification. Agreement between samples is not correctness: 227 of 1,240 determinate `consistent` answers were labelled incorrect.
  - The state bounds are group-level under sampling and exchangeability assumptions; they say nothing certain about an individual answer.
  - Labels are automatic and have known limits. For example, only 17 of 1,109 FreeForm questions were labelled correct, which likely reflects exact matching on free-form references as well as model errors. Ambiguous records are excluded from binary metrics.
  - Qwen2.5 may have seen TriviaQA during pretraining. No out-of-distribution claim exists yet. S1, semantic-only and combined are frozen descriptive comparisons, and the minimum-probability feature remains diagnostic only.
- **Next:** not started. Possible later phases, each needing its own approval: OOD evaluation (TruthfulQA, science QA), a genuine human label audit, the API and the frontend. Any later final-test run must be reported as a rerun.

### D44 — Local application and API contract frozen before backend implementation (2026-12-09)

- **Decision:** Phase 7A turns the frozen engine into a local application backend. The API (`docs/API_CONTRACT.md`) and the wording and data requirements for the future frontend (`docs/UI_BEHAVIOUR.md`) are frozen before implementation. No experiment, model configuration, combiner, calibrator, threshold, state rule or scientific result changes.
- **Product shape:** local only, bound to `127.0.0.1`; non-loopback serving is refused with no override. One process and one Uvicorn worker. Models load once, offline, in a background thread at startup; importing the application loads nothing. Routes: `GET /v1/health`, `GET /v1/ready`, `GET /v1/about`, `POST /v1/analyze`, `GET /v1/history`, `GET`/`DELETE /v1/history/{record_id}`, `DELETE /v1/history?confirm=delete-all`. The state is the primary output and the calibrated risk is secondary.
- **Concurrency:** one analysis at a time behind a non-blocking lock; a second request gets 409 `analyzer_busy`. No queue, WebSocket or server-sent events. No request timeout: a running CUDA generation cannot be stopped safely, so the application never returns while inference continues in the background.
- **Live risk:** a torch-free engine module `secondlook.live_risk` applies the D39 token-only combiner, the D41 token-only Platt calibrator and the D41 thresholds, loaded from fixed paths and checked by file SHA-256 and content hash. A `cant_tell` analysis gets no risk. A complete analysis whose risk cannot be computed becomes the application state `not_assessed` with reason `risk_failure`; the engine result is not rewritten. A parity check compares it with the stored calibration outputs.
- **Relationship helper:** the private primary-to-cluster classifier in `partition_evaluation` moves unchanged into the torch-free module `secondlook.primary_relationship` (not `clustering`, which imports torch through `nli`; the experiment scripts' `--help` must stay torch-free). Experiment outputs must stay byte-identical.
- **Result schema:** a curated `secondlook.app_result.v1`, not `AnalysisResult.to_dict()`. It keeps engine field names and drops prompt token IDs, rendered prompts, sample token IDs, raw NLI pair records and operating-system details. It never contains a path, a correctness label, a reference answer or a partition membership.
- **History:** opt-in per request, a separate DuckDB file (default `artifacts/app/secondlook_app.duckdb`, git-ignored, `SECONDLOOK_APP_DB` overrides), newest 200 records kept, canonical JSON re-hashed and re-validated on read, new record ID per save, no replace. It refuses any existing file holding other tables and any path inside an experiment output directory. Delete-all checkpoints but is not secure erasure. Questions are stored as plain text.
- **Evaluation context:** the backend serves the D43 state counts and derived observations ("about 18%" of labelled consistent answers were labelled incorrect; "about 9%" of labelled high-risk answers were labelled correct) from constants tested against `docs/FINAL_TEST_RESULTS.md`; the frontend must not hard-code them.
- **Web protections:** trusted `Host` (`127.0.0.1`, `localhost`), no CORS, `application/json` required on `POST`, a 16 KiB body limit, a restrictive same-origin Content-Security-Policy, `nosniff`, `no-referrer`, `no-store`, no `Server` header. The CDN-loading documentation pages are disabled.
- **Offline and telemetry:** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY` and `OTEL_SDK_DISABLED` are set before loading, models load with `local_files_only`, and the server process installs an audit hook that refuses any socket or HTTP connection to a non-loopback address.
- **Dependencies (approved for this phase, current stable on PyPI on 2026-12-09):** `fastapi==0.165.2`, `starlette==1.10.0`, `pydantic==2.14.4` (already installed with `pydantic-core==2.50.5`), `uvicorn==0.56.0` without extras, and, for tests, nothing new: Starlette 1.10's `TestClient` uses `httpx2==2.18.0`, which was already installed as a dependency of `huggingface_hub` (`httpx==0.29.0` was installed, found unused by the test client and uninstalled again). Since 0.142.0, FastAPI requires `opentelemetry-api`; it installs `opentelemetry-api==1.46.1`, which is an API without an SDK or exporter. No FastAPI version without it is recent enough to pair with Starlette 1.10.0 (the last, 0.141.1, predates Starlette 1.4). The application constructs FastAPI with every native telemetry option off, including automatic configuration from the environment, and tests check that no OpenTelemetry SDK is installed. Nothing else was installed or upgraded; no frontend dependency.
- **Not in this phase:** the React frontend, a public replay bundle, out-of-distribution evaluation and deployment.

### D45 — Local application backend implemented and verified (2026-12-09)

- **Decision:** the Phase 7A backend is implemented as frozen in D44 (`docs/API_CONTRACT.md`): `secondlook.primary_relationship`, `secondlook.live_risk` and the `secondlook.app` package (settings, loopback network guard, runtime, curated result builder, history store and the FastAPI server, which is the only module that imports FastAPI). Run with `python -m secondlook.app`. No experiment, model configuration, combiner, calibrator, threshold or state rule changed, and no final-test inference, fitting or threshold selection was run.
- **Parity with the calibration run:** `experiments/check_live_risk_parity.py` scored all 4,000 stored calibration analyses with the live module and compared them with the D41 calibration scores. All 4,000 states matched (429 consistent, 1,242 uncertain, 2,329 high risk), as did the dominant-cluster shares. Logits agreed within tolerance for all records (3,090 bit-identical, largest difference 1.8e-15); probabilities agreed within tolerance for all records (3,600 bit-identical, largest difference 2.2e-16). The differences come from scoring one record at a time rather than as a batch. The script fits nothing, opens no final-test, partition or raw file and leaves its inputs unchanged.
- **Experiment outputs unchanged:** after the relationship helper moved, the training, combiner-selection, calibration-run, calibration-fit and final-test verifiers all passed with byte-identical regeneration, and a SHA-256 snapshot of the 63 protected experiment files was identical before and after (the verifiers' own access logs grew, as on every verify run).
- **Implementation findings:**
  - The engine model loaders take the hub folder of the cache (`hf_cache/hub`), as the experiment runners pass it. The first real-model smoke run used the cache root; the analyzer failed closed (`model_load_failed`, no network attempt), and the loader was fixed and given a test.
  - Starlette sends responses for unhandled exceptions from its outermost middleware, which bypassed the security headers on `500 internal_error`. The local-only middleware now answers those itself; a test checks the headers.
- **Real-model smoke test** (`experiments/smoke_live_app.py`, opt-in, offline, not part of pytest), one run on the RTX 4060 Laptop GPU with the smoke question "Which planet in our solar system has the shortest orbital period around the Sun?" (not a TriviaQA record). Every check passed: ready after about 21 s of model loading; the analysis completed in about 3.4 s with state Consistent, estimated risk 0.202, five agreeing samples and the primary answer in the largest cluster; a concurrent request got 409; the result was saved, listed, replayed identically and deleted; no response contained a local path; the model-cache listing was unchanged; no network access was attempted; peak CUDA memory reserved was 3.61 GiB. One question shows the pipeline works end to end; it is not an evaluation.
- **Dependencies:** as D44. `requirements-app.txt` and `requirements-app-test.txt` pin them; `pip check` reports no broken requirements.
- **Limitations:** questions saved to history are stored as plain text and delete-all is not secure erasure; there is no request timeout; one analysis runs at a time; the guard covers Python-level network calls only; the risk is calibrated on TriviaQA and can degrade on other kinds of question.

### D46 — Simplified frontend loading wording (2026-12-09)

- **Decision:** the frontend's analyzing state reads "Analyzing locally…" with the single line "Generating an answer and checking its uncertainty." and the elapsed time. The static stage line "answer → five samples → compare meanings → group → score" is no longer shown while analyzing; the same stages are explained in the frontend's folded "How SecondLook works" help. This amends the Analyzing row of `docs/UI_BEHAVIOUR.md` §7 at the repository owner's request, as part of simplifying the Phase 7B frontend into a minimal question → answer → state flow.
- **Unchanged:** the backend, the API contract, every served string, the state labels and descriptions, the risk label, the evaluation observations and every other `docs/UI_BEHAVIOUR.md` requirement. No progress is reported or implied: there is still no percentage and no active stage.

### D47 — Same-origin local application and missing-build behaviour (2026-12-10)

- **Decision:** the local backend also serves the built frontend from `frontend/dist` (setting `SECONDLOOK_FRONTEND_DIST`), so the page and the API share one loopback origin, `http://127.0.0.1:8765/`. Static files are served by a small ASGI layer outside `/v1` rather than by a catch-all route, so every `/v1` path keeps its API behaviour (unknown API routes stay JSON 404 `not_found` and never return `index.html`). There is no single-page-application fallback: unknown non-API paths are JSON 404s. Only `GET` and `HEAD` are served; files with an unlisted extension, dot-files and any path outside the build are refused. The trusted-host check, loopback binding, security headers, CSP and absence of CORS apply to the page exactly as to the API. Details in `docs/API_CONTRACT.md` §10.
- **Missing build:** API-only mode, chosen over refusing to start. Without `frontend/dist/index.html` the server still starts, logs a warning and answers `GET /` with `404 frontend_not_built`, whose message says how to build the page; the API is unaffected. Tests use a temporary synthetic build directory; `frontend/dist` stays generated and untracked.
- **Launcher:** `scripts/start_secondlook.ps1` builds the frontend when the build is missing (or with `-Rebuild`), using the already-installed frontend packages only — it never installs anything — then runs `python -m secondlook.app` from `.venv` with `src` on `PYTHONPATH`.
- **Unchanged:** models and revisions, prompt, generation and sampling settings, features, grouping, correctness policy, the token-only combiner, calibrator, thresholds, states, partitions, final-test outputs, artifacts and the analysis pipeline version. Importing the API still loads no model. No scientific output changed.

### D48 — Product areas, evaluation results in the frontend, license and CI (2026-12-10)

- **Decision:** the frontend has four areas reached by URL fragment, without a router dependency: **Analyze** (the simplified analyzer of D46, unchanged), **Results**, **How it works** and **Failure lab**. History stays a secondary drawer reachable from every area; opening a saved result returns to Analyze.
- **Results data:** the Results area shows only frozen aggregate outputs. `frontend/scripts/sync-results.mjs` reads `docs/FINAL_TEST_RESULTS.md` (D43), `docs/COMBINER_SELECTION_RESULTS.md` (D39) and `docs/CALIBRATION_RESULTS.md` (D41) and writes `frontend/src/results/results.gen.ts`, keeping each value as the report's own text; it copies the three tracked final-test SVGs byte for byte into `frontend/src/results/figures/`. `npm run results:check` fails if anything is stale, and tests compare the module with the report tables line by line and the report and figure SHA-256 values with those recorded in D43. Nothing is recomputed (beyond determinate = correct + incorrect), fitted or read from records; no question ID or record field reaches the app. This refines `docs/UI_BEHAVIOUR.md`'s rule that the frontend must not hard-code evaluation numbers: no number is typed by hand, and the per-state observations shown with a live result remain the served ones.
- **Failure lab:** six failure modes, each with a hand-written illustration labelled "Illustrative example — not model output", or the D26 development smoke example (the Denmark answer) labelled "Development smoke example — not part of the final-test measurement", plus aggregate final-test counts. This refines `docs/PRODUCT_SPEC.md` §8, which planned failure cases loaded from real runs: no illustration is presented as a result, and no final-test record was inspected or shown.
- **License:** MIT for project-authored code and documentation (`LICENSE`); `THIRD_PARTY_NOTICES.md` states that it does not relicense Qwen, the NLI model, TriviaQA, model weights or raw datasets, none of which the repository distributes.
- **CI:** frontend only (`.github/workflows/frontend.yml`, Node 22, `npm ci`, API-type and results checks, strict TypeScript, ESLint, tests, production build, `npm audit`). `about:check` and `fixtures:check` are left out because they run the Python engine, which imports PyTorch. Python CI is deferred: PyTorch, Transformers, tokenizers, accelerate, psutil, pytest, Ruff and mypy are not pinned in any tracked manifest, so a clean install would not be reproducible. A complete dependency manifest is a follow-up needing its own approval.
- **Unchanged:** models and revisions, prompt, `max_new_tokens`, generation and sampling settings, features, grouping, correctness policy, the token-only combiner, calibrator, thresholds and states, partitions, final-test outputs, tracked artifacts and the analysis pipeline version. Nothing was rerun, fitted or tuned.

### D49 — Visual redesign of the frontend and the static analyzing step list (2026-12-10)

- **Decision:** the frontend is redesigned (`Uncertainty Observatory`) at the repository owner's request, as visual and interaction work only. It adds a brand mark (two offset apertures) used in the masthead, analyzing state, footer and favicon; a masthead with a segmented area rail; a split Analyze screen with an illustration of what is measured (the Uncertainty Lens, captioned `Illustration of what is measured — not model output.`); a result stage with a state marker whose second ring is displaced in proportion to the estimated risk; three evidence tracks (token signal, sample agreement, risk model) that open the existing detailed sections; a convergence drawing beside the meaning groups; a Results opening with the deployed final-test AUROC and the observed error of each state, both read from the generated results module; drawings for the How it works steps; and a History timeline.
- **Analyzing wording (amends D46):** while analyzing, the page again lists the steps that run, statically and in order — Answer, Token measurements, Five samples, Meaning groups, Risk model, State — with the note `Progress is not reported, so no step is marked as current.` It keeps `Analyzing locally…`, the line `Generating an answer and checking its uncertainty.` and the real elapsed time. There is still no percentage, no current or completed step and no cancel control. `docs/UI_BEHAVIOUR.md` §7 is amended accordingly.
- **Dependencies (exact pins, approved for this phase):** `motion` 15.0.2 (layout and entry animation, honouring reduced motion), `@fontsource-variable/bricolage-grotesque` 5.3.1 and `@fontsource-variable/jetbrains-mono` 5.3.1 (OFL-1.1 fonts bundled as same-origin files; no font CDN), and the development-only `@playwright/test` 1.65.2 and `@axe-core/playwright` 4.14.1 with Playwright's Chromium for browser, overflow and accessibility checks. Visual-review screenshots are written to the git-ignored `frontend/visual-review/`.
- **Style rules (updates the frontend's visual tests):** gradients are allowed only inside measurement drawings and as faint surface light; box shadows are a hairline ring or one of two shared depth tokens; blur, backdrop filters, text shadows, blend modes, remote images and `@import` remain banned. Every animation stops under reduced motion; no content depends on an animation.
- **Unchanged:** the backend, API contract, served wording, state labels and descriptions, risk label, evaluation observations and every aggregate result. Models, prompts, generation, sampling, NLI, token features, combiner, calibration, thresholds and states are untouched. Nothing was rerun, fitted or tuned.

### D50 — Model-answer labelling, high-risk instruction and sampled-answer disclaimer (2026-12-10)

- **Context:** a real local run showed a wrong primary answer correctly placed in High risk — verify, but under a large "Answer" label that could read as authoritative, with sampled answers that could be mistaken for suggested alternatives.
- **Decision:** the generated text is headed "Model answer", or "Unverified model answer" in the `high_risk` state, so the difference is carried in words as well as colour. In `high_risk` the line "Do not rely on this answer without checking another source." sits directly under the state label. The Five sampled answers section shows "These are raw model generations, not suggested answers. They may be false or nonsensical." both folded and open. `docs/UI_BEHAVIOUR.md` §3 records the wording. The frontend wording test exempts only that exact disclaimer sentence from its ban on the word "false", because it is a caution, not a truth claim.
- **Unchanged:** the generated text is shown as produced and never corrected; SecondLook inserts no factual answer. Backend, API contract, served wording, state labels and descriptions, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states and every aggregate result are untouched. Nothing was rerun, fitted or tuned.

### D51 — Shorter informational pages, question scope and a compact footer (2026-12-10)

- **Context:** after D49 and D50, How it works, the token-only explanation, the Failure lab and the footer read like documentation: long equal-weight definitions, research-report bullets, dense cards and six limitations repeated in full on every page. Real use also showed opinion questions ("best …") and ambiguous questions receiving a risk although no single answer can be labelled correct.
- **Analyze:** the line "Everything runs on this computer. Your question is not sent over the internet." under the question field is replaced by the scope sentence "Best with one precise, verifiable fact. Opinion, recommendation and ‘best’ questions are outside the measured scope.", which the field references as its description. The privacy line moves to the footer. The placeholder becomes a precise, stable factual question. No question is classified or blocked; SecondLook does not detect subjective questions.
- **How it works:** three readings — token confidence, repeated answers, calibrated risk — each one sentence beside a small drawing. Repeated answers list their role as short facts: shown as evidence, required for Consistent, not proof of truth, not an input to the risk model. The calibrated-risk drawing marks each state's final-test observed error on a 0–1 strip, read from the generated results module (amends UI_BEHAVIOUR §9, which had said this page shows no evaluation numbers). The token and sample drawings are captioned as illustrations. The pipeline is a rail of step names; step descriptions, longer reasons and every exact definition are behind closed disclosures. No definition was removed.
- **Token-only decision (Results):** shown as a measurement strip on one linear AUROC-gain scale from 0 to +0.006: required +0.005, training +0.00241 [+0.00110, +0.00383], final test +0.0030 [+0.0018, +0.0042] (reported, not used). The frozen rule and its identifier, the training interval, the log-loss condition (−0.00237), the final-test sentence and the semantic-evidence explanation are unchanged behind "Protocol detail".
- **Failure lab:** a ledger of four case studies — consistent but wrong, correct but high risk, tokenization, and a new scope case for questions with no single factual answer — each with one "what happens" and one "why" sentence, a conceptual drawing and its example behind a closed disclosure. Meaning-group mistakes, domain shift and one wrong detail remain as a short list. Example labels and the D26 smoke example are unchanged.
- **Footer and limitations (amends the presentation of UI_BEHAVIOUR §1, §6):** one compact line (tagline, local/privacy line, version) with the six limitations in a native disclosure. It is open by default whenever an analysis result is on screen, so every result still shows them, and closed elsewhere. Chosen by the repository owner over keeping them always expanded.
- **Unchanged:** backend, API contract, served wording, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D52 — Copy and information-density pass; limitations closed by default; launcher build fix (2026-12-10)

- **Copy:** shorter, exact wording on Analyze (support line, scope line, history notice), How it works (lead, token-confidence text, one note on the role of repeated answers, design-choice headings and disclosure labels, pipeline step names), the token-only decision strip (lead, row labels, decision sentence) and the Failure lab (lead, reading rule, case texts, evidence lines). The two Failure lab evidence lines add a percentage computed from the same generated final-test counts (227 / 1,240 = 18.3%; 592 / 6,440 = 9.2%); the risk strip shows the same observed errors as percentages (18.3%, 55.6%, 90.8%). No number was typed by hand.
- **Density:** per-drawing captions are replaced by one section note on each page; each drawing gets an accessible description instead. The repeated-answers fact list becomes one sentence. On the decision strip only "Lines show 95% intervals." stays visible; the scale note joins the protocol, log-loss condition and identifier behind "Protocol detail". The three further Failure lab modes sit together behind one closed disclosure, with no nested disclosures. Visible word counts were measured on the production build before and after and are reported with the change; they are not targets.
- **Limitations (amends D51):** closed by default everywhere, including while a result is on screen. Every result state already shows the honesty line ("Local uncertainty signal, not a truth detector.") beside the answer, so an open footer list repeated it. All six limitations stay one click away.
- **Readiness:** the duplicated status row under the question field is removed; readiness stays in the header. The header hides readiness on narrow screens, so a single readiness line remains under the field on phones only.
- **Launcher:** `scripts/start_secondlook.ps1 -Rebuild` failed with "Unknown command: pm". npm 10's `npm.ps1` rebuilds its arguments from the calling statement, and inside the script's `try` block `& npm run build` became `npm pm run build`. The script now calls `& npm.cmd run build`; a backend test checks it.
- **Unchanged:** backend, API contract, served wording, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D53 — Visual polish: one final-test label, tighter spacing, readable diagrams (2026-12-10)

- **Observation wording:** the result summary read "On the final test On the untouched TriviaQA test, …". The served observation (`evaluation_context.states.<state>.observation`) no longer starts with "On the untouched TriviaQA test"; the interface labels it "Untouched final test", and the source stays served once in `evaluation_context.source`. Every count, percentage and qualification is unchanged; Can't tell still has no observation. `UI_BEHAVIOUR.md` §3 is updated.
- **Domain shift:** the Failure lab sentence again states the calibration provenance: "Calibrated on TriviaQA, performance can degrade on …".
- **Result summary spacing:** stacked (≤60rem), the verdict grid used its 2rem desktop column gap as a row gap; with the 44px tap target of "About this estimate" that left about 48px before the interpretation. The stacked row gap is now 1rem, shared by every state.
- **Pipeline rail:** once the seven steps wrap (≤60rem), each step's tick no longer has a rail beneath it, so the ticks are removed there; the single top rail and the numbering remain.
- **Failure lab order:** each case's source order is text, evidence, drawing, then the closed "Example and detail"; narrow screens show that order and wide screens keep the drawing in its own column.
- **Spacing to the footer:** on narrow screens the area's bottom padding stacked on the footer's top margin; it is removed there. A closed "Three more ways it can mislead" no longer reserves its open-state gap. Narrow footers put Limitations and the version on one row.
- **Technical definitions:** its top rule spans the section width like the other section rules; the summary stays the width of its text.
- **Diagrams:** two drawing-only tokens, `--sketch-dim` (inactive bars) and `--sketch-line` (outlines, baselines), give at least 3:1 against the page in both themes; sample nodes use ink-2 so paths stay secondary. The three How it works drawings are about 8% larger.
- **Unchanged:** models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D54 — Mobile History count as an icon badge; sticky header in stitched captures (2026-12-10)

- **History count:** on narrow screens (≤34rem) the "History" label is visually hidden, which left the saved-history count as a contextless number beside the list icon. The count is now a badge attached to the History icon; the button keeps its icon-only width and 44px height. Zero entries show no badge; desktop still shows "History N". The accessible name is unchanged: "History, N saved result(s)".
- **Repeated header in screenshots:** a full-page Playwright capture taken after scrolling showed the sticky header midway down a long result. The page has one `<header>`, pinned to the top of the viewport at every scroll position; the full-page capture stitches the sticky header at the scroll offset. It is a screenshot artefact, not a second DOM header or a production bug, so no layout workaround was added. Long pages are captured as segmented viewport screenshots for visual evidence.
- **Unchanged:** models, prompts, generation, sampling, scoring, calibration, thresholds, states, fixtures and every reported number.

### D55 — Visual design phase: Double Vision (2026-12-11)

- **Decision:** at the repository owner's request the frontend gets a dedicated visual identity: "a retro scientific field manual crossed with an editorial poster and a spatial data instrument", with double vision (an object and its second contour) as its signature. `docs/DESIGN.md` defines it: thesis, references and the GridPulse anti-reference, typography, colour, grid, rules, illustration, motion, state compositions, mobile and prohibited patterns. Visual and interaction work only, on the `frontend-visual-design` branch.
- **Type:**
  - The bundled Bricolage Grotesque now loads all its standard axes from the same package (`standard.css` instead of `opsz.css`), so its 75% width is the condensed poster voice.
  - JetBrains Mono carries every technical label and value.
  - No dependency was added, upgraded or removed.
- **Colour:**
  - Light ("Paper") is navy ink on warm cream; dark ("Night print") is cream ink on navy-black. Illustration plates are printed in the opposite tone.
  - Blue now marks both the token signal and the Consistent — lower risk state (it was neutral ink). Amber and orange keep their meanings.
  - Lavender is an editorial surface only, never a line, glyph or value colour. Focus is violet in both themes, distinct from every state colour.
- **Composition:**
  - Analyze is a poster: a condensed headline whose second line carries a blue outline echo (CSS generated content with empty alternative text, so the heading's accessible name is unchanged), the question field as a framed instrument input, and a portrait illustration plate. The plate shows a question, the lens, token marks, next-token branches, five sample traces, meaning groups and one unresolved trace.
  - Analyzing is a readout: the real elapsed time and the six steps as stations on one track. The track draws in once and then stays static; no step is marked current.
  - Each result state has its own composition: a continuous rule; a split rule; a heavy rule with an offset warning plane; a dashed rule that stops short.
  - The three evidence readings are modular tiles on a dark gutter.
  - How it works is a storyboard with outlined numerals, and the Failure lab a case file. Results opens with an evidence poster: AUROC on a plate tile beside the separation bars, and the reading guide on lavender.
  - Header and footer close and open with a printed double rule.
- **Motion:**
  - Removed for being continuous on an idle page: the idle reading head, the rotating lens track, the pointer-following lean and the pulsing readiness dot.
  - Drawings assemble once and settle. Loops run only while an analysis is in flight.
  - Reduced motion shows the final drawings.
- **Style rules (D49) kept:** no blur, glass, glow, text shadows, blend modes, CSS `url()` textures or remote assets; box shadows only as hairline rings or the two depth tokens. Offset planes are pseudo-elements. Hard-stop state rules use borders and cut-outs, not gradients. Outlined type paints its fill in the page colour over a doubled stroke (`paint-order`), so the variable font's overlapping contours never show. Paper grain was considered and left out: the style rules ban CSS textures, and the edge comes from composition and type.
- **Tests:** `e2e/design.spec.ts` checks that:
  - each poster title keeps its exact accessible name, and its echo has empty alternative text;
  - idle areas leave no running animation after the entrance;
  - the lavender surface and the focus colour differ from every state colour.
- **Unchanged:** copy and served wording, information architecture, disclosure defaults, the backend, API contract, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D56 — Product hierarchy, one disclosure language, analysis workspace, start over and the colophon (2026-12-11)

A targeted pass on the D55 design: hierarchy, interaction and motion. The visual direction is kept. Frontend only, on the `frontend-visual-design` branch.

- **Navigation:**
  - Two levels. Analyze and Evidence are the product.
  - How it works and the Failure lab sit behind one "Learn" control. It follows the WAI disclosure-navigation pattern (a button with `aria-expanded` controlling a list of links), not an application menu.
  - Learn closes on Escape (focus returns to it), an outside click, focus leaving it, or any change of area. ArrowDown opens it on its first link. While a Learn page is shown it reads "Learn · <page>".
  - The scrolling tab rail is gone. At ≤60rem the list opens as a full-width card under the masthead.
- **Results renamed Evidence:**
  - The label and the fragment are now "Evidence" and `#evidence`.
  - `#results` still opens the page, so older links keep working. Back and Forward follow the fragments as before.
  - The page opens with "System evidence / Not an analysis of your current question." Every number and caveat is unchanged.
- **Current analysis kept across areas:** the result already lived in the application state; it now also has a ribbon on How it works and the Failure lab, shown only while a completed analysis exists.
  - The ribbon shows the question, the model answer, the state and "Return to this analysis".
  - How it works adds "Applied to this answer": token count, most surprising token and its surprisal, number of meaning groups, largest group, and estimated risk, all read from the result.
  - The Failure lab adds "Your current analysis cannot rule out these known failure modes."
  - The ribbon makes no request and diagnoses no failure mode.
- **One disclosure language:**
  - Every disclosure (result sections, Technical details, risk help, the token scale, How it works, Failure lab, Protocol detail, Limitations) is one full-row button at least 44px tall. Native `<details>` is no longer used.
  - Each trigger shows an action word ("View" or "Hide") before the section's own label, with a framed chevron, `aria-expanded` and `aria-controls`.
  - Content opens beneath with a 280ms clip/opacity reveal and 8px of movement. Focus stays on the trigger.
  - The reported jump came from the result's evidence tracks calling `scrollIntoView` when a section was opened from them; that path is gone.
  - "About this estimate" moved its own trigger by 11px when opened, because its note grew the vertically centred state row. The note now opens beneath the row.
  - Only "Go to technical details", an explicit navigation action, scrolls.
- **Analysis workspace:** replaces the evidence tracks (`EvidenceTracks.tsx` removed) and uses only the result's own values.
  - A token profile with a keyboard-operable bar per token, exact values on hover or focus, the top recorded next-token alternatives, and a text summary.
  - A five-sample constellation drawn into the real meaning groups, with each group's sample text and sample numbers.
  - The risk position on the frozen thresholds, with each region's group-level final-test observed error labelled as group-level.
  - No per-feature contribution is drawn: the score is stated to come from the four tracked token features (D39), with a link to Technical details.
- **Brand mark and favicon:**
  - Replaced by two equal strokes that cross twice and interlock around a lens with a small pupil, read as two hands or two contours meeting: the double-vision thesis reduced to one colour.
  - Masks weave the crossings. Variants were drawn and compared at 16, 24, 32 and 64px before choosing.
  - The SVG favicon repeats it.
  - The strokes slide in once on load and close by 1px on hover. Reduced motion shows the final mark.
- **Start over:**
  - The brand link ("SecondLook — start over") returns to Analyze. It clears the question, result or replay, error and notice; closes History and every disclosure; scrolls to the top; and focuses the question field.
  - History, the theme, readiness and the loaded models are kept, and nothing reloads.
  - There is no cancellation endpoint, so none was invented: an analysis in flight keeps running and is shown when it finishes.
  - A modified click keeps the browser's own behaviour.
- **Colophon:**
  - The footer becomes a full-bleed printed block, navy on Paper and a deeper separate surface on Night print.
  - It carries the honesty line, the privacy line, "Built by Shivansh Dubey", "© 2026 Shivansh Dubey" and "Version <v>" in subordinate mono (it read "SecondLook <v>"). The authorship lines were requested by the repository owner.
  - The six limitations sit behind "View Limitations · 6", unchanged.
  - No social or repository links are added, since no verified project URL exists in the documentation.
- **Motion:** each item plays once and settles; reduced motion disables all of it.
  - Page-title clip reveals and rule wipes.
  - Token bars rising, sample paths splitting into their groups, and the risk marker travelling to its position.
  - The ribbon dropping in, the navigation bar sliding, the disclosure reveals and the logo entrance.
- **Copy:** locked apart from:
  - navigation labels ("Evidence", "Learn");
  - disclosure action words;
  - the ribbon;
  - the Evidence scope label;
  - footer authorship and version;
  - workspace labels and accessible names;
  - "View technical details" (was "Show technical details").

  `UI_BEHAVIOUR.md` §9 is amended and §9a added; `DESIGN.md` is updated.
- **Tests:**
  - `test/hierarchy.test.tsx`: ribbon only with an analysis; return restores the result; brand reset; workspace drawn from fixture values; Evidence label.
  - `e2e/hierarchy.spec.ts`: Learn at three widths with axe; Learn from the keyboard; direct links, `#results` and Back/Forward; a disclosure trigger-position regression across every disclosure; whole-row targets; reveal duration; start over without reload; motion settling and reduced motion.
  - Existing tests are updated for the new names.
- **Unchanged:** backend, API contract, served wording, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D57 — Stabilisation: controls never move during entrances, one samples warning, a human brand mark (2026-12-11)

A stabilisation pass on D56 before committing. Frontend only, on the `frontend-visual-design` branch.

- **Disclosure movement, root cause:** each area and each result state entered with a 14px rise of its whole container (`App.tsx`), and the current-analysis ribbon dropped 6px. Both hold controls.
  - **Measured:** a probe opened a disclosure immediately after in-app navigation and after the entrance had finished, with normal and reduced motion, at 1440, 390 and 320px. It sampled `scrollY`, the trigger's rect and the nearest animated ancestor before the click and at about 0, 50, 150, 280 and 500ms after it.
  - **Real pointer or keyboard:** with motion on, clicking during the entrance left `scrollY` unchanged but the trigger drifted 1–2.5px as the container finished rising.
  - **Playwright locator:** `locator.click()` waited about 1.1s for the moving element to stabilise and re-scrolled it during its retries, moving the page 288–428px. That was the large movement seen in the browser suite.
  - **Unaffected:** reduced motion and settled pages showed no movement. Focus stayed on the trigger in every case.
- **Correction:** containers that hold controls no longer translate. Areas, result states and the ribbon fade in, the Learn card reveals with a clip only, and History rows fade in place. Movement stays on titles, rules and drawings. After the change, all 36 measured cases moved 0px with `scrollY` unchanged, and the locator click takes about 130ms.
  - **New test:** a browser test clicks a disclosure the moment an area appears, with motion and with reduced motion, at three widths. It requires the trigger to stay within 1px with `scrollY` unchanged at each sample time. It fails on the previous motion. The "wait until still" check stays.
- **Samples warning shown once:** the full raw-generation warning (D50) stays beside "Five sampled answers". The analysis workspace no longer repeats it and instead carries one short reading note on its drawing: "Paths show meaning-group agreement, not correctness."
- **Isolated test runs:** `test/hierarchy.test.tsx` had two different failures when run alone.
  - **A real race in the test:** results arrive outside `act()`, so the answer heading could be found before the effect that moves focus to it had run; a test focusing a token bar then lost focus to the heading. The test helper now waits for that documented focus move. 20 more single-file runs gave one long burst of the second failure and otherwise passed.
  - **A runner start-up failure:** "Vitest failed to find the current suite", raised at the first `afterEach` in `test/setup.ts` before any project or test code runs. It came in bursts and cleared without any code change. It was not reproduced by editing the test file or by running the browser suite beforehand. No project code was changed for it.
- **Bundle:** the main chunk is about 509 kB raw (158 kB gzip). Sourcemap attribution: React DOM 207 kB, Motion 94 kB, React and the scheduler 12 kB, application code about 195 kB.
  - **Learn and Evidence share:** their code and copy are about 45–55 kB raw (about 15 kB gzip), so lazy-loading them would bring the chunk just under 500 kB.
  - **Why it stays as one chunk:** `content.ts` mixes the navigation labels with page copy, and an area change moves focus to the new page's heading synchronously. A Suspense boundary would delay that heading and add a loading state, which is fragile focus and layout timing for about 3% of the gzip size.
  - **Warning kept:** the warning threshold is not raised. No bundle-analysis dependency was added.
- **Footer:** the Limitations row now uses a reading-size label instead of the section display size, so the brand line stays the loudest thing in the colophon and Limitations is subordinate. The closed footer measures 254px at 1440px (was 264px), 322px at 390px and 396px at 320px. The browser guard is under 280px on desktop.
- **Brand mark (replaces the D56 woven strokes, at the repository owner's request for a more human mark):** a face doing a double take.
  - **Form:** two eyes, a level brow and a raised brow, and a short, level, slightly wry mouth. A person looking again, sceptical rather than certain. It is never a smile, so it never reads as reassurance beside a risk estimate.
  - **Comparison:** three human directions (the double take, lowered reading glasses, an eye with a second lid) were drawn and compared at native 16, 24 and 32px in both themes. The glasses collapsed to "oo" at 16px, and the eye read as a generic visibility icon.
  - **Size:** one colour, round strokes, no internal cuts, so no separate small-size drawing is needed.
  - **Motion:** the raised brow lifts into place once on load and 1px more on hover or focus; the eyes glance aside while an analysis runs. Reduced motion shows the final face.
  - **Favicon:** the SVG favicon matches it.
- **Unchanged:** backend, API contract, served wording, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D58 — Final polish: a quieter masthead, a role-based colour system, evidence first, a limitations dialog (2026-12-11)

The final polish and delivery pass, frontend and documentation only, delivered as five commits on a local `final-polish` branch and fast-forwarded onto `main`.

- **Readiness has no persistent indicator.** The masthead's "Models Ready" pill and the phone status line under the form are removed; readiness logic is unchanged.
  - **Loading:** Analyze stays unavailable and the form shows the served "Models are loading. This can take a minute." inline.
  - **Failure:** a model-load failure is a visible alert in the form: the served reason in full ink, then what to do ("Check the local server log, then restart SecondLook…"). An unreachable server keeps its page alert.
  - **Ready:** nothing is shown. A polite status region (visually hidden) says "Loading local models…", "Local models ready." or "Another analysis is running."; failures are announced once, by their own alerts.
- **Brand lockup:** the D57 face keeps its identity (two eyes, a level and a raised brow, a short level mouth, no smile). The header mark grows from 26 to 31px (28px on phones, 27px at 320px), the wordmark by about 8% (1.625 to 1.75rem), with a 10px gap. Strokes go from 2.2 to 2.5 units (mouth 2.3, eyes r 2.5) so the expression holds at 16px in both themes; the favicon matches. The masthead height is unchanged: the 44px brand target governs it.
- **Sources is removed from the interface.** The Evidence page's "Sources" section (report paths and SHA-256 hashes) was a developer surface. The generated results module still records every source path and hash, `npm run results:check` and the unit tests still verify them, and the README and `docs/` cite the reports. Nothing tracked was deleted.
- **A role-based colour system.** Night print had cream, cyan-blue, yellow, orange and lavender competing on one page. Colour is now assigned by role (`docs/DESIGN.md` §4): ink and cream are the foundation; one blue family is the routine analytical accent (token data, selections, ordinary charts, Consistent); one coral-orange family is reserved for high risk and failure.
  - **Uncertain becomes neutral** in both themes (`--state-uncertain` takes the ink-2 value), told apart from Can't tell by its half-filled disc. Amber is gone, so high risk is the only warm colour and visibly interrupts. This is the one shared-token change to Paper.
  - **No lavender on Night print.** The editorial surface there is a quiet raised navy with cream ink; Paper keeps its approved lavender. The unused `--violet` token is removed.
  - **Checked:** a unit test reads the tokens and checks the roles, AA text contrast of every state colour on the page (3:1 on plates) and four distinct state shapes; a browser test finds no lavender background on the dark Evidence page.
  - **Not changed:** the three tracked figures are byte-identical copies of the reports' SVGs and keep their own plotting colours.
- **An opening illustration that explains itself.** The Analyze plate is redrawn as six numbered, labelled steps (question, one answer, token uncertainty, five samples, meaning groups, risk state) that assemble once in about 1.55s and then rest. The next-token branches and the looping sample traces while analyzing are removed: the drawing never loops, is clipped to its plate, caps its width when stacked and keeps 12px-or-larger labels on phones. Browser tests check that it never overlaps the headline, the question field or Analyze at 1440, 1100, 720 (200% zoom), 390 and 320px, and that the reduced-motion drawing equals the settled one.
- **Evidence first, theory last.** The Evidence page now opens, after its system-evidence label, with one plate of final-test highlights: the deployed token-only AUROC 0.8596 [0.8525, 0.8668] at poster size, then AUPRC 0.9386 [0.9342, 0.9428] beside the incorrect prevalence 0.7198 that a random ranking would score, and equal-mass ECE 0.0158 [0.0121, 0.0235], over 11,008 determinate answers of 11,313 analysed. All are read from `results.gen.ts` (checked against `docs/FINAL_TEST_RESULTS.md`); the numbers in this entry are quoted from that report. Observed error by state follows as its own band. The former lavender "How to read these numbers" panel is a closed "How to read this evidence" disclosure with the same sentences. Population, metrics, the state table, the method comparison, the selection, the figures and the limits of the evidence follow unchanged.
  - **Not highlighted:** latency. Timings are recorded per analysis, but the repository has no reproducible latency measurement with defined conditions, so no latency figure is shown or claimed.
- **Limitations move into a dialog.** Opening Limitations no longer turns the footer into a large two-column block. The footer keeps one quiet "Limitations · 6" button that opens a modal reading sheet with the six served sentences, word for word, as one numbered list. It follows the History dialog's conventions (focus to Close, Tab contained, Escape, Close or the backdrop closes it, focus returns to the trigger), and also makes the rest of the page inert while open. The page does not scroll and the URL does not change. The sheet's list region is focusable so it can be scrolled by keyboard on short screens. The limitations stay one click away on every page; every result keeps its own honesty line (D52).
- **Footer credit:** "Built by Shivansh Dubey" is removed; "© 2026 Shivansh Dubey", the honesty line, the privacy line and the version remain. The closed footer is a little shorter.
- **Repository cleanup rules.** A file is deleted only when it is proven generated or unused. Tracked files need a reference search (imports, docs, assets, build configuration, tests) with a clean test run afterwards; ignored or untracked files must be obvious review or build output, and anything ambiguous stays.
  - **Tracked tree:** this pass found no obsolete tracked file. It holds no screenshots, logs, build output or caches, and every frontend module is imported (`src/env.d.ts` declares ambient types).
  - **Local only:** the old git-ignored visual-review captures of earlier passes (558 PNG files) and the Playwright last-run marker were deleted.
  - **Kept:** `artifacts/` (experiment outputs), `data/raw` and `data/processed`, `hf_cache/`, `frontend/dist` (served by the launcher) and the feasibility probes in `experiments/`, which the experiments README documents.
- **README:** rewritten as a concise guide: what SecondLook is and does, the verified final-test metrics with their source, the product flow, how to run and test it, the repository layout, the limitations, and where the evidence and design documents are, including how the Evidence page's provenance is checked. No screenshot.
- **Test runner diagnosis (closes the D57 open item).** "Vitest failed to find the current suite" at `test/setup.ts` appears when Vitest starts from a working directory whose drive letter is lowercase (`c:\…`). Vite then loads `vitest` under two path spellings, and the setup file's `afterEach` registers on a second instance. The same command passes from `C:\…`. The bursts matched the shell's working directory, not the code; no project change is needed.
- **Delivery:** five commits on a local `final-polish` branch: the masthead and brand, the colour roles, the analysis story and evidence highlights, the limitations dialog, and this documentation and cleanup pass. Each commit carries its own tests. Delivery is a fast-forward of `main` and an ordinary push; no history is rewritten.
- **Unchanged:** backend behaviour, API contract, served wording, models, prompts, generation, sampling, NLI, combiner, calibration, thresholds, states, fixtures and every reported number. Nothing was rerun, fitted or tuned.

### D59 — Visual clarity: a two-lane analysis illustration and fewer, explained evidence figures (2026-12-11)

A surgical correction after D58, frontend and documentation only, on a local `visual-clarity-final` branch.

- **Two-lane explanation.** The D58 six-step Analyze drawing read as one pipeline in which sample agreement ran into the risk scale. That contradicts the deployed rule (`PRODUCT_SPEC.md` §7): the fitted risk model is token-only, and full sample agreement is an extra condition for Consistent. The drawing is replaced by two lanes from one question: **token risk** (one answer, its token signal, the fitted token-only risk score) and the **agreement guard** (five samples, at least two meaning groups, the Consistent guard). They meet only at the state: the score feeds every state, the guard points at Consistent alone.
- **Removed decoration that looked like data:** the lens rings, the enclosing right-hand rule, the crop marks, the unlabelled dotted connector and the travelling marker. The generic Analyze page shows the three possible states, none selected, and no score marker.
- **Responsive:** the layout is chosen by the drawing's own width (stacked below 460px), so labels stay at least 11px on screen at 1440, 1100, 720 (200% zoom), 390 and 320px.
- **Motion and accessibility:** it plays once in reading order within 1.55s by path drawing, opacity and scale, never loops, and is the finished drawing under reduced motion. Its accessible name carries the same distinction; the caption adds "Agreement guards Consistent; it is not a risk-model input. Neither lane checks truth."
- **Fewer visible figures, each answering one question.** The Evidence page showed three tracked figures in a grid of equal cards, two of them calibration views that make nearly the same point. It now shows the selection strip ("Why is the deployed model token-only?") and two report figures, each in its own band with a question, a takeaway, a precise caption and an "Open full-size figure" link: A "Does abstaining help?" (selective risk against coverage) and B "Is the deployed risk calibrated?" (equal-mass reliability). The takeaways say only what the report shows: for the deployed token-only model the share of kept answers labelled incorrect falls steadily as coverage falls (the report's selective table is monotone), and equal-mass bins compare stated risk with observed error; no claim of perfect calibration.
- **Why equal-mass is shown and equal-width stays in the report.** Equal-mass bins hold the same number of answers each, so every point carries comparable evidence, and the deployed ECE highlighted on the page is the equal-mass one. Equal-width bins leave some bins sparse or empty and add no separate conclusion for a reader of the page. The equal-width figure and its bin table (§6), its ECE (§4) and the paired ECE differences (§5) stay in `FINAL_TEST_RESULTS.md`; its checked copy stays in `frontend/src/results/figures/` and the generated module, so `results:check` still verifies it. The page says: "Additional calibration diagnostics, including equal-width bins, are documented in the final-test report." The app serves no documentation, so this is a sentence, not a link, and the D58 rule that the page lists no report paths holds.
- **Reading order:** the highlights and the state separation, then why token-only, then the two curves, then the detail tables (population, deployed metrics, states, methods), then the limits.
- **Report paper:** the figures are unchanged. Each SVG carries its own light and dark variants; the paper (`--report-paper`) asks for the light one with `color-scheme: light`, so in both themes the figure reads as a printed report page. No filter, inversion or recolouring. This replaces the D58 note that dark Evidence showed the figures' dark variant.
- **Accessibility:** each figure's alt text states its purpose and how to read it without listing plotted values; the full detail stays in the caption and the report. The full-size links are ordinary links with the name "Open full-size figure: <figure title> (opens in a new tab)". The paper's edge meets 3:1 against the paper in both themes.
- **Unchanged:** models, prompts, sampling, scoring, calibration, thresholds, states and every reported number.

### D60 — A first-visit analysis sequence (2026-12-11)

Motion only, on a local `intro-motion-polish` branch. The D59 drawing, its scientific structure and its finished appearance are unchanged.

- **About 4.2 seconds.** The 1.55s entrance ran six ideas together faster than they can be read. The sequence now gives each phase time to land: a 0.2s hold so the page settles, the question, the token lane, the agreement lane (starting at 1.45s, overlapping the token lane's end so it reads as composed rather than serial), the meaning groups and guard, the two lanes meeting at the state, and the caption's reading rule at 4.0–4.2s. It is short enough to watch once and long enough to follow; no phase waits on dead air. Path drawing, opacity, scale from 0.96, a 4px label rise and two one-time pulses; no springs, blur, glow or loops.
- **Once per browser-tab session.** A sequence worth watching once becomes a delay when repeated. It plays on the first Analyze visit in a tab, recorded in `sessionStorage` (`secondlook:intro-seen:v1`) as soon as it starts; returning to Analyze, Back/Forward, start-over, another analysis and a reload in the same tab show the finished drawing, and a new tab plays it again. Nothing is written to permanent storage. If session storage is unavailable, an in-memory flag still limits it to once per page and nothing breaks.
- **Never blocks.** The animation runs only inside the drawing's own plate: the form, Analyze, navigation and readiness work from the first frame, and the drawing's box never changes size, so there is no layout shift, scrolling or overflow.
- **Reduced motion and assistive technology.** Under reduced motion it is decided before the first frame: no fades, draws, pulses or staggers, the finished drawing at once, and nothing is recorded. The accessible name and the full caption are in the document from the first frame; there is no live region.
- **Interruption:** the motion is time-based, so a hidden tab resumes or completes rather than restarting, and unmounting the figure ends it. The figure's resize observer is disconnected on unmount.
- **One finished frame.** The word shapes' tint moved from `opacity` to `fill-opacity` (identical for a fill-only shape) so the entrance ends on exactly the still frame. The dashed second-group sample paths fade in on the samples' stagger instead of drawing, because path drawing would replace their dash; and every drawn path stays hidden until its draw begins, so no round cap shows as a dot. A browser test compares the played final frame with the reduced-motion frame.
- **Unchanged:** the drawing, labels, accessible name, models, prompts, sampling, scoring, calibration, thresholds and every reported number.

### D61 — The Analyze sequence plays each time it appears (2026-12-11)

Amends D60's once-per-tab rule after review of the shipped behaviour. The timeline, drawing and finished frame are unchanged.

- **Every appearance.** Playing once per browser-tab session hid the sequence on every refresh and return, so most visits never showed how the two lanes meet. It now plays each time the illustration mounts: every load or reload, every return to Analyze (including Back/Forward), start-over and "Ask another question". The decision is still made once per mount, so a re-render never replays it, and an analysis started mid-sequence does not restart it because the figure stays mounted while the analysis runs.
- **Nothing is stored.** The `sessionStorage` key `secondlook:intro-seen:v1` and its in-memory fallback are removed.
- **Still unchanged from D60:** about 4.2 seconds, never loops, never blocks the form, Analyze, navigation or readiness, no layout shift, the accessible name and caption present from the first frame, no live region, and reduced motion shows the finished drawing at once.
- **Documentation pass.** The README gains a contents list, the product areas, setup steps with what each requirements file is for, the launcher options, the development commands and a documentation map; `experiments/README.md`'s introduction now describes the folder as it is.

### D62 — Visual geometry: every line has one role (2026-12-12)

A micro-detail pass, frontend and documentation only, on a local `visual-geometry-cleanup` branch. Layout, colour, type, scientific behaviour, report figures, animation timing and hierarchy are unchanged.

- **Rule.** Every visible line must connect, divide, contain, encode data or indicate interaction (`DESIGN.md` §5). Lines that did none of these were removed rather than kept for a technical look.
- **Orphans removed:** the short rule above the question form's scope note (40rem under a wider frame, so it stopped at an arbitrary point); the two caps over two of the three footer columns on wide screens (kept as one inset divider once the identity takes its own row); the dashed stubs under the first two How it works numerals, which ended at the section rule rather than reaching the next reading; the part of the How it works station track that ran past the last station; and the Failure lab's first case rule, which doubled the page intro's rule with nothing between them. The result's question rule now spans the content width like the state rule below it, with only the text keeping a reading measure. The workspace sample sketch's group bar spans exactly its own members' dots instead of a fixed height shorter than a five-sample fan.
- **Meaning groups.** The Analyze drawing's lone bracket beside the two groups is replaced by an explicit convergence: each group's path turns into one guard-input junction midway between them, and one arrow runs from it into the guard.
- **State junction.** The guard's arrow crossed the vertical state rail on its way to Consistent. Now the score's rail leaves the scale's end, runs to one State junction and feeds the three glyphs through one short branch each; the guard's link ends at that junction, whose only output is Consistent's branch. The guard still visibly affects only Consistent; the score still feeds every state; no state is selected. Stacked, the same topology runs bottom-left: the rail turns under the glyph row and ends at the junction below Consistent, and the guard's label moves left of the diamond, clear of the rail.
- **Connector consistency.** One primary stroke, one secondary stroke for links, samples and thresholds, one node-outline width and one axis width (`--diagram-*` tokens); one arrowhead size; every arrow stops 4 units (`GAP`) short of its target and every arrow into a state glyph stops at the same distance from its centre; plain connectors meet node edges; corners share a 12-unit radius. The score label moved 4 units down so the threshold ticks keep the same clearance as every other label, and the stacked score arrow lands between the upper threshold and the scale's end instead of beside a tick.
- **Animation.** Same 4.2s timeline and phases. The group paths, the guard-input junction, the state junction, the branches and their heads are scheduled so nothing appears before the line it hangs from; a browser test checks every animation frame, and the played final frame still equals the reduced-motion frame.
- **Caption.** The two-line caption ("Illustration of what is measured — not model output." / "Agreement guards Consistent; it is not a risk-model input. Neither lane checks truth.") becomes one block: "Illustration only. Token signals drive the risk score; sample agreement only gates Consistent. Neither checks truth." Checked against `PRODUCT_SPEC.md` §7 and `secondlook.state_policy`: the fitted risk is token-only, agreement enters only the Consistent condition, and High risk uses the score alone. It fades in with the sequence's last phase as one element, in the document from the first frame.
- **Shared line tokens.** `--line-hair`, `--line-strong` and `--line-heavy` replace literal widths in every structural rule and frame; colours stay named at each use, because a token that carried a colour would resolve at the root and ignore the footer's and plates' remapped colours. A unit test fails on any literal-width ink or rule border.
- **Preserved:** graph axes, threshold markers, the report figures (unchanged bytes, still hash-checked), input borders, focus outlines, state glyphs, the masthead's deliberate double rule and every interaction outline.

### D63 — A synthetic interface preview as a static site (2026-12-12)

The application cannot run on a free host: it needs a GPU, the local models and a loopback-only server. To let people see the interface, the frontend gains a second build, a static preview with no backend and no model.

- **Build.** `npm run build:demo` builds in Vite mode `demo` to `frontend/dist-demo` (ignored by Git). In that mode `main.tsx` loads `src/demo/`, which answers same-origin `/v1` requests in the browser from the existing synthetic fake API (`fake-api/handler.ts`), with its delays, errors and in-memory history. Every other request goes to the browser as usual. The local application's build is mode `production`, so the demo code and the fixtures are removed from it; a bundle test checks that, and a second bundle test checks that the preview carries its labels and no developer controls.
- **Labelling.** A bar on every page tags the page as a demo, states that no model runs and that every value is synthetic and not model output, and switches between the synthetic scenarios (`?state=<id>`). Next to each result the notice "Synthetic demo data — not model output" replaces the development fixture notice. The question field is pre-filled with the scenario's fictional question, and any question returns the prepared example.
- **Not the replay demo.** `PRODUCT_SPEC.md` §9's public demo replays results from real model runs; this preview does not, and §9 is unchanged. The Evidence page in the preview shows the real tracked final-test results, as in the app; no synthetic value is presented as evaluation evidence.
- **Hosting.** `render.yaml` describes a free Render static site (build `cd frontend && npm ci && npm run build:demo`, publish `frontend/dist-demo`) with the backend's content security policy and security headers. Hash navigation needs no rewrite rules. Nothing about the local application, its models or its scientific behaviour changes.
- **Checks.** CI builds the preview after the production build. Because the bundle tests now run two builds, Testing Library's async waits in the unit tests allow 3s instead of 1s; each wait still ends as soon as its state appears.
