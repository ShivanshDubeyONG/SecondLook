# Local Application API Contract (v1)

Status: frozen for Phase 7A (`docs/DECISIONS.md` D44). The React frontend (Phase 7B) is built against this contract and must not depend on anything it does not state. Changing a route, status code, error code or schema field requires a new decision entry and a schema-version bump.

SecondLook is a local uncertainty signal, not a truth detector. Nothing in this API states or implies that an answer is right or wrong, and no response contains a correctness label, a reference answer, a dataset alias or a partition membership.

## 1. Scope and serving

- One local process, one Uvicorn worker, bound to `127.0.0.1` by default. Serving on a non-loopback address is refused; there is no override in v1.
- The models are Qwen2.5-1.5B-Instruct and `cross-encoder/nli-deberta-v3-small` at their pinned revisions. They are loaded once, offline, from the local model cache, in a background thread started when the application starts. Importing the application loads no model.
- The risk model is the frozen token-only combiner (D39), its Platt calibrator (D41) and the D41 state thresholds, verified by file and content hash at startup (§6).
- At most one analysis uses the GPU at a time. There is no queue, no job API, no WebSocket and no server-sent events.
- There is no request timeout. A running CUDA generation cannot be stopped safely, so the application never returns early while inference continues in the background. A client that disconnects does not cancel the analysis already running.
- No telemetry, analytics, external fonts, CDNs or outbound network calls. The interactive documentation pages (`/docs`, `/redoc`) are disabled because they load assets from a CDN; the OpenAPI document is served locally at `GET /v1/openapi.json`.

## 2. Routes

| Method | Path | Runs inference | Success | Purpose |
|---|---|---|---|---|
| GET | `/v1/health` | no | 200 | The process is alive. Never touches the models, the GPU or the database. |
| GET | `/v1/ready` | no | 200 ready, 503 otherwise | Loading, ready or unavailable, with component status. |
| GET | `/v1/about` | no | 200 | Versions, model and prompt, frozen risk artifacts, state vocabulary, D43 evaluation context and permanent honesty language. |
| POST | `/v1/analyze` | **yes** | 200 | Analyze one question; optionally save the result. |
| GET | `/v1/history` | no | 200 | Saved-result summaries, newest first. |
| GET | `/v1/history/{record_id}` | no | 200 | One saved application result, exactly as saved (replay; no model runs). |
| DELETE | `/v1/history/{record_id}` | no | 204 | Delete one saved result. |
| DELETE | `/v1/history?confirm=delete-all` | no | 200 | Delete every saved result. |
| GET | `/v1/openapi.json` | no | 200 | The generated OpenAPI document for these routes. |
| GET, HEAD | `/` and built frontend files | no | 200 | The built frontend, same origin (§10, D47). Not an API route and not in the OpenAPI document. |

Idempotency: every GET is safe. `POST /v1/analyze` is not idempotent: each call runs the full pipeline, and with `"save": true` each call creates a new record with a new `record_id`. Repeating the same question normally gives the same `analysis_id` (it is deterministic, D27) but the outputs may differ slightly because of GPU nondeterminism. A repeated `DELETE /v1/history/{record_id}` returns 404 after the first success.

## 3. Request rules

- `POST` requests must have `Content-Type: application/json` (an optional `charset=utf-8` parameter is accepted) or receive 415 `unsupported_media_type`.
- `POST` requests must send `Content-Length` (411 `length_required`) of at most 16,384 bytes (413 `request_too_large`).
- The `Host` header must be `127.0.0.1` or `localhost`, with or without a port; any other host receives 400 `invalid_host`. This blocks DNS-rebinding access from web pages.
- No CORS headers are ever sent. Cross-origin pages cannot read responses, and cannot send the JSON `POST` or any `DELETE` because those require a CORS preflight that is not answered.

### `POST /v1/analyze` body

```json
{"question": "string", "save": false}
```

| Field | Type | Rule |
|---|---|---|
| `question` | string, required | Passed to the engine exactly as sent (no trimming or normalization). Must contain a non-whitespace character (`question_empty`), have at most 500 Unicode code points (`question_too_long`), and contain no control characters or unpaired surrogates (`question_invalid_characters`). |
| `save` | boolean, optional, default `false` | `true` saves the result to local history. Saving is never implicit. |

Unknown fields, a non-string question or a non-boolean `save` receive 422 `invalid_request`. A question that fits these rules can still be too long for the NLI model's 512-token limit; the engine never truncates, so that analysis returns a Can't tell result with reason `nli_scoring_failed`.

## 4. Errors

Every error body has exactly this shape. It never contains a stack trace, an exception class, a local path or the submitted question.

```json
{"error": {"code": "stable_code", "message": "Plain-language explanation."}}
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `invalid_json` | The body is not valid JSON. |
| 400 | `invalid_host` | The `Host` header is not `127.0.0.1` or `localhost`. |
| 400 | `confirmation_required` | `DELETE /v1/history` without `confirm=delete-all`. |
| 404 | `not_found` | Unknown route, or no saved record with this ID. |
| 404 | `frontend_not_built` | `GET /` when no built frontend exists; the API still works (§10). |
| 405 | `method_not_allowed` | Known route, wrong method (including CORS preflight `OPTIONS`). |
| 409 | `analyzer_busy` | Another analysis is running. Nothing was queued; try again when it finishes. |
| 411 | `length_required` | `POST` without `Content-Length`. |
| 413 | `request_too_large` | Body larger than 16,384 bytes. |
| 415 | `unsupported_media_type` | `POST` that is not `application/json`. |
| 422 | `invalid_request` | Body or query does not match the schema. |
| 422 | `question_empty` | Question has no non-whitespace character. |
| 422 | `question_too_long` | Question longer than 500 code points. |
| 422 | `question_invalid_characters` | Question contains a control character or an unpaired surrogate. |
| 422 | `invalid_record_id` | `record_id` is not 32 lowercase hexadecimal characters. |
| 500 | `internal_error` | An unexpected failure. Details go to the local server log only. |
| 500 | `history_write_failed` | The analysis ran but saving it failed; the result is not returned. |
| 503 | `not_ready` | Models or risk artifacts are loading or unavailable; see `/v1/ready`. |
| 503 | `history_unavailable` | The history database could not be opened. Returned before any inference when `save` is `true`. |

Validation order for `POST /v1/analyze`: host, content type and length, JSON and schema, question rules, history availability (only when `save` is `true`), readiness, busy. Inference starts only after every check has passed.

## 5. Responses

All JSON keys below are exact. Field names are taken from the engine (`secondlook.analysis`, `generation`, `token_stats`, `features`, `sampling`, `clustering`, `state_policy`, `live_risk`); the application adds only the fields marked *(app)*.

### 5.1 `GET /v1/health`

```json
{"status": "alive", "app_version": "0.1.0"}
```

### 5.2 `GET /v1/ready`

HTTP 200 when `status` is `ready` (whether or not `busy`), otherwise 503 with the same body.

```json
{
  "status": "loading | ready | unavailable",
  "busy": false,
  "reason_code": null,
  "message": "Plain-language status.",
  "components": {
    "risk_artifacts": "loading | ready | unavailable",
    "models": "loading | ready | unavailable",
    "history": "ready | unavailable"
  }
}
```

`reason_code` is `null` unless `status` is `unavailable`, when it is one of `risk_artifacts_invalid`, `frozen_config_mismatch`, `models_not_cached`, `model_load_failed`. History availability does not affect `status`: analysis without saving still works.

### 5.3 `GET /v1/about`

```json
{
  "schema_version": "secondlook.app_about.v1",
  "app_version": "0.1.0",
  "app_result_schema_version": "secondlook.app_result.v1",
  "analysis_schema_version": "secondlook.analysis.v2",
  "analysis_pipeline_version": "analysis_pipeline_v1",
  "live_risk_version": "token_only_live_risk_v1",
  "max_question_length": 500,
  "history_retention_limit": 200,
  "experiment": {
    "experiment_contract_version": "secondlook_experiment_v1",
    "primary_generation": {"model_id", "revision", "dtype", "prompt_version", "decoding", "max_new_tokens", "num_alternatives"},
    "sampling": {"num_samples", "seed", "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens"},
    "nli": {"model_id", "revision", "dtype", "equivalence_rule_version", "clustering_algorithm_version"},
    "prompt_system_message": "the exact frozen system message"
  },
  "risk_artifacts": { ... §5.5 versions.risk_artifacts ... },
  "states": [
    {"risk_state": "consistent", "ui_label": "Consistent — lower risk", "description": "..."},
    {"risk_state": "uncertain", "ui_label": "Uncertain", "description": "..."},
    {"risk_state": "high_risk", "ui_label": "High risk — verify", "description": "..."},
    {"risk_state": "not_assessed", "ui_label": "Can't tell", "description": "..."}
  ],
  "evaluation_context": { ... §7 ... },
  "honesty": {
    "tagline": "Local uncertainty signal, not a truth detector.",
    "risk_label": "Estimated risk of an incorrect answer",
    "risk_help": "Estimated from a model calibrated on TriviaQA questions. ...",
    "token_caption": "Local uncertainty indicator—not a calibrated sentence correctness probability.",
    "alternatives_label": "Next-token alternatives",
    "agreement_note": "Agreement among samples is not proof of truth.",
    "limitations": ["..."]
  }
}
```

The `experiment` values are `secondlook_experiment_v1` (`secondlook.datasets.partitions.frozen_experiment_config`) without its correctness section. The exact strings of `states[].description`, `honesty` and `evaluation_context` are frozen in `docs/UI_BEHAVIOUR.md` and generated by `secondlook.app.about`.

### 5.4 `POST /v1/analyze` → application result `secondlook.app_result.v1`

Also the body of `GET /v1/history/{record_id}`. The application never returns the engine's `AnalysisResult.to_dict()` itself: it returns this curated, versioned object.

```text
{
  "schema_version": "secondlook.app_result.v1",
  "record_id": "32 lowercase hex" | null,         (app) null unless saved
  "saved": bool,                                  (app) true exactly when record_id is set
  "created_at": "YYYY-MM-DDTHH:MM:SS.mmmZ",       (app) UTC, when the result was built
  "analysis_id": "64 lowercase hex" | null,       engine; null only for invalid_question
  "analysis_status": "complete" | "cant_tell",    engine status, never rewritten
  "question": string | null,                      engine; exact question analyzed
  "state": {"risk_state": ..., "ui_label": ...},  primary product output (§5.6)
  "assessment": {                                 (app) why a state is or is not assessed
    "assessed": bool,
    "not_assessed_reason": null | "pipeline_failure" | "risk_failure",
    "reason_code": null | <engine ReasonCode> | "risk_failure",
    "failed_stage": null | "input" | "primary_generation" | "sampling" | "nli" | "clustering",
    "message": null | string
  },
  "risk": null | {                                secondary product output
    "method": "token_only",
    "score": "combiner_raw_logit",
    "feature_order": ["mean_nll", "negative_logprob_p10", "mean_token_entropy", "answer_token_count"],
    "feature_values": {"mean_nll": f, "negative_logprob_p10": f, "mean_token_entropy": f, "answer_token_count": f},
    "z": float,                                   raw combiner logit
    "estimated_risk_of_incorrect_answer": float,  Platt probability, finite, 0 <= p <= 1
    "consistent_threshold_z": -0.7463451139679005,
    "high_risk_threshold_z": 0.9114991776084105,
    "dominant_cluster_share": float,
    "agreement_guard_met": bool                   dominant_cluster_share == 1.0
  },
  "answer": null | {                              greedy primary answer (null if never generated)
    "text": string,                               engine answer_text
    "stopped_on_eos": bool,
    "is_truncated": bool,                         not stopped_on_eos
    "character_offsets_available": bool,
    "character_offsets_unavailable_reason": null | "offsets_unsupported" | "reencoded_ids_mismatch"
                                            | "offset_count_mismatch" | "invalid_offset_spans",
    "tokens": [{
      "generation_index": int,
      "token_id": int, "token_text": string, "is_special_token": bool,
      "char_start": int | null, "char_end": int | null,
      "selected_probability": float, "selected_log_probability": float,
      "surprisal": float, "entropy": float, "vocab_tail_probability_mass": float,
      "top_alternatives": [{"token_id": int, "token_text": string, "probability": float,
                            "log_probability": float, "is_special_token": bool}]
    }],
    "basic_token_features": {"mean_nll": f, "logprob_p10": f, "mean_token_entropy": f,
                             "answer_token_count": int,
                             "minimum_selected_probability_diagnostic": f, "is_truncated": bool}
  },
  "samples": null | [{"sample_answer_id": "sample-0".."sample-4", "sample_index": int,
                      "text": string, "stopped_on_eos": bool, "is_truncated": bool}],
  "semantic": null | {
    "rule_version": "bidirectional_argmax_entailment_v1",
    "algorithm_version": "ordered_complete_link_first_fit_v1",
    "clusters": [{"cluster_index": int, "sample_answer_ids": [string], "size": int}],
    "features": {"sample_semantic_entropy": f, "dominant_cluster_share": f,
                 "cluster_count": int, "sample_count": int},
    "evidence": [<equivalence evidence>],         the 10 sample pairs
    "primary_relationship": {
      "primary_relationship": "in_largest_cluster" | "in_smaller_cluster"
                            | "partial_equivalence_only" | "no_equivalent_sample",
      "primary_equivalent_sample_count": int,
      "primary_matches_largest_cluster": bool,
      "equivalent_sample_ids": [string],
      "fully_matching_cluster_indices": [int],
      "evidence": [<equivalence evidence>]        primary versus each sample
    }
  },
  "timings": {"primary_generation_seconds", "sampling_seconds", "nli_seconds",
              "clustering_seconds", "total_seconds"},          float | null each
  "versions": {
    "app_version": "0.1.0",
    "analysis_schema_version": "secondlook.analysis.v2",
    "analysis_pipeline_version": "analysis_pipeline_v1",
    "live_risk_version": "token_only_live_risk_v1",
    "model": {"model_name", "revision", "dtype"},
    "prompt_version": "concise_short_answer_v1",
    "primary_generation": {"max_new_tokens": int, "num_alternatives": int},
    "sampling": {"num_samples", "seed", "temperature", "top_p", "top_k",
                 "repetition_penalty", "max_new_tokens"},
    "nli": {"model_id", "revision", "dtype"},
    "risk_artifacts": {
      "combiner": {"artifact_sha256", "file_sha256"},
      "calibrator": {"artifact_sha256", "file_sha256"},
      "state_policy": {"artifact_sha256", "file_sha256"},
      "combiner_protocol_id", "calibration_protocol_id", "calibration_run_id"
    },
    "runtime": {"python_version", "torch_version", "transformers_version", "tokenizers_version",
                "cuda_runtime": string | null, "devices": [{"device", "gpu_name": string | null}]}
  }
}
```

`<equivalence evidence>` is `secondlook.clustering.EquivalenceEvidence`: `first_answer_id`, `second_answer_id`, `first_to_second_entailment_probability`, `second_to_first_entailment_probability`, `first_to_second_label`, `second_to_first_label`, `is_equivalent`, `rule_version`.

Not included, by design: the prompt token IDs and rendered prompt text, sample token IDs, raw directed NLI pair records, the machine's operating-system release and architecture, and any local path. `versions.runtime` keeps only library versions and device names needed for technical details.

### 5.5 Invariants (checked on every result built or read)

- `analysis_status == "cant_tell"` ⇒ `state.risk_state == "not_assessed"`, `risk == null`, `semantic == null`, `assessment.not_assessed_reason == "pipeline_failure"` and `reason_code`, `failed_stage`, `message` come from the engine. `answer` and `samples` hold any stages that finished.
- `analysis_status == "complete"` ⇒ `answer`, `samples` and `semantic` are present. Either `risk` is present and the state is `consistent`, `uncertain` or `high_risk`, or `risk` is null, the state is `not_assessed` and `assessment` is `risk_failure` (the engine result is not rewritten).
- `consistent` ⇒ `z <= consistent_threshold_z` and `agreement_guard_met`. `high_risk` ⇒ `z >= high_risk_threshold_z`. `uncertain` ⇒ neither.
- `state.ui_label` is the frozen label of `state.risk_state` (`secondlook.state_policy.UI_LABELS`).
- `saved` ⇔ `record_id != null`.

### 5.6 States

| `risk_state` | `ui_label` | Rule |
|---|---|---|
| `consistent` | Consistent — lower risk | complete, `z <= -0.7463451139679005` and all five samples in one meaning cluster |
| `uncertain` | Uncertain | complete and in neither other state |
| `high_risk` | High risk — verify | complete and `z >= 0.9114991776084105` |
| `not_assessed` | Can't tell | the pipeline did not complete, or the live risk could not be computed |

### 5.7 `GET /v1/history?limit=N`

`limit` is an integer from 1 to 200 (default 50); anything else is 422 `invalid_request`.

```json
{
  "schema_version": "secondlook.app_history.v1",
  "retention_limit": 200,
  "records": [
    {"record_id", "created_at", "question", "answer_text", "analysis_status",
     "risk_state", "ui_label", "estimated_risk_of_incorrect_answer"}
  ]
}
```

`answer_text` is `answer.text` or null; `estimated_risk_of_incorrect_answer` is `risk.estimated_risk_of_incorrect_answer` or null. Newest first.

### 5.8 Deletion

- `DELETE /v1/history/{record_id}` → 204 with no body, or 404 `not_found`.
- `DELETE /v1/history?confirm=delete-all` → 200 `{"deleted": <int>}`.

## 6. Live risk (`secondlook.live_risk`)

The application computes risk with the engine module `secondlook.live_risk`, never in route handlers.

1. At startup, read `data/combiners/triviaqa_combiner_selection_v1/token_only.json`, `data/calibrators/triviaqa_calibration_v1/token_only.json` and `data/state_policies/triviaqa_state_policy_v1.json` from fixed repository paths. Each file's SHA-256 and content hash must equal the D39/D41 constants (`calibration.FROZEN_COMBINERS["token_only"]`, `final_test.FROZEN_CALIBRATORS["token_only"]`, `final_test.FROZEN_POLICY`). Each is loaded with its existing strict loader and links (combiner → calibrator → policy), and refused for the wrong method, feature order, schema, protocol, calibration run or pinned analysis packages.
2. Features, from the engine's `primary.basic_token_features`, in the frozen order: `mean_nll`, `negative_logprob_p10 = -logprob_p10`, `mean_token_entropy`, `float(answer_token_count)`.
3. `z` is the stored linear model (`combiner.artifact_logit`), recomputed independently in plain Python and required to agree.
4. `estimated_risk_of_incorrect_answer = sigmoid(slope · z + intercept)` with the D41 Platt parameters, also recomputed independently.
5. The state is `state_policy.assign_state` with the D41 thresholds: `<=` and `>=` include equality; `consistent` also needs `dominant_cluster_share == 1.0`.
6. A `cant_tell` analysis gets no risk. A complete analysis whose inputs are missing, inconsistent or non-finite raises, and the application turns that into `not_assessed` with reason `risk_failure`.
7. No correctness alias, reference answer or evaluation label exists at live inference time.

## 7. Evaluation context (`/v1/about` → `evaluation_context`)

Served by the backend from constants that a test ties to `docs/FINAL_TEST_RESULTS.md` (SHA-256 `42b129780413c69e22f7ffa0fb1b3bda6b5b40b1528e258a91cc553f3df0979f`, D43). The frontend must not hard-code these numbers.

```json
{
  "source": "Untouched TriviaQA final test (D43), automatic labels, in-distribution only",
  "report_sha256": "42b1…979f",
  "final_test_run_id": "112a…c58e",
  "records": 11313,
  "determinate": 11008,
  "states": {
    "consistent": {"records": 1249, "correct": 1013, "incorrect": 227, "ambiguous": 9,
                   "observed_error_rate": 0.1831, "error_rate_ci95": [0.1619, 0.2057],
                   "promise": "one-sided 97.5% upper error bound <= 0.25", "bound": 0.2057, "promise_met": true,
                   "observation": "..."},
    "uncertain": {"records": 3414, "correct": 1479, "incorrect": 1849, "ambiguous": 86,
                  "observed_error_rate": 0.5556, "error_rate_ci95": [0.5385, 0.5726],
                  "promise": null, "bound": null, "promise_met": null, "observation": "..."},
    "high_risk": {"records": 6650, "correct": 592, "incorrect": 5848, "ambiguous": 210,
                  "observed_error_rate": 0.9081, "error_rate_ci95": [0.9008, 0.9150],
                  "promise": "one-sided 97.5% lower error bound >= 0.90", "bound": 0.9008, "promise_met": true,
                  "observation": "..."}
  },
  "caveats": ["..."]
}
```

## 8. Local history storage

- Separate DuckDB file, default `artifacts/app/secondlook_app.duckdb` (git-ignored), overridable with `SECONDLOOK_APP_DB`. It is never an experiment, training, calibration or final-test store: an existing file with any other table is refused without being written, as is a path inside an experiment output directory.
- Only the curated application result is stored, as canonical JSON (sorted keys, no NaN) with its SHA-256. Every row is re-hashed and re-validated against this schema when read; a row that fails is reported as `internal_error` and never returned.
- Saving is opt-in per request. The newest 200 records are kept (`SECONDLOOK_HISTORY_LIMIT`); older ones are deleted in the same transaction as the insert.
- Each saved analysis gets a new random `record_id`; rows are never replaced.
- Delete-all deletes every row and checkpoints the file. This is not secure erasure: deleted text may remain in free disk blocks or backups.
- Questions are stored as plain text without encryption.
- No local path appears in any response.

## 9. Security headers (every response)

`Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cache-Control: no-store`. The `Server` header is not sent.

## 10. Built frontend, same origin (D47)

- Outside `/v1`, the server answers `GET` and `HEAD` with the built frontend from `SECONDLOOK_FRONTEND_DIST` (default `frontend/dist`, generated and untracked). `/` is `index.html`; any other path must name an existing file under that directory with one of the types `.html`, `.js`, `.css`, `.svg`, `.png`, `.ico`, `.webp`, `.json`, `.txt` or `.woff2`, and is served with that type.
- There is no fallback page: an unknown path outside `/v1` is the JSON error 404 `not_found`, never `index.html`. Paths with `..`, `.`-prefixed segments, backslashes, colons or NUL, and paths that resolve outside the directory, are 404. Other methods are 405 `method_not_allowed`.
- Nothing under `/v1` is ever served from disk: every `/v1` path, including an unknown one, goes to the API exactly as in §2 to §5.
- The trusted-`Host` check, the `POST` rules and the §9 security headers apply to these files as to the API. The built page loads only same-origin scripts and styles, with no inline script or style, so the §9 policy needs no change. No CORS header is ever sent.
- **API-only mode:** when the directory has no `index.html`, the server starts anyway, logs a warning, serves `/v1` normally and answers `GET /` with 404 `frontend_not_built`. `scripts/start_secondlook.ps1` builds the frontend first when the build is missing.
- Importing or creating the application still loads no model and reads no frontend file; files are read per request.
