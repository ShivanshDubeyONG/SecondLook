# Final-Test Executor `triviaqa_final_test_execution_v1`

Status: **frozen and tested on synthetic data only** (`DECISIONS.md` D42). The final test is unopened and unrun: no final-test record has been read or analyzed, and no final-test result exists. Running it is Phase 6B and needs its own approval.

- Executor ID: `a61df2c473c96d3724f0aa792eef807c44509877ea69c63bca80aa20f3bd5a83`: the SHA-256 of canonical JSON of `secondlook.final_test.execution_definition()`. `check_execution()` refuses any other definition.
- Implements the frozen plan `triviaqa_final_test_plan_v1` (`FINAL_TEST_PLAN.md`, ID `fc4dea50…1f7c`), unchanged. This document records the executor choices the plan leaves open; it changes no plan rule.
- Code: `secondlook.final_test` (authorization, records, evaluation), `secondlook.final_test_report` (report and figures), `experiments/run_triviaqa_final_test.py` (`preflight`, `run`, `report`, `verify`).

SecondLook's risk is an uncertainty signal, not a truth detector. The final test measures how well frozen scores rank and calibrate automatically labelled answers on TriviaQA. It does not show that any individual answer is correct or wrong.

## 1. Frozen inputs

| Input | Bound by |
|---|---|
| Plan, calibration protocol, combiner protocol | `fc4dea50…1f7c`, `88fd3d02…b3eb9`, `b478f7a0…6231c4` |
| Combiners | the four D39 artifacts, content hash and file SHA-256 |
| Calibrators | the four D41 artifacts, content hash and file SHA-256, all from calibration run `a9cda50b…97a7` |
| State policy | the D41 artifact, content hash and file SHA-256 |
| Final-test partition | the tracked manifest entry: 11,313 records, source validation, ordered-ID, membership and JSONL digests |
| Packages | scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6, joblib 1.6.0, threadpoolctl 3.8.0 |

The real final-test entry can be authorized only with exactly these inputs. Every path is fixed; the runner has no option except the project root.

## 2. Authorization and access

The partition loader opens the final test only for `run_triviaqa_final_test` **and** with an authorization from `secondlook.final_test.authorize`, which requires:

- the frozen plan, protocol and executor IDs, and the pinned package versions;
- every artifact above, with all hash links (`final_test_plan.check_final_test_inputs`);
- the manifest's final-test entry equal to the frozen one, and the final-test file present with the manifest size (metadata only: the file is not read);
- no ledger run bound to anything else;
- the network guard installed in this process;
- the exclusive final-test lock held by this process. A stale lock is never removed by the runner.

The loader re-checks the authorization on every call. Reserve and source test stay refused for every caller; training and calibration keep their rules and run identities. These guards prevent accidental use; they are not a security boundary.

`preflight` opens only the manifest and the nine artifact files. `run`, `report` and `verify` also open the final-test JSONL, after authorization. Every command logs the files it opened.

## 3. Run identity

The run configuration is `partition_evaluation.run_config` with the final-test partition identity from the tracked manifest, the full analysis configuration, the execution fingerprint, the frozen experiment configuration, `record_limit` None (no smoke runs) and a `final_test_binding` naming the executor ID, the plan and protocol IDs, every artifact hash, the final-test expectation and the calibration run ID. The run ID is the SHA-256 of its canonical JSON. Without a binding the configuration is unchanged, so the training and calibration run IDs are unchanged.

## 4. Processing

- `run`: each record is analyzed, labelled with `exact_with_forward_containment_ambiguity_v1` and committed once, in partition order. Runs resume; a committed row is never replaced.
- Complete analyses: the four D39 raw logits; each method's D41 calibrator applied to its own logit; the state from the token-only logit and the D41 thresholds (`state_policy.assign_state`). Ambiguous records get a state but no binary target.
- Failed analyses: `not_assessed`, no logit, probability or target; stage and reason kept.
- Nothing is fitted and no threshold is selected. A promise that is not met is reported as such and changes nothing.

## 5. Clarifications of the plan

1. **Intervals for prevalence and the diagnostic.** Incorrect prevalence and the diagnostic's AUROC and AUPRC get 95% percentile intervals from the same 2,000 resample index vectors as every method metric (PCG64 seeded from `secondlook-final-test-bootstrap-v1`; one `integers(0, n, size=n)` draw per replicate). All other intervals are exactly those of `calibration.bootstrap`.
2. **Figures.** Three hand-written deterministic SVG files under `docs/figures/final_test/`: `reliability_equal_mass.svg` and `reliability_equal_width.svg`, each with four method panels, Wilson intervals and bin counts, and `selective_risk.svg`, with four lines. No plotting dependency. Colors follow a validated categorical palette with light and dark variants; lines also differ by dash pattern; every value is also in the report tables.
3. **One-sided bound column.** `consistent` shows its one-sided upper bound and `high_risk` its one-sided lower bound (α 0.025); `uncertain` and `not_assessed` show "n/a (no promise)". An empty promised state shows "n/a (state empty)".

## 6. Outputs

| Output | Location | Tracked |
|---|---|---|
| Analysis store, ledger, lock, access log | `artifacts/final_test/` | no (ignored) |
| Summary, per-record scores, audit queue | `artifacts/final_test/` | no (ignored) |
| Report | `docs/FINAL_TEST_RESULTS.md` | yes, written only in Phase 6B |
| Figures | `docs/figures/final_test/*.svg` | yes, written only in Phase 6B |

`report` refuses until every final-test ordinal has a committed evaluation, and it never replaces a different existing file. The tracked report and figures hold aggregates only.

## 7. Verification

`verify`, in a fresh process, checks:

- 11,313 ordinals, unique IDs, manifest order and digests, and no record from another partition;
- every evaluation and label reproduces from its stored analysis; ambiguous and failed records have no binary target;
- the run is bound to the frozen inputs, and the frozen IDs are unchanged;
- logits reproduce from the combiner parameters, probabilities from the calibrator parameters, and states from the policy thresholds; exactly one state per record, `not_assessed` exactly for failed analyses;
- the metrics, intervals, summary, scores, report and figures regenerate byte-identically, with every fitting and threshold-selection function disabled;
- the access log holds only the authorized inputs, the model-cache digest is unchanged, and no network operation was attempted.
