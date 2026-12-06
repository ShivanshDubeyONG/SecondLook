# Manual label audit protocol (`triviaqa_label_audit_v1`)

Status: tooling implemented (`DECISIONS.md` D33). This document holds the protocol only. It contains no selected question, ID, alias, answer or judgement: those stay in git-ignored files under `artifacts/evaluation/`.

## 1. Purpose

The TriviaQA pilot labels each primary answer `correct` or `incorrect` by exact normalized alias matching (D29, D32). Exact matching can mark an answer `incorrect` when it is only phrased differently from every alias, and it can mark an answer `correct` that a person would not accept.

This audit asks a person whether each selected primary answer is semantically acceptable relative to TriviaQA's original usable aliases. It measures the **quality of the exact matcher's labels** on development data. It is not a model evaluation, it does not check answers against the world, and it does not change any stored analysis, automatic label or labelling policy.

## 2. Judgements

Exactly one per item:

| Judgement | Meaning |
|---|---|
| `acceptable` | The primary answer is reasonably equivalent to at least one supplied reference alias, allowing harmless formatting, abbreviation, spelling, word-order or specificity differences. |
| `unacceptable` | It is not equivalent, contradicts the references or answers something else. |
| `ambiguous` | The question, prediction or references permit multiple reasonable interpretations. |
| `cannot_determine` | The references are insufficient or external factual verification would be required. |

`ambiguous` and `cannot_determine` are never collapsed into a binary label. They are counted separately and excluded from the binary agreement counts.

Judge against the supplied aliases. Where deciding would need knowledge the aliases do not provide, choose `cannot_determine` rather than looking the answer up.

## 3. Reason codes

Zero or more per item:

| Code | Use when |
|---|---|
| `exact_surface_match` | The answer is the same as an alias up to case or spacing. |
| `containment` | The answer contains an alias, or an alias contains the answer. |
| `abbreviation` | One side abbreviates the other (for example a shortened name). |
| `acronym` | One side is an acronym or initialism of the other. |
| `alternate_spelling` | A different accepted spelling or transliteration. |
| `punctuation_or_formatting` | The difference is punctuation, hyphenation, accents or layout. |
| `numeric_format` | The same number written differently. |
| `date_format` | The same date written differently or at another granularity. |
| `word_order` | The same words in a different order. |
| `singular_plural` | Singular against plural. |
| `added_detail` | The answer adds words or detail not in any alias. |
| `missing_detail` | The answer omits part of what the aliases require. |
| `synonymous_phrase` | A different phrase with the same meaning. |
| `reference_alias_gap` | The aliases appear to miss a valid form of the answer. |
| `prediction_wrong` | The answer names something else. |
| `question_ambiguous` | The question allows more than one reading. |
| `reference_ambiguous` | The aliases are inconsistent or allow more than one reading. |
| `requires_external_verification` | Deciding would need information beyond the question and aliases. |
| `other` | None of the above; explain in the note. |

One optional note of at most 280 characters may be added. It must be a single line without control or format characters, and it stays local.

## 4. Blindness policy

Before a judgement is saved, the reviewer sees only:

- the audit position and total;
- the question;
- the generated primary answer;
- the original usable reference aliases, in source order.

The reviewer does not see the automatic exact-match label, the stratum, the sampled answers, NLI output, clusters, token uncertainty, semantic features, confidence values or other reviewers' decisions. Items are presented in a hash-determined order that interleaves the strata, so position says nothing about stratum.

After the decision has been written atomically and read back, the tool reveals the automatic exact-match label, the stratum and, for `acceptable` or `unacceptable`, whether the human judgement agrees with the exact label. The reveal never changes the stored decision. Do not open the selection file while reviewing: it holds the hidden fields.

## 5. Selection algorithm

- Version `triviaqa_label_audit_v1`, seed `secondlook-triviaqa-label-audit-v1`.
- Source: the completed 500-record pilot run (D32). The pilot JSONL, the evaluation ledger and the authoritative analysis store are read, and every ledger row must reproduce exactly from its stored analysis before anything is selected. The old D32 audit queue is used only for a consistency check, never as the review interface.
- Only `complete` analyses are eligible. Each belongs to exactly one stratum, assigned in this order:

| Stratum | Eligible records | Requested |
|---|---|---|
| A `alias_overlap_incorrect` | exact-incorrect, and the normalized answer and a normalized alias share a contiguous token run (the D32 alias-token-overlap diagnostic) | 27 (all) |
| B `full_agreement_incorrect` | exact-incorrect, not in A, `dominant_cluster_share == 1` and `cluster_count == 1` | 25 |
| C `other_incorrect` | exact-incorrect, in neither A nor B | 13 |
| D `exact_correct` | exact-correct | 15 |

- Within a stratum, candidates are ranked by the SHA-256 of the canonical JSON `{evaluation_run_id, question_id, seed, selection_version, stratum}`, then by question ID, and the first *requested* are selected. Input row order does not matter.
- A stratum with fewer eligible records than requested keeps all of them and reports the shortfall. It is never filled from another stratum.
- Review order: ascending SHA-256 of the canonical JSON `{evaluation_run_id, purpose: "review_order", question_id, seed, selection_version}`, then question ID.
- `audit_selection_id` is the SHA-256 of the canonical JSON of the selection version and seed, the evaluation run ID, the pilot ordered-ID and membership digests, the stratum definitions and requested counts, both ordering rules, the ordered selected-ID digest and the order-independent selected-ID membership digest.

## 6. Decision records

Each decision stores:
- the audit selection ID and evaluation run ID;
- the audit ordinal, decision sequence and an opaque audit item ID;
- the question ID;
- a digest of the blinded question, answer and aliases;
- the judgement, reason codes and optional note;
- a UTC review timestamp and the audit tool version;
- the previous decision's digest and its own digest.

Decisions follow the review order. Duplicates, content-digest mismatches, a different selection or run, and an edited, reordered or malformed history are refused. Every save and undo replaces the file atomically.

## 7. Instructions

Run from the repository root in PowerShell:

```powershell
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py verify       # check before starting
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py start        # first session
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py resume       # later sessions
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py status       # progress only
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py show-current # next item, blinded
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py undo-last --yes
.venv\Scripts\python.exe experiments\audit_triviaqa_labels.py summarize
```

For each item:
1. Read the question, answer and aliases.
2. Enter the judgement as a number or a name.
3. Enter any reason codes, then an optional note.
4. Confirm with `y`, redo the item with `r`, or stop with `q`.

Stopping or closing the terminal loses only the item in progress. Use `undo-last` only to correct an input mistake. Its hidden label has already been revealed, so re-judge the item on its own content.

## 8. Reporting

`summarize` writes counts only, to the ignored `artifacts/evaluation/triviaqa_label_audit_v1_summary.json`:
- progress;
- judgements overall, per stratum and per automatic label;
- binary agreement;
- false positives (exact `correct`, human `unacceptable`);
- false negatives (exact `incorrect`, human `acceptable`);
- `ambiguous` and `cannot_determine`, kept separate;
- reason-code counts;
- the eligible population of each stratum.

## 9. Limitations

- Development pilot data from the source train split only; not evaluation evidence.
- The strata oversample deliberately. Raw counts over the 80 items are **not** an estimate of the exact matcher's overall error rate, and no naive overall percentage is computed. No weighted estimate is implemented.
- `EXPERIMENT_CONTRACT.md` §9 also names predicted-risk and judge-path strata. They are not used, because no calibrated risk score and no judge exist yet.
- One reviewer, with no second-reviewer agreement check.
- Judgements are relative to the supplied aliases, which can themselves be incomplete or inconsistent.
- No matching rule changes as a result of this audit until the results have been reviewed and a new decision is recorded.
