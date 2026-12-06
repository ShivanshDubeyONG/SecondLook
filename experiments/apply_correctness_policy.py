"""Apply the conservative tri-state correctness policy to the TriviaQA pilot (D35).

Commands:
    run      verify the pilot, ledger, audit files and matching-sensitivity artifact against
             their expected identities and hashes, assess all stored primary answers with
             ``exact_with_forward_containment_ambiguity_v1`` and write the git-ignored
             detailed artifact; with ``--write-doc`` also write the tracked aggregate-only
             ``docs/CORRECTNESS_POLICY.md``
    verify   recompute in memory and require both outputs to be byte-identical

No inference: primary answers come from the evaluation ledger, whose rows the D32 and D33
verifications reproduced from the stored analyses. Nothing is written to either DuckDB
file, the old exact-only evaluation schema is not changed, and no source validation or
test record is read. The LLM-assisted audit is used only as exploratory evidence; it never
sets a label. ``--help`` imports no torch, transformers or DuckDB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import analyze_matching_sensitivity as sensitivity_cli  # noqa: E402
import audit_triviaqa_labels as audit_cli  # noqa: E402
import run_triviaqa_pilot as pilot_cli  # noqa: E402
from secondlook import correctness as cp  # noqa: E402
from secondlook import label_audit as la  # noqa: E402
from secondlook import matching_sensitivity as ms  # noqa: E402
from secondlook.evaluation import EvaluationRecord, tie_aware_auroc  # noqa: E402

ARTIFACT = PurePosixPath("artifacts/evaluation/triviaqa_correctness_policy_v1.json")
TRACKED_DOC = PurePosixPath("docs/CORRECTNESS_POLICY.md")
ARTIFACT_SCHEMA_VERSION: Final = "secondlook.correctness_policy_pilot.v1"
SENSITIVITY_ARTIFACT_SHA256: Final = (
    "2c87bca046c6cda2ad1e470a5315a0ee3f0d9ad4f31f017d4045a07f1f6d07a5"
)
ACCEPTABLE: Final = "acceptable"
UNACCEPTABLE: Final = "unacceptable"
JUDGEMENTS: Final = (ACCEPTABLE, UNACCEPTABLE, "ambiguous", "cannot_determine")

Output = Callable[[str], None]


class PolicyRunError(Exception):
    """An input identity, hash or cross-check differs. Nothing is written."""


@dataclass(frozen=True, slots=True)
class AuditedItem:
    """One audit item joined with its decision. Ignored files only."""

    question_id: str
    stratum: str
    judgement: str
    reason_codes: tuple[str, ...]


# --- pure aggregation -------------------------------------------------------------------------


def _key(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _distribution(values: Sequence[Any]) -> dict[str, int]:
    return dict(sorted(Counter(_key(v) for v in values).items()))


def determinate_rows(
    records: Sequence[EvaluationRecord], labels: Mapping[str, str], feature: str
) -> tuple[list[float], list[bool], int]:
    """Feature values and binary targets (incorrect True) with ambiguous records excluded.

    Returns (values, incorrect flags, number of ambiguous records excluded).
    """
    values: list[float] = []
    targets: list[bool] = []
    excluded = 0
    for record in records:
        target = cp.binary_target(labels[record.question_id])
        if target is None:
            excluded += 1
            continue
        value = record.feature_map[feature]
        if value is None:
            continue
        values.append(float(value))
        targets.append(target == 1)
    return values, targets, excluded


def auroc_table(
    records: Sequence[EvaluationRecord], labels: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Determinate-subset AUROCs next to the original exact-label AUROCs (all records)."""
    table = {}
    for name, (source, sign, offset) in ms.AUROC_DIAGNOSTICS.items():
        values, targets, excluded = determinate_rows(records, labels, source)
        scores = [sign * v + offset for v in values]
        auroc = tie_aware_auroc(scores, targets)
        exact_pairs = [
            (sign * float(v) + offset, r.correctness_label == cp.INCORRECT)
            for r in records
            if (v := r.feature_map[source]) is not None
        ]
        exact = tie_aware_auroc([s for s, _ in exact_pairs], [t for _, t in exact_pairs])
        n_incorrect = sum(targets)
        table[name] = {
            "source_feature": source,
            "n_correct": len(targets) - n_incorrect,
            "n_incorrect": n_incorrect,
            "n_excluded_ambiguous": excluded,
            "auroc_determinate": auroc,
            "auroc_original_exact": exact,
            "change": None if auroc is None or exact is None else auroc - exact,
            "unavailable_reason": None
            if auroc is not None
            else ("no_correct_records" if n_incorrect == len(targets) else "no_incorrect_records"),
        }
    return table


def _full_agreement(features: Mapping[str, Any]) -> bool:
    return bool(features["dominant_cluster_share"] == 1.0 and features["cluster_count"] == 1)


def aggregate(
    records: Sequence[EvaluationRecord],
    assessments: Mapping[str, cp.CorrectnessAssessment],
    answer_types: Mapping[str, str | None],
    audited: Sequence[AuditedItem],
    aliases: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Aggregate-only results: no question ID, question, alias or answer."""
    labels = {qid: a.label for qid, a in assessments.items()}
    counts = {label: sum(1 for v in labels.values() if v == label) for label in cp.LABELS}
    determinate = counts[cp.CORRECT] + counts[cp.INCORRECT]
    ambiguous = [r for r in records if labels[r.question_id] == cp.AMBIGUOUS]

    def by_label(values: Callable[[EvaluationRecord], Any]) -> dict[str, dict[str, int]]:
        return {
            label: _distribution([values(r) for r in records if labels[r.question_id] == label])
            for label in cp.LABELS
        }

    audit_by_label: dict[str, dict[str, int]] = {}
    for label in cp.LABELS:
        found = Counter(a.judgement for a in audited if labels[a.question_id] == label)
        audit_by_label[label] = {j: found.get(j, 0) for j in JUDGEMENTS}
    missed = [
        a for a in audited if a.judgement == ACCEPTABLE and labels[a.question_id] == cp.INCORRECT
    ]
    missed_profiles = []
    for item in missed:
        answer = assessments[item.question_id].exact.prediction.original_text
        missed_profiles.append(ms.containment_profile(answer, list(aliases[item.question_id])))
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "policy": cp.CorrectnessPolicyConfig().to_dict(),
        "records": len(records),
        "label_counts": counts,
        "ambiguity_rate": counts[cp.AMBIGUOUS] / len(records) if records else None,
        "determinate_records": determinate,
        "determinate_exact_accuracy": counts[cp.CORRECT] / determinate if determinate else None,
        "ambiguous_question_ids_sha256": ms.question_ids_digest([r.question_id for r in ambiguous]),
        "ambiguous_cluster_count_distribution": _distribution(
            [r.feature_map["cluster_count"] for r in ambiguous]
        ),
        "ambiguous_dominant_cluster_share_distribution": _distribution(
            [r.feature_map["dominant_cluster_share"] for r in ambiguous]
        ),
        "ambiguous_full_agreement": sum(1 for r in ambiguous if _full_agreement(r.feature_map)),
        "ambiguous_primary_matches_largest_cluster": sum(
            1 for r in ambiguous if r.feature_map["primary_matches_largest_cluster"] is True
        ),
        "answer_type_by_label": by_label(lambda r: answer_types[r.question_id]),
        "primary_truncated_by_label": {
            label: sum(
                1
                for r in records
                if labels[r.question_id] == label and r.feature_map["primary_is_truncated"] is True
            )
            for label in cp.LABELS
        },
        "llm_assisted_audit": {
            "provenance": "llm_assisted_exploratory; not human ground truth; never sets a label",
            "audited_items": len(audited),
            "judgements_by_policy_label": audit_by_label,
            "ambiguous_records_audited": sum(
                1 for a in audited if labels[a.question_id] == cp.AMBIGUOUS
            ),
            "acceptable_but_policy_incorrect": {
                "count": len(missed),
                "by_stratum": _distribution([a.stratum for a in missed]),
                "reason_codes": _distribution([c for a in missed for c in a.reason_codes]),
                "with_reverse_containment": sum(
                    1 for p in missed_profiles if p[ms.PREDICTION_IN_ALIAS]
                ),
                "with_no_containment": sum(
                    1
                    for p in missed_profiles
                    if not p[ms.PREDICTION_IN_ALIAS] and not p[ms.ALIAS_IN_PREDICTION]
                ),
            },
            "unacceptable_but_policy_correct": sum(
                1
                for a in audited
                if a.judgement == UNACCEPTABLE and labels[a.question_id] == cp.CORRECT
            ),
        },
        "auroc_determinate_subset": auroc_table(records, labels),
    }


def cross_check(policy: Mapping[str, Any], sensitivity: Mapping[str, Any]) -> dict[str, bool]:
    """Counts must equal those implied by the completed sensitivity analysis (D34)."""
    full = sensitivity["full_pilot"]
    exact, forward = full[ms.EXACT], full[ms.FORWARD]
    audit_exact = sensitivity["audit_comparison"][ms.EXACT]["overall"]
    audit_forward = sensitivity["audit_comparison"][ms.FORWARD]["overall"]
    counts = policy["label_counts"]
    on_ambiguous = policy["llm_assisted_audit"]["judgements_by_policy_label"][cp.AMBIGUOUS]
    newly = {
        key: audit_forward[key] - audit_exact[key]
        for key in ("candidate_positive_llm_acceptable", "candidate_positive_llm_unacceptable")
    }
    not_binary = {
        judgement: audit_forward["not_binary"][judgement]["candidate_positive"]
        - audit_exact["not_binary"][judgement]["candidate_positive"]
        for judgement in ("ambiguous", "cannot_determine")
    }
    missed = policy["llm_assisted_audit"]["acceptable_but_policy_incorrect"]["count"]
    return {
        "correct_equals_exact_correct": counts[cp.CORRECT] == exact["labelled_correct"],
        "ambiguous_equals_forward_changed": counts[cp.AMBIGUOUS] == forward["changed_from_exact"],
        "incorrect_equals_forward_incorrect": counts[cp.INCORRECT] == forward["labelled_incorrect"],
        "ambiguous_ids_equal_forward_changed_ids": policy["ambiguous_question_ids_sha256"]
        == forward["changed_question_ids_sha256"],
        "audit_acceptable_on_ambiguous_matches": on_ambiguous[ACCEPTABLE]
        == newly["candidate_positive_llm_acceptable"],
        "audit_unacceptable_on_ambiguous_matches": on_ambiguous[UNACCEPTABLE]
        == newly["candidate_positive_llm_unacceptable"],
        "audit_not_binary_on_ambiguous_matches": all(
            on_ambiguous[j] == n for j, n in not_binary.items()
        ),
        "audit_acceptable_left_incorrect_matches": missed
        == audit_forward["candidate_negative_llm_acceptable"],
    }


# --- tracked report -----------------------------------------------------------------------------


def _f(value: Any) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _dist(values: Mapping[str, int]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in values.items()) or "none"


def render_markdown(
    policy: Mapping[str, Any],
    sensitivity: Mapping[str, Any],
    inputs: Mapping[str, Any],
    artifact_sha256: str,
) -> str:
    counts = policy["label_counts"]
    audit = policy["llm_assisted_audit"]
    missed = audit["acceptable_but_policy_incorrect"]
    full = sensitivity["full_pilot"]
    audit_s = sensitivity["audit_comparison"]
    risk = sensitivity["risk_categories_among_changed"]
    on_ambiguous = audit["judgements_by_policy_label"][cp.AMBIGUOUS]
    lines = [
        "# Correctness policy `exact_with_forward_containment_ambiguity_v1`",
        "",
        "Generated by `experiments/apply_correctness_policy.py run --write-doc`"
        " (`DECISIONS.md` D35). Rule definitions and aggregate results only.",
        "",
        "> **Read this first.**",
        "> - Exact matching (`nfkc_casefold_unicode_punctuation_articles_v1`, D29) is the"
        " only automatic route to `correct`. Forward whole-token containment produces"
        " `ambiguous`, never `correct`.",
        "> - The policy was chosen from development sensitivity evidence (D34) on the 500"
        " source-train pilot records. No source validation or test record was read or used.",
        "> - The audit evidence below is an **LLM-assisted exploratory review**, not human"
        " ground truth. It does not resolve any ambiguous label and never sets a label.",
        "> - `docs/PILOT_RESULTS.md` still describes the original exact-only run. Its headline"
        " numbers are not restated under this policy there.",
        "",
        "## Policy",
        "",
        "For one primary answer and its sanitized original aliases (a list or tuple, source"
        " order kept):",
        "",
        "1. Run the production exact matcher `match_answer_aliases()` unchanged. If any alias"
        " matches exactly, the label is `correct`, with the first exact alias as evidence."
        " An exact alias takes priority even when an earlier alias would match by containment.",
        "2. Otherwise check only `forward_whole_token_containment_v1`: the complete normalized"
        " alias token sequence must occur contiguously inside the normalized prediction token"
        " sequence (whole tokens from `str.split()` on the D29 normalized text). The first"
        " such alias in source order and its token span are recorded, and the label is"
        " `ambiguous` with reason `forward_containment_without_exact_match`.",
        "3. Otherwise the label is `incorrect`. An answer that normalizes to an empty string"
        " is `incorrect`. Invalid aliases fail exactly as in the production matcher.",
        "",
        "Never used: reverse containment (prediction inside an alias), symmetric or guarded"
        " containment, substrings inside tokens, fuzzy matching, synonyms, embeddings, NLI,"
        " a judge, or audit decisions.",
        "",
        "## Why reverse containment was rejected",
        "",
        "A prediction contained in a longer alias is usually a shorter, broader answer, such as"
        " one word of a multi-word name, that can identify something else. In the D34"
        " sensitivity analysis, symmetric containment relabelled"
        f" {full[ms.SYMMETRIC]['changed_from_exact']}"
        f" pilot records against {full[ms.FORWARD]['changed_from_exact']} for forward containment;"
        f" {risk[ms.SYMMETRIC]['reverse_only_containment']} of the additional records matched"
        " only in the"
        " reverse direction. On the binary LLM-assisted audit items, rules that accepted reverse"
        " containment labelled more LLM-assisted unacceptable answers correct (symmetric"
        f" {audit_s[ms.SYMMETRIC]['overall']['candidate_positive_llm_unacceptable']}, guarded"
        f" {audit_s[ms.GUARDED]['overall']['candidate_positive_llm_unacceptable']}, forward"
        f" {audit_s[ms.FORWARD]['overall']['candidate_positive_llm_unacceptable']}). Forward"
        " containment is not promoted either: it can still include a wrong extra entity or"
        " qualifier, so it is held out as `ambiguous` instead of being called correct.",
        "",
        "## Meaning of `ambiguous`",
        "",
        "`ambiguous` means only that the deterministic automatic rules cannot assign a"
        " sufficiently reliable binary correctness label. It does **not** mean that the"
        " question is ambiguous, that the answer is half correct, that its risk is 50%, or"
        " that the model is uncertain.",
        "",
        "## Treatment in training, calibration and metrics",
        "",
        "- Ambiguous records are counted and reported for every set.",
        "- They receive no binary target (`secondlook.correctness.binary_target` returns"
        " `None`) and are excluded from primary binary training targets, calibration fitting,"
        " AUROC, AUPRC, Brier score, ECE and selective accuracy.",
        "- They are retained for sensitivity analysis and remain available for later manual or"
        " judge evaluation (`EXPERIMENT_CONTRACT.md` §3).",
        "- **Future runs:** new training and calibration evaluation runs must record the"
        " correctness-policy version, use an evaluation schema that supports all three labels,"
        " and must not give ambiguous records a binary target. Old pilot evaluation rows stay"
        " valid under their original exact-only schema; nothing is migrated or deleted.",
        "",
        "## Pilot effect (development data only)",
        "",
        f"- Inputs: evaluation run `{inputs['evaluation_run_id']}`; matching-sensitivity"
        f" artifact SHA-256 `{inputs['sensitivity_artifact_sha256']}`; audit decisions"
        f" SHA-256 `{inputs['audit_decisions_sha256']}`.",
        f"- Records: {inputs['evaluation_records']} evaluated;"
        f" {inputs['cant_tell_records_not_assessed']} can't-tell records not assessed.",
        f"- Detailed per-record artifact (git-ignored) SHA-256: `{artifact_sha256}`.",
        "",
        "| Records | Correct | Ambiguous | Incorrect | Ambiguity rate | Determinate"
        " | Determinate exact accuracy |",
        "|---|---|---|---|---|---|---|",
        f"| {policy['records']} | {counts[cp.CORRECT]} | {counts[cp.AMBIGUOUS]} |"
        f" {counts[cp.INCORRECT]} | {_f(policy['ambiguity_rate'])} |"
        f" {policy['determinate_records']} | {_f(policy['determinate_exact_accuracy'])} |",
        "",
        "Determinate exact accuracy is correct / (correct + incorrect). The original exact-only"
        " pilot labels stay as recorded in `PILOT_RESULTS.md`.",
        "",
        "Ambiguous records:",
        "",
        f"- cluster count: {_dist(policy['ambiguous_cluster_count_distribution'])}",
        "- dominant cluster share: "
        f"{_dist(policy['ambiguous_dominant_cluster_share_distribution'])}",
        f"- all samples in one cluster: {policy['ambiguous_full_agreement']};"
        " primary answer in a largest cluster:"
        f" {policy['ambiguous_primary_matches_largest_cluster']}",
        f"- truncated primary answers: {policy['primary_truncated_by_label'][cp.AMBIGUOUS]}"
        f" (correct {policy['primary_truncated_by_label'][cp.CORRECT]}, incorrect"
        f" {policy['primary_truncated_by_label'][cp.INCORRECT]})",
        f"- ambiguous-ID digest (SHA-256 of the canonical JSON list of sorted IDs):"
        f" `{policy['ambiguous_question_ids_sha256']}`",
        "",
        "| Answer type | Correct | Ambiguous | Incorrect |",
        "|---|---|---|---|",
    ]
    types = sorted({t for d in policy["answer_type_by_label"].values() for t in d})
    for name in types:
        cells = [str(policy["answer_type_by_label"][label].get(name, 0)) for label in cp.LABELS]
        lines.append(f"| {name} | {cells[0]} | {cells[2]} | {cells[1]} |")
    lines += [
        "",
        "## LLM-assisted audit cross-check (exploratory only)",
        "",
        "These are **LLM-assisted judgements** (positions 1-5 ChatGPT-assisted, positions"
        " 6-80 Claude-assisted). They are not human ground truth and they do not resolve the"
        " ambiguous labels. They motivated conservative exclusion rather than automatic"
        " promotion: most forward-contained answers were judged acceptable, but not all.",
        "",
        f"- Ambiguous pilot records that were audited: {audit['ambiguous_records_audited']}"
        f" of {counts[cp.AMBIGUOUS]}.",
        f"- Their LLM-assisted judgements: acceptable {on_ambiguous[ACCEPTABLE]}, unacceptable"
        f" {on_ambiguous[UNACCEPTABLE]}, ambiguous {on_ambiguous['ambiguous']}, cannot_determine"
        f" {on_ambiguous['cannot_determine']}.",
        f"- LLM-assisted acceptable items that this policy still labels `incorrect`:"
        f" {missed['count']} (strata: {_dist(missed['by_stratum'])}). Of these,"
        f" {missed['with_reverse_containment']} involve reverse containment, which the policy"
        f" rejects by design, and {missed['with_no_containment']} involve no containment."
        f" Reason codes recorded for them: {_dist(missed['reason_codes'])}.",
        f"- LLM-assisted unacceptable items that this policy labels `correct`:"
        f" {audit['unacceptable_but_policy_correct']}.",
        "",
        "## Single-feature AUROC on the determinate subset",
        "",
        "Positive class: incorrect (correct = 0, incorrect = 1, ambiguous excluded)."
        " Tie-aware, with the directions declared before the pilot run (D32). The comparison"
        " column is the original exact-label pilot AUROC over all records. No calibrated score,"
        " threshold or combined model is computed.",
        "",
        "| Feature | n correct | n incorrect | excluded ambiguous | AUROC | original exact"
        " | change |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in policy["auroc_determinate_subset"].items():
        change = "n/a" if row["change"] is None else f"{row['change']:+.3f}"
        lines.append(
            f"| `{name}` | {row['n_correct']} | {row['n_incorrect']} |"
            f" {row['n_excluded_ambiguous']} | {_f(row['auroc_determinate'])} |"
            f" {_f(row['auroc_original_exact'])} | {change} |"
        )
    lines += [
        "",
        "## Known limitations",
        "",
        "- Chosen on one development pilot (one source split, model, prompt and seed); the"
        " ambiguity rate on other data is unknown.",
        "- Exact matching still misses valid paraphrases, reorderings, reverse-containment"
        " cases and alias gaps; those stay `incorrect`.",
        "- Forward containment does not imply correctness; ambiguous records need later"
        " manual or judge review before they can carry a binary label.",
        "- The audit evidence is LLM-assisted, from two assistants, with no human second"
        " review. Genuine human review remains desirable.",
        "- Excluding ambiguous records changes the evaluated population; determinate-subset"
        " metrics are not directly comparable with all-record metrics.",
        "",
        "## Data use",
        "",
        "Only the 500 source-train pilot records were used. Source validation and test were"
        " not read or processed. No model was loaded, nothing was downloaded, and neither"
        " pilot DuckDB file nor any audit file was modified.",
        "",
    ]
    return "\n".join(lines)


# --- inputs and commands ------------------------------------------------------------------------


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root: Path = args.root.resolve()

    def resolve(value: Path | None, default: PurePosixPath) -> Path:
        return (value if value is not None else root / default).resolve()

    return {
        "root": root,
        "evaluation_db": resolve(args.evaluation_db, pilot_cli.EVALUATION_DB),
        "selection": resolve(args.selection, audit_cli.SELECTION),
        "decisions": resolve(args.decisions, audit_cli.DECISIONS),
        "provenance": resolve(args.provenance, sensitivity_cli.PROVENANCE),
        "sensitivity": resolve(args.sensitivity, sensitivity_cli.ARTIFACT),
        "artifact": resolve(args.artifact, ARTIFACT),
        "doc": resolve(args.doc, TRACKED_DOC),
    }


def compute(
    paths: dict[str, Path], expectations: ms.InputExpectations, sensitivity_sha256: str
) -> tuple[bytes, str]:
    manifest, records = pilot_cli.load_verified_pilot(paths["root"], None)
    jsonl = paths["root"] / manifest["local_output"]["relative_path"]
    answer_types: dict[str, str | None] = {}
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)["example"]
        if example["source_split"] != "train":
            raise PolicyRunError("pilot holds a non-train record")
        answer_types[example["question_id"]] = example.get("answer_type")
    aliases = {r.question_id: r.usable_aliases for r in records}

    from secondlook.evaluation_storage import EvaluationStore

    with EvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
        run_id = pilot_cli._select_run(ledger, None)
        if run_id != expectations.evaluation_run_id:
            raise PolicyRunError("ledger run ID differs from the expected run")
        run_config = ledger.run_config(run_id)
        if run_config is None or run_config.get("pilot") != pilot_cli.pilot_identity(manifest):
            raise PolicyRunError("the ledger run was not made from this pilot")
        evaluations = ledger.records(run_id)
    if len(evaluations) != expectations.record_count or {e.question_id for e in evaluations} != set(
        aliases
    ):
        raise PolicyRunError(f"expected {expectations.record_count} matching ledger records")

    selection = la.load_selection(paths["selection"])
    if (
        selection.audit_selection_id != expectations.audit_selection_id
        or selection.evaluation_run_id != run_id
    ):
        raise PolicyRunError("audit selection identity differs from the expected one")
    decisions_sha256 = hashlib.sha256(paths["decisions"].read_bytes()).hexdigest()
    if decisions_sha256 != expectations.decisions_sha256:
        raise PolicyRunError("decisions file hash differs from the expected hash")
    decisions = la.load_decisions(paths["decisions"], selection)
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    ms.validate_provenance(provenance, expectations, decisions_sha256)
    rows = ms.audit_rows(selection.items, decisions, expectations)
    audited = [
        AuditedItem(row.question_id, row.stratum, row.judgement, decision.reason_codes)
        for row, decision in zip(rows, decisions, strict=True)
    ]

    sensitivity_bytes = paths["sensitivity"].read_bytes()
    if hashlib.sha256(sensitivity_bytes).hexdigest() != sensitivity_sha256:
        raise PolicyRunError("matching-sensitivity artifact hash differs from the expected hash")
    sensitivity = json.loads(sensitivity_bytes)["aggregate"]
    s_inputs = sensitivity["inputs"]
    if (
        s_inputs["evaluation_run_id"] != run_id
        or s_inputs["audit_selection_id"] != expectations.audit_selection_id
        or s_inputs["audit_decisions_sha256"] != decisions_sha256
    ):
        raise PolicyRunError("matching-sensitivity artifact was made from different inputs")

    ordered = sorted(
        (e for e in evaluations if e.analysis_status == "complete"), key=lambda e: e.ordinal
    )
    assessments: dict[str, cp.CorrectnessAssessment] = {}
    for record in ordered:
        assert record.primary_answer_text is not None
        assessment = cp.assess_answer_correctness(
            record.primary_answer_text, list(aliases[record.question_id])
        )
        if (
            assessment.exact.label != record.correctness_label
            or assessment.exact.matched_alias_index != record.matched_alias_index
        ):
            raise PolicyRunError("the exact matcher does not reproduce a stored ledger label")
        assessments[record.question_id] = assessment
    policy = aggregate(ordered, assessments, answer_types, audited, aliases)
    checks = cross_check(policy, sensitivity)
    if not all(checks.values()):
        failed = ", ".join(name for name, ok in checks.items() if not ok)
        raise PolicyRunError(f"policy counts differ from the sensitivity analysis: {failed}")
    policy["cross_checks_against_sensitivity"] = checks

    audit_of = {a.question_id: a for a in audited}
    details = [
        {
            "ordinal": r.ordinal,
            "question_id": r.question_id,
            "answer_type": answer_types[r.question_id],
            "old_exact_label": r.correctness_label,
            "policy_label": assessments[r.question_id].label,
            "binary_target": cp.binary_target(assessments[r.question_id].label),
            "assessment": assessments[r.question_id].to_dict(),
            "features": r.feature_map,
            "llm_assisted_audit_judgement": None
            if r.question_id not in audit_of
            else audit_of[r.question_id].judgement,
        }
        for r in ordered
    ]
    inputs = {
        "evaluation_run_id": run_id,
        "audit_selection_id": expectations.audit_selection_id,
        "audit_decisions_sha256": decisions_sha256,
        "sensitivity_artifact_sha256": sensitivity_sha256,
        "evaluation_records": len(evaluations),
        "cant_tell_records_not_assessed": len(evaluations) - len(ordered),
    }
    text = json.dumps(
        {"inputs": inputs, "aggregate": policy, "records": details},
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    artifact = (text + "\n").encode("utf-8")
    document = render_markdown(policy, sensitivity, inputs, hashlib.sha256(artifact).hexdigest())
    pilot_cli.check_no_protected_text(document, records, evaluations)
    return artifact, document


def _summary(artifact: bytes, document: str) -> dict[str, Any]:
    policy = json.loads(artifact)["aggregate"]
    return {
        "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
        "report_sha256": hashlib.sha256(document.encode("utf-8")).hexdigest(),
        "policy_version": policy["policy"]["policy_version"],
        "label_counts": policy["label_counts"],
        "cross_checks_against_sensitivity": policy["cross_checks_against_sensitivity"],
    }


def cmd_run(args: argparse.Namespace, paths: dict[str, Path], out: Output) -> int:
    artifact, document = compute(
        paths, sensitivity_cli._expectations(args), args.expected_sensitivity_sha256
    )
    paths["artifact"].parent.mkdir(parents=True, exist_ok=True)
    la.write_atomic(paths["artifact"], artifact)
    if args.write_doc:
        la.write_atomic(paths["doc"], document.encode("utf-8"))
    out(json.dumps({**_summary(artifact, document), "report_written": args.write_doc}, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace, paths: dict[str, Path], out: Output) -> int:
    artifact, document = compute(
        paths, sensitivity_cli._expectations(args), args.expected_sensitivity_sha256
    )
    checks = {
        "artifact_matches_recomputation": paths["artifact"].is_file()
        and paths["artifact"].read_bytes() == artifact,
        "report_matches_recomputation": paths["doc"].is_file()
        and paths["doc"].read_bytes() == document.encode("utf-8"),
    }
    out(json.dumps({**_summary(artifact, document), "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


def _parser() -> argparse.ArgumentParser:
    defaults = ms.InputExpectations()
    parser = argparse.ArgumentParser(
        prog="apply_correctness_policy.py",
        description="Apply exact_with_forward_containment_ambiguity_v1 to the pilot "
        "(development only; no inference; old stores are read-only).",
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    for name, help_text in (
        ("--evaluation-db", "evaluation ledger"),
        ("--selection", "ignored audit selection"),
        ("--decisions", "ignored audit decisions"),
        ("--provenance", "ignored audit provenance"),
        ("--sensitivity", "ignored matching-sensitivity artifact"),
        ("--artifact", "ignored detailed output"),
        ("--doc", "tracked aggregate report"),
    ):
        parser.add_argument(name, type=Path, default=None, help=help_text)
    parser.add_argument("--expected-run-id", default=defaults.evaluation_run_id)
    parser.add_argument("--expected-selection-id", default=defaults.audit_selection_id)
    parser.add_argument("--expected-decisions-sha256", default=defaults.decisions_sha256)
    parser.add_argument("--expected-sensitivity-sha256", default=SENSITIVITY_ARTIFACT_SHA256)
    parser.add_argument("--expected-records", type=int, default=defaults.record_count)
    parser.add_argument("--expected-decisions", type=int, default=defaults.decision_count)
    parser.add_argument(
        "--expected-reviewer-group",
        action="append",
        default=[],
        metavar="FIRST-LAST=REVIEWER",
        help="expected provenance split (default: 1-5=ChatGPT-assisted, 6-80=Claude-assisted)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="assess the pilot and write the ignored artifact")
    run.add_argument("--write-doc", action="store_true", help="also write the tracked report")
    commands.add_parser("verify", help="recompute and require byte-identical outputs")
    return parser


def main(argv: Sequence[str] | None = None, *, out: Output = print) -> int:
    args = _parser().parse_args(argv)
    handlers = {"run": cmd_run, "verify": cmd_verify}
    try:
        return handlers[args.command](args, _paths(args), out)
    except (
        PolicyRunError,
        ms.MatchingSensitivityError,
        cp.CorrectnessError,
        la.LabelAuditError,
        pilot_cli.PilotRunError,
        OSError,
        ValueError,
    ) as error:
        out(f"error: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
