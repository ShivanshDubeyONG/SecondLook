"""Tests for experiments/apply_correctness_policy.py that load no model.

Every question, alias, answer, feature value and judgement here is SYNTHETIC. End-to-end
tests reuse the temporary pilot, ledger, audit and provenance built for the
matching-sensitivity CLI tests. Nothing here feeds reported results.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import analyze_matching_sensitivity as sensitivity_cli
import apply_correctness_policy as cli
from secondlook import correctness as cp
from secondlook.evaluation import FEATURE_FIELDS, TIMING_FIELDS, EvaluationRecord
from test_analyze_matching_sensitivity import build_env
from test_audit_triviaqa_labels import IDS, PROTECTED

REPOSITORY = Path(__file__).resolve().parents[1]

# SYNTHETIC: (question ID, prediction, aliases, mean_nll, cluster count, share)
ROWS: list[tuple[str, str, tuple[str, ...], float, int, float]] = [
    ("syn-a", "Zorvin", ("Zorvin",), 0.1, 1, 1.0),  # correct
    ("syn-b", "Captain Quell", ("Quell",), 0.2, 1, 1.0),  # ambiguous
    ("syn-c", "Tarn", ("Tarn Vex",), 0.7, 3, 0.4),  # reverse only: incorrect
    ("syn-d", "Mozz", ("Bleck",), 0.8, 4, 0.4),  # incorrect
    ("syn-e", "Krell", ("Krell",), 0.3, 1, 1.0),  # correct
]


def _record(ordinal: int, row: tuple[str, str, tuple[str, ...], float, int, float]) -> Any:
    qid, prediction, aliases, nll, clusters, share = row
    exact = cp.assess_answer_correctness(prediction, list(aliases)).exact
    values: dict[str, Any] = dict.fromkeys((*FEATURE_FIELDS, *TIMING_FIELDS), 0.0)
    values |= {
        "mean_nll": nll,
        "logprob_p10": -nll,
        "mean_token_entropy": nll,
        "minimum_selected_probability_diagnostic": 1 - nll,
        "sample_semantic_entropy": nll,
        "dominant_cluster_share": share,
        "cluster_count": clusters,
        "primary_is_truncated": ordinal == 1,
        "primary_matches_largest_cluster": True,
    }
    return EvaluationRecord(
        evaluation_run_id="synthetic",
        ordinal=ordinal,
        question_id=qid,
        analysis_id=f"a{ordinal}",
        analysis_status="complete",
        failed_stage=None,
        failure_reason_code=None,
        primary_answer_text=prediction,
        correctness_label=exact.label,
        matched_alias_index=exact.matched_alias_index,
        usable_alias_count=len(aliases),
        features=tuple((n, values[n]) for n in (*FEATURE_FIELDS, *TIMING_FIELDS)),
    )


def _aggregate() -> dict[str, Any]:
    records = [_record(i, row) for i, row in enumerate(ROWS)]
    assessments = {r[0]: cp.assess_answer_correctness(r[1], list(r[2])) for r in ROWS}
    audited = [
        cli.AuditedItem("syn-b", "alias_overlap_incorrect", "acceptable", ("containment",)),
        cli.AuditedItem("syn-c", "alias_overlap_incorrect", "acceptable", ("missing_detail",)),
        cli.AuditedItem("syn-d", "other_incorrect", "unacceptable", ("prediction_wrong",)),
        cli.AuditedItem("syn-e", "exact_correct", "acceptable", ("exact_surface_match",)),
    ]
    return cli.aggregate(
        records,
        assessments,
        {r[0]: "Synthetic" for r in ROWS},
        audited,
        {r[0]: r[2] for r in ROWS},
    )


def test_pilot_aggregate_from_synthetic_records() -> None:
    agg = _aggregate()
    assert agg["label_counts"] == {"correct": 2, "incorrect": 2, "ambiguous": 1}
    assert agg["ambiguity_rate"] == pytest.approx(0.2)
    assert agg["determinate_records"] == 4
    assert agg["determinate_exact_accuracy"] == pytest.approx(0.5)
    assert agg["ambiguous_cluster_count_distribution"] == {"1": 1}
    assert agg["ambiguous_full_agreement"] == 1
    assert agg["primary_truncated_by_label"] == {"correct": 0, "incorrect": 0, "ambiguous": 1}
    assert agg["ambiguous_question_ids_sha256"] == hashlib.sha256(b'["syn-b"]').hexdigest()
    audit = agg["llm_assisted_audit"]
    assert "not human ground truth" in audit["provenance"]
    assert audit["judgements_by_policy_label"]["ambiguous"]["acceptable"] == 1
    missed = audit["acceptable_but_policy_incorrect"]
    assert missed["count"] == 1 and missed["with_reverse_containment"] == 1
    assert missed["reason_codes"] == {"missing_detail": 1}
    assert audit["unacceptable_but_policy_correct"] == 0


def test_ambiguous_records_are_excluded_from_binary_metrics() -> None:
    records = [_record(i, row) for i, row in enumerate(ROWS)]
    labels = {r[0]: cp.assess_answer_correctness(r[1], list(r[2])).label for r in ROWS}
    values, targets, excluded = cli.determinate_rows(records, labels, "mean_nll")
    assert excluded == 1 and len(values) == 4
    assert 0.2 not in values  # the ambiguous record's value
    assert targets == [False, True, True, False]
    row = _aggregate()["auroc_determinate_subset"]["mean_nll"]
    assert (row["n_correct"], row["n_incorrect"], row["n_excluded_ambiguous"]) == (2, 2, 1)
    assert row["auroc_determinate"] == 1.0
    # all records under the original exact labels: the ambiguous 0.2 counts as incorrect
    assert row["auroc_original_exact"] == pytest.approx(5 / 6)
    assert row["change"] == pytest.approx(1 - 5 / 6)


def test_missing_class_is_unavailable() -> None:
    records = [_record(3, ROWS[3])]
    table = cli.auroc_table(records, {"syn-d": cp.INCORRECT})
    assert table["mean_nll"]["auroc_determinate"] is None
    assert table["mean_nll"]["unavailable_reason"] == "no_correct_records"


# --- end to end -----------------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    built = build_env(tmp_path)
    out = built["out"]
    lines: list[str] = []
    assert sensitivity_cli.main([*built["args"], "run"], out=lines.append) == 0
    sha = hashlib.sha256((out / "sensitivity.json").read_bytes()).hexdigest()
    args = list(built["args"])
    for flag in ("--artifact", "--doc"):
        index = args.index(flag)
        del args[index : index + 2]
    args += [
        "--sensitivity",
        str(out / "sensitivity.json"),
        "--expected-sensitivity-sha256",
        sha,
        "--artifact",
        str(out / "policy.json"),
        "--doc",
        str(out / "CORRECTNESS_POLICY.md"),
    ]
    return {"out": out, "args": args}


def run(args: list[str], *command: str) -> tuple[int, str]:
    lines: list[str] = []
    code = cli.main([*args, *command], out=lines.append)
    return code, "\n".join(lines)


def test_run_verify_determinism_and_cross_checks(env: dict[str, Any]) -> None:
    out, args = env["out"], env["args"]
    code, text = run(args, "run", "--write-doc")
    assert code == 0, text
    summary = json.loads(text)
    assert summary["label_counts"] == {"correct": 2, "incorrect": 3, "ambiguous": 1}
    assert all(summary["cross_checks_against_sensitivity"].values())
    artifact = (out / "policy.json").read_bytes()
    doc = (out / "CORRECTNESS_POLICY.md").read_bytes()
    assert run(args, "run", "--write-doc")[0] == 0
    assert (out / "policy.json").read_bytes() == artifact
    assert (out / "CORRECTNESS_POLICY.md").read_bytes() == doc
    code, text = run(args, "verify")
    assert code == 0 and all(json.loads(text)["checks"].values())
    data = json.loads(artifact)
    assert data["inputs"]["cant_tell_records_not_assessed"] == 1
    record = next(r for r in data["records"] if r["policy_label"] == "ambiguous")
    assert record["binary_target"] is None and record["old_exact_label"] == "incorrect"
    assert record["assessment"]["ambiguity_reason"] == cp.AMBIGUITY_REASON
    assert "mean_nll" in record["features"]


def test_tracked_report_content(env: dict[str, Any]) -> None:
    out, args = env["out"], env["args"]
    assert run(args, "run", "--write-doc")[0] == 0
    text = (out / "CORRECTNESS_POLICY.md").read_text(encoding="utf-8")
    for protected in PROTECTED:
        assert protected not in text
    assert str(out) not in text
    for required in (
        "LLM-assisted exploratory review",
        "not human ground truth",
        "do not resolve the",
        "conservative exclusion rather than automatic",
        "Why reverse containment was rejected",
        "does **not** mean",
        "Source validation and test were not read",
        "no binary target",
    ):
        assert required in text, required
    assert IDS[0] in (out / "policy.json").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--expected-sensitivity-sha256", "0" * 64),
        ("--expected-run-id", "other"),
        ("--expected-decisions-sha256", "0" * 64),
        ("--expected-selection-id", "0" * 64),
    ],
)
def test_identity_mismatch_stops(env: dict[str, Any], flag: str, value: str) -> None:
    args = list(env["args"])
    args[args.index(flag) + 1] = value
    code, text = run(args, "run")
    assert code == 1 and text.startswith("error:")
    assert not (env["out"] / "policy.json").exists()


def test_count_discrepancy_with_sensitivity_stops(env: dict[str, Any]) -> None:
    path = env["out"] / "sensitivity.json"
    data = json.loads(path.read_bytes())
    data["aggregate"]["full_pilot"]["forward_whole_token_containment_v1"]["changed_from_exact"] = 9
    path.write_text(json.dumps(data), encoding="utf-8")
    args = list(env["args"])
    args[args.index("--expected-sensitivity-sha256") + 1] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    code, text = run(args, "run")
    assert code == 1 and "ambiguous_equals_forward_changed" in text


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_database_or_network_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import apply_correctness_policy as m\n"
        "for argv in (['--help'], ['run', '--help'], ['verify', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb', 'socket'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    assert "--write-doc" in result.stdout


def test_run_loads_no_model_and_opens_no_socket(env: dict[str, Any]) -> None:
    result = _subprocess(
        "import sys\n"
        "def hook(event, args):\n"
        "    if event.startswith('socket.'):\n"
        "        raise RuntimeError('network access: ' + event)\n"
        "sys.addaudithook(hook)\n"
        "import apply_correctness_policy as m\n"
        f"assert m.main({env['args']!r} + ['run']) == 0\n"
        "for name in ('torch', 'transformers'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr + result.stdout
