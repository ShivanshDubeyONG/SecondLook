"""Matching-rule sensitivity analysis on the TriviaQA pilot (``docs/DECISIONS.md`` D34).

Commands:
    run      verify every input identity and hash, apply the four predeclared rules to the
             500 pilot records and the 80 audit items, and write the git-ignored detailed
             artifact; with ``--write-doc`` also write the tracked aggregate-only report
    verify   recompute in memory and require the artifact (and the report, if present) to
             be byte-identical

Development sensitivity analysis only. The exact matcher stays authoritative, no rule is
selected, and the audit is an LLM-assisted exploratory review, not human ground truth.
Reads only the pilot JSONL (source train), the evaluation ledger and the ignored audit
files. Loads no model, opens no model cache and downloads nothing; ``--help`` imports no
torch, transformers or DuckDB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import audit_triviaqa_labels as audit_cli  # noqa: E402
import run_triviaqa_pilot as pilot_cli  # noqa: E402
from secondlook import label_audit as la  # noqa: E402
from secondlook import matching_sensitivity as ms  # noqa: E402

ARTIFACT = PurePosixPath("artifacts/evaluation/triviaqa_matching_sensitivity_v1.json")
PROVENANCE = PurePosixPath("artifacts/evaluation/triviaqa_label_audit_v1_review_provenance.json")
TRACKED_DOC = PurePosixPath("docs/MATCHING_SENSITIVITY.md")

Output = Callable[[str], None]


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root: Path = args.root.resolve()

    def resolve(value: Path | None, default: PurePosixPath) -> Path:
        return (value if value is not None else root / default).resolve()

    return {
        "root": root,
        "evaluation_db": resolve(args.evaluation_db, pilot_cli.EVALUATION_DB),
        "selection": resolve(args.selection, audit_cli.SELECTION),
        "decisions": resolve(args.decisions, audit_cli.DECISIONS),
        "provenance": resolve(args.provenance, PROVENANCE),
        "artifact": resolve(args.artifact, ARTIFACT),
        "doc": resolve(args.doc, TRACKED_DOC),
    }


def _expectations(args: argparse.Namespace) -> ms.InputExpectations:
    groups = (
        tuple(
            (positions, reviewer)
            for positions, reviewer in (g.split("=", 1) for g in args.expected_reviewer_group)
        )
        or ms.InputExpectations().reviewer_groups
    )
    return ms.InputExpectations(
        evaluation_run_id=args.expected_run_id,
        audit_selection_id=args.expected_selection_id,
        decisions_sha256=args.expected_decisions_sha256,
        record_count=args.expected_records,
        decision_count=args.expected_decisions,
        reviewer_groups=groups,
    )


def compute(paths: dict[str, Path], expectations: ms.InputExpectations) -> tuple[bytes, str]:
    """Verify all inputs and return (artifact bytes, tracked report text)."""
    manifest, records = pilot_cli.load_verified_pilot(paths["root"], None)
    jsonl = paths["root"] / manifest["local_output"]["relative_path"]
    answer_types: dict[str, str | None] = {}
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        example = json.loads(line)["example"]
        if example["source_split"] != "train":
            raise ms.MatchingSensitivityError("pilot holds a non-train record")
        answer_types[example["question_id"]] = example.get("answer_type")
    pilot = {
        r.question_id: ms.PilotItem(r.question_id, r.usable_aliases, answer_types[r.question_id])
        for r in records
    }

    from secondlook.evaluation_storage import EvaluationStore

    with EvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
        run_id = pilot_cli._select_run(ledger, None)
        if run_id != expectations.evaluation_run_id:
            raise ms.MatchingSensitivityError("ledger run ID differs from the expected run")
        run_config = ledger.run_config(run_id)
        if run_config is None or run_config.get("pilot") != pilot_cli.pilot_identity(manifest):
            raise ms.MatchingSensitivityError("the ledger run was not made from this pilot")
        evaluations = ledger.records(run_id)

    selection = la.load_selection(paths["selection"])
    if selection.audit_selection_id != expectations.audit_selection_id:
        raise ms.MatchingSensitivityError("audit selection ID differs from the expected one")
    if selection.evaluation_run_id != run_id:
        raise ms.MatchingSensitivityError("audit selection belongs to another evaluation run")
    decisions_sha256 = hashlib.sha256(paths["decisions"].read_bytes()).hexdigest()
    if decisions_sha256 != expectations.decisions_sha256:
        raise ms.MatchingSensitivityError("decisions file hash differs from the expected hash")
    decisions = la.load_decisions(paths["decisions"], selection)
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    ms.validate_provenance(provenance, expectations, decisions_sha256)
    rows = ms.audit_rows(selection.items, decisions, expectations)

    aggregate, details = ms.analyze(
        pilot, evaluations, rows, evaluation_run_id=run_id, expectations=expectations
    )
    artifact = ms.artifact_bytes(aggregate, details)
    document = ms.render_markdown(aggregate, hashlib.sha256(artifact).hexdigest())
    pilot_cli.check_no_protected_text(document, records, evaluations)
    return artifact, document


def _report(artifact: bytes, document: str) -> dict[str, Any]:
    aggregate = json.loads(artifact)["aggregate"]
    return {
        "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
        "report_sha256": hashlib.sha256(document.encode("utf-8")).hexdigest(),
        "authoritative_matching_rule": aggregate["authoritative_matching_rule"],
        "candidate_rule_selected": aggregate["candidate_rule_selected"],
        "labelled_correct": {
            rule: v["labelled_correct"] for rule, v in aggregate["full_pilot"].items()
        },
        "audit_agreement": {
            rule: v["overall"]["agreement"] for rule, v in aggregate["audit_comparison"].items()
        },
    }


def cmd_run(args: argparse.Namespace, out: Output) -> int:
    paths = _paths(args)
    artifact, document = compute(paths, _expectations(args))
    paths["artifact"].parent.mkdir(parents=True, exist_ok=True)
    la.write_atomic(paths["artifact"], artifact)
    if args.write_doc:
        la.write_atomic(paths["doc"], document.encode("utf-8"))
    out(json.dumps({**_report(artifact, document), "report_written": args.write_doc}, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace, out: Output) -> int:
    paths = _paths(args)
    artifact, document = compute(paths, _expectations(args))
    checks = {
        "artifact_matches_recomputation": paths["artifact"].is_file()
        and paths["artifact"].read_bytes() == artifact,
        "report_matches_recomputation": paths["doc"].is_file()
        and paths["doc"].read_bytes() == document.encode("utf-8"),
    }
    out(json.dumps({**_report(artifact, document), "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


def _parser() -> argparse.ArgumentParser:
    defaults = ms.InputExpectations()
    parser = argparse.ArgumentParser(
        prog="analyze_matching_sensitivity.py",
        description="Development-only matching-rule sensitivity analysis (exact stays "
        "authoritative; the audit is LLM-assisted, not ground truth).",
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    parser.add_argument("--evaluation-db", type=Path, default=None, help="evaluation ledger")
    parser.add_argument("--selection", type=Path, default=None, help="ignored audit selection")
    parser.add_argument("--decisions", type=Path, default=None, help="ignored audit decisions")
    parser.add_argument("--provenance", type=Path, default=None, help="ignored provenance JSON")
    parser.add_argument("--artifact", type=Path, default=None, help="ignored detailed output")
    parser.add_argument("--doc", type=Path, default=None, help="tracked aggregate report")
    parser.add_argument("--expected-run-id", default=defaults.evaluation_run_id)
    parser.add_argument("--expected-selection-id", default=defaults.audit_selection_id)
    parser.add_argument("--expected-decisions-sha256", default=defaults.decisions_sha256)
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
    run = commands.add_parser("run", help="analyze and write the ignored artifact")
    run.add_argument("--write-doc", action="store_true", help="also write the tracked report")
    commands.add_parser("verify", help="recompute and require byte-identical outputs")
    return parser


def main(argv: Sequence[str] | None = None, *, out: Output = print) -> int:
    args = _parser().parse_args(argv)
    handlers = {"run": cmd_run, "verify": cmd_verify}
    try:
        return handlers[args.command](args, out)
    except (
        ms.MatchingSensitivityError,
        la.LabelAuditError,
        pilot_cli.PilotRunError,
        OSError,
        ValueError,
    ) as error:
        out(f"error: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
