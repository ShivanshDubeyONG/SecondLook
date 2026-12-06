"""Blinded manual audit of the TriviaQA pilot's exact-match labels (``docs/DECISIONS.md`` D33).

Commands:
    build-selection  rebuild the 80-item selection from the pilot JSONL, the evaluation
                     ledger and the authoritative analysis store; write it once (ignored)
    start            begin the interactive review (refuses if decisions already exist)
    resume           continue the interactive review at the next undecided item
    status           progress only; reveals nothing hidden
    show-current     the blinded view of the next undecided item
    undo-last        remove only the latest decision (needs --yes)
    verify           fresh-process rebuild and integrity checks of selection and decisions
    summarize        write the ignored audit summary JSON (counts only) and print it

Before a judgement is saved the reviewer sees only the position, the question, the
primary answer and the usable aliases. The automatic exact-match label and the hidden
stratum are shown only after the decision has been written and read back.

Nothing is downloaded and no model is loaded. ``build-selection`` and ``verify`` read the
analysis store, whose module imports torch (no model is loaded); every other command
reads only the two ignored JSONL files. Input is matched against fixed menus and is
never executed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import run_triviaqa_pilot as pilot_cli  # noqa: E402
from secondlook import label_audit as la  # noqa: E402
from secondlook.datasets import triviaqa as tq  # noqa: E402
from secondlook.evaluation import EvaluationError, EvaluationRecord  # noqa: E402

SELECTION = PurePosixPath("artifacts/evaluation/triviaqa_label_audit_v1_selection.jsonl")
DECISIONS = PurePosixPath("artifacts/evaluation/triviaqa_label_audit_v1_decisions.jsonl")
SUMMARY = PurePosixPath("artifacts/evaluation/triviaqa_label_audit_v1_summary.json")
LEGACY_QUEUE = PurePosixPath("artifacts/evaluation/triviaqa_pilot_v1_audit_queue.jsonl")

Input = Callable[[str], str]
Output = Callable[[str], None]


class _Quit(Exception):
    """The reviewer asked to stop; nothing unsaved is kept."""


# --- paths and inputs -----------------------------------------------------------------------


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root: Path = args.root.resolve()

    def resolve(value: Path | None, default: PurePosixPath) -> Path:
        return (value if value is not None else root / default).resolve()

    return {
        "root": root,
        "analysis_db": resolve(args.analysis_db, pilot_cli.ANALYSIS_DB),
        "evaluation_db": resolve(args.evaluation_db, pilot_cli.EVALUATION_DB),
        "selection": resolve(args.selection, SELECTION),
        "decisions": resolve(args.decisions, DECISIONS),
        "summary": resolve(args.summary, SUMMARY),
        "legacy_queue": resolve(args.legacy_queue, LEGACY_QUEUE),
    }


def _json(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)


def rebuild(
    paths: dict[str, Path], config: la.AuditSelectionConfig
) -> tuple[la.AuditSelection, dict[str, list[EvaluationRecord]]]:
    """The selection from the verified pilot, the ledger and the stored analyses."""
    manifest, records = pilot_cli.load_verified_pilot(paths["root"], None)
    from secondlook.evaluation_storage import EvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig, StorageError

    try:
        with (
            EvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger,
            AnalysisStore.open(StorageConfig(paths["analysis_db"], read_only=True)) as store,
        ):
            run_id = pilot_cli._select_run(ledger, None)
            run_config = ledger.run_config(run_id)
            if run_config is None or run_config.get("pilot") != pilot_cli.pilot_identity(manifest):
                raise la.LabelAuditError("the ledger run was not made from this pilot")
            evaluations = ledger.records(run_id)

            def stored(analysis_id: str) -> dict[str, Any] | None:
                found = store.get(analysis_id)
                return None if found is None else found.result

            la.confirm_against_analyses(run_id, records, evaluations, stored)
    except StorageError as error:
        raise la.LabelAuditError(f"analysis store check failed: {error}") from error
    selection = la.build_selection(
        config,
        evaluation_run_id=run_id,
        pilot_ordered_question_ids_sha256=manifest["ordered_question_ids_sha256"],
        pilot_membership_sha256=manifest["membership_sha256"],
        pilot_records=records,
        evaluation_records=evaluations,
    )
    return selection, la.rank_strata(config, run_id, records, evaluations)


def _selection_report(selection: la.AuditSelection) -> dict[str, Any]:
    """Identity and counts only; no question ID or content."""
    header = selection.header_dict()
    return {
        "audit_selection_id": header["audit_selection_id"],
        "evaluation_run_id": header["evaluation_run_id"],
        "ordered_selected_question_ids_sha256": header["ordered_selected_question_ids_sha256"],
        "selected_membership_sha256": header["selected_membership_sha256"],
        "item_count": header["item_count"],
        "strata_counts": header["strata_counts"],
        "excluded_cant_tell": header["excluded_cant_tell"],
    }


# --- commands -------------------------------------------------------------------------------


def cmd_build_selection(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    selection, _ = rebuild(paths, la.AuditSelectionConfig())
    data = selection.to_jsonl()
    target = paths["selection"]
    if target.exists():
        if target.read_bytes() != data:
            raise la.LabelAuditError(
                "a different selection already exists; it is never replaced (move it away "
                "deliberately if a new selection is really intended)"
            )
        status = "unchanged"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        la.write_atomic(target, data)
        status = "written"
    la.load_selection(target)
    io["out"](_json({"selection_file": status, **_selection_report(selection)}))
    return 0


def cmd_verify(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    stored = la.load_selection(paths["selection"])
    rebuilt, ranked = rebuild(paths, stored.config)
    checks: dict[str, bool] = {
        "selection_file_parses_and_is_internally_consistent": True,
        "selection_file_equals_fresh_rebuild": paths["selection"].read_bytes()
        == rebuilt.to_jsonl(),
        "selected_question_ids_unique": len({i.question_id for i in stored.items}) == stored.total,
        "eligible_populations_disjoint": sum(len(m) for m in ranked.values())
        == len({r.question_id for m in ranked.values() for r in m}),
        "selected_items_in_their_stratum_population": all(
            item.question_id in {r.question_id for r in ranked[item.stratum]}
            for item in stored.items
        ),
    }
    legacy: dict[str, Any] = {"present": paths["legacy_queue"].is_file()}
    if legacy["present"]:
        queue = [
            json.loads(line)
            for line in paths["legacy_queue"].read_text(encoding="utf-8").splitlines()
        ]
        checks |= la.legacy_queue_checks(ranked, queue)
    decisions = la.load_decisions(paths["decisions"], stored)
    checks["decision_history_valid"] = True
    io["out"](
        _json(
            {
                **_selection_report(stored),
                "shortfalls": {c.name: c.shortfall for c in stored.strata_counts if c.shortfall},
                "decisions_recorded": len(decisions),
                "legacy_queue": legacy,
                "checks": checks,
            }
        )
    )
    return 0 if all(checks.values()) else 1


def cmd_status(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    selection = la.load_selection(paths["selection"])
    decisions = la.load_decisions(paths["decisions"], selection)
    done = len(decisions)
    io["out"](
        _json(
            {
                "audit_selection_id": selection.audit_selection_id,
                "total": selection.total,
                "completed": done,
                "remaining": selection.total - done,
                "next_position": done + 1 if done < selection.total else None,
                "selection_and_decisions_valid": True,
            }
        )
    )
    return 0


def cmd_show_current(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    selection = la.load_selection(paths["selection"])
    decisions = la.load_decisions(paths["decisions"], selection)
    if len(decisions) == selection.total:
        io["out"]("Every selected item has a decision.")
        return 0
    item = selection.items[len(decisions)]
    io["out"](la.render_blinded(la.blinded_view(item, selection.total)))
    return 0


def cmd_undo_last(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    if not args.yes:
        raise la.LabelAuditError("undo-last removes the latest saved decision; pass --yes")
    selection = la.load_selection(paths["selection"])
    removed = la.undo_last_decision(paths["decisions"], selection)
    io["out"](
        _json(
            {
                "removed_position": removed.audit_ordinal + 1,
                "removed_judgement": removed.judgement,
                "completed": removed.decision_sequence,
                "note": "the hidden label for this item was already revealed; re-judge it "
                "on the item alone",
            }
        )
    )
    return 0


def cmd_summarize(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    selection = la.load_selection(paths["selection"])
    decisions = la.load_decisions(paths["decisions"], selection)
    summary = la.summarize_audit(selection, decisions).to_dict()
    text = _json(summary) + "\n"
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    la.write_atomic(paths["summary"], text.encode("utf-8"))
    io["out"](text.rstrip("\n"))
    return 0


# --- interactive review ---------------------------------------------------------------------


def _ask(io: dict[str, Any], prompt: str) -> str:
    try:
        answer: str = io["input"](prompt)
    except EOFError as error:
        raise _Quit from error
    if answer.strip().lower() == "q":
        raise _Quit
    return answer


def _judgement_menu() -> str:
    lines = ["Judgement (number or name; q to stop without saving this item):"]
    for number, name in enumerate(la.JUDGEMENTS, 1):
        lines.append(f"  {number}  {name:<17} {la.JUDGEMENT_DEFINITIONS[name]}")
    return "\n".join(lines)


def _reason_menu() -> str:
    cells = [f"{n:>2} {code}" for n, code in enumerate(la.REASON_CODES, 1)]
    rows = [cells[i : i + 3] for i in range(0, len(cells), 3)]
    return "\n".join(
        ["Reason codes (zero or more; numbers or names, separated by commas or spaces):"]
        + ["  " + "".join(f"{cell:<36}" for cell in row).rstrip() for row in rows]
    )


def _collect(io: dict[str, Any]) -> tuple[str, tuple[str, ...], str | None]:
    out: Output = io["out"]
    out(_judgement_menu())
    while True:
        try:
            judgement = la.parse_judgement(_ask(io, "judgement> "))
            break
        except la.LabelAuditError as error:
            out(f"  {error}")
    out(_reason_menu())
    while True:
        try:
            reasons = la.parse_reason_codes(_ask(io, "reasons (blank for none)> "))
            break
        except la.LabelAuditError as error:
            out(f"  {error}")
    while True:
        try:
            note = la.validate_note(
                _ask(io, f"note (optional, one line, max {la.NOTE_MAX_CHARS} chars)> ")
            )
            break
        except la.LabelAuditError as error:
            out(f"  {error}")
    return judgement, reasons, note


def review(paths: dict[str, Path], io: dict[str, Any]) -> int:
    out: Output = io["out"]
    selection = la.load_selection(paths["selection"])
    while True:
        decisions = la.load_decisions(paths["decisions"], selection)
        if len(decisions) == selection.total:
            out(f"All {selection.total} items have a decision. Run summarize for the counts.")
            return 0
        item = selection.items[len(decisions)]
        try:
            while True:
                out("")
                out(la.render_blinded(la.blinded_view(item, selection.total)))
                out("")
                judgement, reasons, note = _collect(io)
                out(
                    f"Decision: {judgement}; reasons: {', '.join(reasons) or 'none'}; "
                    f"note: {la.safe_display(note) if note else 'none'}"
                )
                choice = _ask(io, "save? [y]es / [r]edo this item / [q]uit> ").strip().lower()
                if choice in ("y", "yes"):
                    break
        except _Quit:
            out(
                f"Stopped. {len(decisions)} of {selection.total} decisions are saved; "
                "run resume to continue."
            )
            return 0
        decision = la.new_decision(
            selection,
            decisions,
            judgement=judgement,
            reason_codes=reasons,
            note=note,
            clock=io["clock"],
        )
        saved = la.save_decision(paths["decisions"], selection, decision)
        shown = la.reveal(item, saved[-1])
        agreement = shown["binary_agreement"] or "not binary (kept separate)"
        out(
            f"Saved decision {len(saved)} of {selection.total}. Revealed after saving: "
            f"exact-match label {shown['automatic_exact_match_label']}; "
            f"stratum {shown['stratum']}; agreement {agreement}."
        )


def cmd_start(args: argparse.Namespace, io: dict[str, Any]) -> int:
    paths = _paths(args)
    selection = la.load_selection(paths["selection"])
    if la.load_decisions(paths["decisions"], selection):
        raise la.LabelAuditError("decisions already exist; use resume")
    return review(paths, io)


def cmd_resume(args: argparse.Namespace, io: dict[str, Any]) -> int:
    return review(_paths(args), io)


# --- command line ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audit_triviaqa_labels.py",
        description="Blinded manual audit of TriviaQA pilot exact-match labels (local only).",
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    parser.add_argument("--analysis-db", type=Path, default=None, help="analysis store path")
    parser.add_argument("--evaluation-db", type=Path, default=None, help="evaluation ledger path")
    parser.add_argument("--selection", type=Path, default=None, help="ignored selection JSONL")
    parser.add_argument("--decisions", type=Path, default=None, help="ignored decisions JSONL")
    parser.add_argument("--summary", type=Path, default=None, help="ignored summary JSON")
    parser.add_argument("--legacy-queue", type=Path, default=None, help="D32 queue (check only)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-selection", help="build and write the selection once")
    commands.add_parser("start", help="begin the blinded review")
    commands.add_parser("resume", help="continue the blinded review")
    commands.add_parser("status", help="progress; reveals nothing hidden")
    commands.add_parser("show-current", help="blinded view of the next item")
    undo = commands.add_parser("undo-last", help="remove only the latest decision")
    undo.add_argument("--yes", action="store_true", help="confirm the removal")
    commands.add_parser("verify", help="fresh rebuild and integrity checks")
    commands.add_parser("summarize", help="write and print the counts-only summary")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Input = input,
    out: Output = print,
    clock: Callable[[], datetime] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    io: dict[str, Any] = {"input": input_fn, "out": out, "clock": clock or la._utc_now}
    handlers = {
        "build-selection": cmd_build_selection,
        "start": cmd_start,
        "resume": cmd_resume,
        "status": cmd_status,
        "show-current": cmd_show_current,
        "undo-last": cmd_undo_last,
        "verify": cmd_verify,
        "summarize": cmd_summarize,
    }
    try:
        return handlers[args.command](args, io)
    except KeyboardInterrupt:
        print("interrupted; saved decisions are kept", file=sys.stderr)
        return 130
    except (
        la.LabelAuditError,
        pilot_cli.PilotRunError,
        EvaluationError,
        tq.TriviaQAError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
