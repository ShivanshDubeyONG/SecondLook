"""Tests for experiments/audit_triviaqa_labels.py that load no model.

Every question, alias, answer and analysis here is SYNTHETIC. Analyses come from the
fake components in ``test_analysis`` (CPU, no model, no hf_cache); the pilot files and
the DuckDB stores live in temporary directories. Nothing here feeds reported results.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import audit_triviaqa_labels as cli
import run_triviaqa_pilot as pilot_cli
from secondlook import label_audit as la
from secondlook.datasets import triviaqa as tq
from secondlook.evaluation import PilotRecord, run_records
from secondlook.evaluation_storage import EvaluationStore
from secondlook.generation import EmptyAnswerError
from secondlook.storage import AnalysisStore, StorageConfig
from test_analysis import build, make_primary, make_samples

REPOSITORY = Path(__file__).resolve().parents[1]
RUN_ID = "synthetic-audit-cli-run"

# SYNTHETIC: (aliases, primary answer, sample texts or None for five copies of the answer)
SYNTHETIC: list[tuple[tuple[str, ...], str, tuple[str, ...] | None]] = [
    (("Alpha Answer",), "Alpha Answer Junior", None),  # alias_overlap_incorrect
    (("Bravo",), "Charlie", None),  # full_agreement_incorrect
    (("Delta",), "Golf", None),  # full_agreement_incorrect
    (("Echo",), "Fox", ("Fox", "Hotel", "Igloo", "Fox", "Kilo")),  # other_incorrect
    (("Juliet",), "juliet", None),  # exact_correct
    (("Lima", "Mike"), "Mike", None),  # exact_correct
    (("November",), "", None),  # cant_tell (empty primary answer)
]
QUESTIONS = [f"Synthetic audit question {i}?" for i in range(len(SYNTHETIC))]
IDS = [f"synthetic-audit-qid-{i}" for i in range(len(SYNTHETIC))]
PROTECTED = [
    *IDS,
    *QUESTIONS,
    *(alias for aliases, _, _ in SYNTHETIC for alias in aliases),
    *(answer for _, answer, _ in SYNTHETIC if answer),
]


def _write_pilot(root: Path) -> dict[str, Any]:
    lines = [
        json.dumps(
            {
                "pilot_rank": i,
                "example": {
                    "question_id": IDS[i],
                    "question": QUESTIONS[i],
                    "usable_aliases": list(aliases),
                    "source_split": "train",
                },
            }
        )
        + "\n"
        for i, (aliases, _, _) in enumerate(SYNTHETIC)
    ]
    data = "".join(lines).encode("utf-8")
    jsonl = root / "data" / "processed" / "pilot.jsonl"
    jsonl.parent.mkdir(parents=True)
    jsonl.write_bytes(data)
    manifest = {
        "dataset_name": "synthetic",
        "source_revision": "r",
        "configuration": "c",
        "source_split": "train",
        "selection_algorithm_version": "v",
        "selection_seed": "s",
        "selected_count": len(IDS),
        "ordered_question_ids_sha256": tq.question_ids_sha256(IDS),
        "membership_sha256": tq.question_ids_sha256(sorted(IDS)),
        "adapter_version": "a",
        "protected_content_tracked": False,
        "local_output": {
            "relative_path": "data/processed/pilot.jsonl",
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }
    path = root / tq.DEFAULT_PILOT_MANIFEST
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _analyzer() -> Any:
    answers = {q: a for q, (_, a, _) in zip(QUESTIONS, SYNTHETIC, strict=True)}
    samples = {q: s for q, (_, _, s) in zip(QUESTIONS, SYNTHETIC, strict=True)}

    def primary(question: str) -> Any:
        if not answers[question]:
            raise EmptyAnswerError("synthetic empty answer")
        return make_primary(question, answers[question])

    def sampler(question: str) -> Any:
        return make_samples(samples[question] or (answers[question],) * 5, question)

    built, _, _ = build(primary=primary, samples=sampler)
    return built


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[tuple[Path, list[str]]]:
    root = tmp_path / "root"
    manifest = _write_pilot(root)
    out = tmp_path / "out"
    out.mkdir()
    records = tuple(
        PilotRecord(i, IDS[i], QUESTIONS[i], aliases, "train")
        for i, (aliases, _, _) in enumerate(SYNTHETIC)
    )
    with (
        AnalysisStore.open(StorageConfig(out / "analyses.duckdb")) as store,
        EvaluationStore.open(out / "evaluations.duckdb") as ledger,
    ):
        ledger.ensure_run(
            RUN_ID,
            {"pilot": pilot_cli.pilot_identity(manifest), "record_limit": None, "synthetic": True},
            len(records),
        )
        run_records(records, _analyzer(), store, ledger, RUN_ID, progress=lambda _: None)
    args = [
        "--root",
        str(root),
        "--analysis-db",
        str(out / "analyses.duckdb"),
        "--evaluation-db",
        str(out / "evaluations.duckdb"),
        "--selection",
        str(out / "selection.jsonl"),
        "--decisions",
        str(out / "decisions.jsonl"),
        "--summary",
        str(out / "summary.json"),
        "--legacy-queue",
        str(out / "absent_queue.jsonl"),
    ]
    yield out, args


class Session:
    """Scripted reviewer input and captured output."""

    def __init__(self, answers: list[str], on_output: Callable[[str], None] | None = None):
        self.answers = list(answers)
        self.output: list[str] = []
        self.on_output = on_output

    def input(self, prompt: str) -> str:
        self.output.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def out(self, text: str) -> None:
        if self.on_output is not None:
            self.on_output(text)
        self.output.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.output)


def run(args: list[str], *command: str, session: Session | None = None) -> tuple[int, Session]:
    session = session or Session([])
    clock = iter(datetime(2026, 1, 1, 0, 0, s, tzinfo=UTC) for s in range(60))
    code = cli.main(
        [*args, *command],
        input_fn=session.input,
        out=session.out,
        clock=lambda: next(clock),
    )
    return code, session


def decisions(out: Path) -> list[dict[str, Any]]:
    path = out / "decisions.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def built(workspace: tuple[Path, list[str]]) -> tuple[Path, list[str], la.AuditSelection]:
    out, args = workspace
    assert run(args, "build-selection")[0] == 0
    return out, args, la.load_selection(out / "selection.jsonl")


# --- selection --------------------------------------------------------------------------------


def test_build_selection_and_verify(workspace: tuple[Path, list[str]]) -> None:
    _out, args, selection = built(workspace)
    counts = {c.name: (c.eligible, c.selected, c.shortfall) for c in selection.strata_counts}
    assert counts == {
        la.ALIAS_OVERLAP_INCORRECT: (1, 1, 26),
        la.FULL_AGREEMENT_INCORRECT: (2, 2, 23),
        la.OTHER_INCORRECT: (1, 1, 12),
        la.EXACT_CORRECT: (2, 2, 13),
    }
    assert selection.excluded_cant_tell == 1
    code, session = run(args, "verify")
    assert code == 0, session.text
    report = json.loads(session.text)
    assert all(report["checks"].values())
    assert report["legacy_queue"] == {"present": False}
    assert report["shortfalls"] == {
        la.ALIAS_OVERLAP_INCORRECT: 26,
        la.FULL_AGREEMENT_INCORRECT: 23,
        la.OTHER_INCORRECT: 12,
        la.EXACT_CORRECT: 13,
    }
    for text in PROTECTED:
        assert text not in session.text


def test_build_selection_never_replaces_a_different_file(
    workspace: tuple[Path, list[str]],
) -> None:
    out, args, _ = built(workspace)
    path = out / "selection.jsonl"
    original = path.read_bytes()
    code, session = run(args, "build-selection")
    assert code == 0 and '"selection_file": "unchanged"' in session.text
    path.write_bytes(original.replace(b"Synthetic audit question", b"Synthetic edited question"))
    edited = path.read_bytes()
    assert run(args, "build-selection")[0] == 1
    assert path.read_bytes() == edited


def test_verify_detects_a_modified_selection(workspace: tuple[Path, list[str]]) -> None:
    out, args, selection = built(workspace)
    path = out / "selection.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    item = json.loads(lines[1])
    item["usable_aliases"] = [*item["usable_aliases"], "Extra synthetic alias"]
    item["content_digest"] = la.content_digest(
        item["question"], item["primary_answer_text"], item["usable_aliases"]
    )
    path.write_text(
        "\n".join([lines[0], la.canonical_json(item), *lines[2:]]) + "\n",
        encoding="utf-8",
        newline="",
    )
    assert la.load_selection(path) != selection
    code, session = run(args, "verify")
    assert code == 1
    assert json.loads(session.text)["checks"]["selection_file_equals_fresh_rebuild"] is False


def test_verify_checks_the_legacy_queue(workspace: tuple[Path, list[str]]) -> None:
    out, args, _ = built(workspace)
    queue = out / "absent_queue.jsonl"
    entry = {"question_id": IDS[0], "strata": ["incorrect_alias_token_overlap"]}
    queue.write_text(json.dumps({**entry, "correctness_label": "incorrect"}) + "\n")
    code, session = run(args, "verify")
    assert code == 0, session.text
    queue.write_text(json.dumps({**entry, "correctness_label": "correct"}) + "\n")
    code, session = run(args, "verify")
    assert code == 1
    assert json.loads(session.text)["checks"]["legacy_labels_match_ledger"] is False


def test_ledger_tampering_is_detected(workspace: tuple[Path, list[str]]) -> None:
    out, args = workspace
    import duckdb

    db = duckdb.connect(str(out / "analyses.duckdb"))
    db.execute("DELETE FROM analysis_results WHERE question = ?", [QUESTIONS[1]])
    db.close()
    assert run(args, "build-selection")[0] == 1
    assert not (out / "selection.jsonl").exists()


# --- blinded review ---------------------------------------------------------------------------


HIDDEN_WORDS = ("stratum", "exact-match", "incorrect", "cluster", "entropy", "sample", *la.STRATA)


def test_blinded_show_current_and_status(workspace: tuple[Path, list[str]]) -> None:
    _, args, selection = built(workspace)
    code, session = run(args, "show-current")
    assert code == 0
    first = selection.items[0]
    assert f"Item 1 of {selection.total}" in session.text
    assert first.question in session.text and first.primary_answer_text in session.text
    for word in HIDDEN_WORDS:
        assert word not in session.text.lower()
    code, session = run(args, "status")
    status = json.loads(session.text)
    assert (status["completed"], status["remaining"], status["next_position"]) == (0, 6, 1)
    for word in HIDDEN_WORDS:
        assert word not in session.text.lower()


def test_interactive_review_saves_then_reveals(workspace: tuple[Path, list[str]]) -> None:
    out, args, selection = built(workspace)
    reveal_seen_with: list[int] = []

    def on_output(text: str) -> None:
        if "Revealed after saving" in text:
            reveal_seen_with.append(len(decisions(out)))

    session = Session(
        [
            "9",  # invalid judgement, asked again
            "1",
            "containment, 99",  # invalid reason code, asked again
            "containment 19",
            "x" * (la.NOTE_MAX_CHARS + 1),  # note too long, asked again
            "synthetic note",
            "y",
            "2",
            "",
            "",
            "r",  # redo the item before saving
            "cannot_determine",
            "",
            "",
            "y",
            "q",
        ],
        on_output,
    )
    code, session = run(args, "start", session=session)
    assert code == 0
    saved = decisions(out)
    assert [d["judgement"] for d in saved] == ["acceptable", "cannot_determine"]
    assert saved[0]["reason_codes"] == ["containment", "other"]
    assert saved[0]["note"] == "synthetic note"
    assert reveal_seen_with == [1, 2]
    text = session.text
    before_first_save = text.split("Saved decision 1")[0].lower()
    for word in HIDDEN_WORDS:
        assert word not in before_first_save, word
    first = selection.items[0]
    assert f"stratum {first.stratum}" in text
    assert f"exact-match label {first.automatic_label}" in text
    assert "Stopped. 2 of 6 decisions are saved" in text


def test_resume_continues_and_start_refuses(workspace: tuple[Path, list[str]]) -> None:
    out, args, _ = built(workspace)
    run(args, "start", session=Session(["3", "", "", "y", "q"]))
    assert len(decisions(out)) == 1
    assert run(args, "start")[0] == 1
    code, session = run(args, "resume", session=Session(["4", "other", "", "y"]))
    assert code == 0
    assert "Item 2 of 6" in session.text and "Item 1 of 6" not in session.text
    assert [d["judgement"] for d in decisions(out)] == ["ambiguous", "cannot_determine"]


def test_end_of_input_keeps_saved_decisions_only(workspace: tuple[Path, list[str]]) -> None:
    out, args, _ = built(workspace)
    code, _session = run(
        args, "start", session=Session(["1", "", "", "y", "2", "prediction_wrong"])
    )
    assert code == 0
    assert [d["judgement"] for d in decisions(out)] == ["acceptable"]


def test_full_review_undo_and_summary(workspace: tuple[Path, list[str]]) -> None:
    out, args, selection = built(workspace)
    plan = []
    for item in selection.items:
        plan.append("unacceptable" if item.automatic_label == "correct" else "acceptable")
    answers = [a for judgement in plan for a in (judgement, "", "", "y")]
    code, session = run(args, "start", session=Session(answers))
    assert code == 0 and "All 6 items have a decision" in session.text
    assert run(args, "undo-last")[0] == 1
    assert len(decisions(out)) == 6
    code, session = run(args, "undo-last", "--yes")
    assert code == 0 and json.loads(session.text)["completed"] == 5
    run(args, "resume", session=Session([plan[-1], "", "", "y"]))
    code, session = run(args, "summarize")
    assert code == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    overall = summary["overall_selected_items"]
    assert summary["completed"] == 6 and summary["audit_complete"] is True
    assert overall["false_positive_exact_correct_human_unacceptable"] == 2
    assert overall["false_negative_exact_incorrect_human_acceptable"] == 4
    assert overall["binary_agreement"] == {"compared": 6, "agree": 0, "disagree": 6}
    text = (out / "summary.json").read_text(encoding="utf-8")
    for protected in PROTECTED:
        assert protected not in text


def test_edited_decisions_stop_every_command(workspace: tuple[Path, list[str]]) -> None:
    out, args, _ = built(workspace)
    run(args, "start", session=Session(["1", "", "", "y", "1", "", "", "y", "q"]))
    path = out / "decisions.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("acceptable", "unacceptable", 1))
    for command in ("status", "show-current", "resume", "summarize", "verify"):
        assert run(args, command)[0] == 1, command
    assert run(args, "undo-last", "--yes")[0] == 1


# --- imports ------------------------------------------------------------------------------------


def _subprocess(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY / "experiments",
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_imports_no_model_libraries() -> None:
    result = _subprocess(
        "import sys\n"
        "import audit_triviaqa_labels as m\n"
        "for argv in (['--help'], ['start', '--help'], ['build-selection', '--help']):\n"
        "    try:\n"
        "        m.main(argv)\n"
        "    except SystemExit:\n"
        "        pass\n"
        "for name in ('torch', 'transformers', 'duckdb'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
    assert "build-selection" in result.stdout and "undo-last" in result.stdout


def test_review_commands_import_no_model_libraries(workspace: tuple[Path, list[str]]) -> None:
    _, args, _ = built(workspace)
    result = _subprocess(
        "import sys\n"
        "import audit_triviaqa_labels as m\n"
        f"args = {args!r}\n"
        "for command in ('status', 'show-current', 'summarize'):\n"
        "    assert m.main([*args, command]) == 0, command\n"
        "for name in ('torch', 'transformers', 'duckdb'):\n"
        "    assert name not in sys.modules, name\n"
    )
    assert result.returncode == 0, result.stderr
