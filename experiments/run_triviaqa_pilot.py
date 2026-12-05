"""Run, report and verify the 500-question TriviaQA pilot evaluation (``docs/DECISIONS.md`` D32).

Commands:
    preflight   verify the pilot against its pinned source; report RAM, VRAM and model cache
    run         analyze, store, label and checkpoint each pilot record; resumable
    report      write the ignored summary JSON and audit queue; with --write-doc also the
                tracked aggregate-only docs/PILOT_RESULTS.md
    verify      fresh-process consistency checks of the stores, labels and tracked report

Models load only in ``run``, once, offline, from the local ``hf_cache``. Nothing is
downloaded: Hugging Face offline mode is set, and the cache file listing is hashed
before and after each session. Only one writer can open a DuckDB file at a time, so a
second concurrent ``run`` on the same stores fails to open them.

``--help`` imports neither torch nor transformers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondlook.datasets import triviaqa as tq  # noqa: E402
from secondlook.evaluation import (  # noqa: E402
    EVALUATOR_VERSION,
    EvaluationError,
    EvaluationRecord,
    PilotRecord,
    RunStats,
    audit_counts,
    audit_queue,
    build_evaluation_record,
    canonical_json,
    evaluation_run_id,
    load_pilot_records,
    run_records,
    summarize,
)

ANALYSIS_DB = PurePosixPath("artifacts/evaluation/triviaqa_pilot_v1_analyses.duckdb")
EVALUATION_DB = PurePosixPath("artifacts/evaluation/triviaqa_pilot_v1_evaluations.duckdb")
OUTPUT_DIR = PurePosixPath("artifacts/evaluation")
TRACKED_DOC = PurePosixPath("docs/PILOT_RESULTS.md")
CACHE_DIR = PurePosixPath("hf_cache")
PROGRESS_EVERY = 25


class PilotRunError(Exception):
    """A preflight, run, report or verification check failed."""


# --- pilot inputs -------------------------------------------------------------------------


def pilot_identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dataset_name": manifest["dataset_name"],
        "source_revision": manifest["source_revision"],
        "configuration": manifest["configuration"],
        "source_split": manifest["source_split"],
        "selection_algorithm_version": manifest["selection_algorithm_version"],
        "selection_seed": manifest["selection_seed"],
        "selected_count": manifest["selected_count"],
        "ordered_question_ids_sha256": manifest["ordered_question_ids_sha256"],
        "membership_sha256": manifest["membership_sha256"],
        "pilot_jsonl_sha256": manifest["local_output"]["sha256"],
        "adapter_version": manifest["adapter_version"],
    }


def load_verified_pilot(
    root: Path, limit: int | None
) -> tuple[dict[str, Any], tuple[PilotRecord, ...]]:
    """Pilot manifest and records, after checking the JSONL hash and both ID digests."""
    manifest: dict[str, Any] = json.loads(
        (root / tq.DEFAULT_PILOT_MANIFEST).read_text(encoding="utf-8")
    )
    if manifest.get("source_split") != "train" or manifest.get("protected_content_tracked"):
        raise PilotRunError("pilot manifest is not a source-train aggregate manifest")
    local = manifest["local_output"]
    jsonl = root / local["relative_path"]
    data = jsonl.read_bytes()
    if len(data) != local["size_bytes"] or hashlib.sha256(data).hexdigest() != local["sha256"]:
        raise PilotRunError("pilot JSONL does not match the tracked pilot manifest")
    records = load_pilot_records(jsonl)
    ids = [r.question_id for r in records]
    if (
        len(records) != manifest["selected_count"]
        or tq.question_ids_sha256(ids) != manifest["ordered_question_ids_sha256"]
        or tq.question_ids_sha256(sorted(ids)) != manifest["membership_sha256"]
    ):
        raise PilotRunError("pilot records do not match the manifest digests")
    if limit is not None:
        if not 0 < limit <= len(records):
            raise PilotRunError(f"--limit must be between 1 and {len(records)}")
        records = records[:limit]
    return manifest, records


def cache_digest(cache_dir: Path) -> dict[str, Any]:
    """SHA-256 of the sorted (relative path, size) listing; a download would change it."""
    entries = sorted(
        (path.relative_to(cache_dir).as_posix(), path.stat().st_size)
        for path in cache_dir.rglob("*")
        if path.is_file()
    )
    digest = hashlib.sha256(canonical_json(entries).encode("utf-8")).hexdigest()
    return {"files": len(entries), "bytes": sum(size for _, size in entries), "sha256": digest}


def memory_status() -> dict[str, Any]:
    import psutil  # type: ignore[import-untyped]
    import torch

    virtual = psutil.virtual_memory()
    status: dict[str, Any] = {
        "ram_available_gib": round(virtual.available / 2**30, 2),
        "ram_total_gib": round(virtual.total / 2**30, 2),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        status |= {
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_gib": round(free / 2**30, 2),
            "vram_total_gib": round(total / 2**30, 2),
        }
    return status


# --- commands -----------------------------------------------------------------------------


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    root: Path = args.root.resolve()

    def resolve(value: Path | None, default: PurePosixPath) -> Path:
        return (value if value is not None else root / default).resolve()

    return (
        root,
        resolve(args.analysis_db, ANALYSIS_DB),
        resolve(args.evaluation_db, EVALUATION_DB),
        resolve(args.output_dir, OUTPUT_DIR),
    )


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False), flush=True)


def cmd_preflight(args: argparse.Namespace) -> int:
    root, analysis_db, evaluation_db, _ = _paths(args)
    started = time.perf_counter()
    verified = tq.verify_pilot(root / tq.DEFAULT_SOURCE_MANIFEST, root)
    manifest, records = load_verified_pilot(root, args.limit)
    cache = root / CACHE_DIR
    status = memory_status()
    warnings = []
    if status["ram_available_gib"] < 3.0:
        warnings.append("available RAM is below 3 GiB; the run continues unless loading fails")
    if status.get("vram_free_gib", 0) < 4.5:
        warnings.append("free VRAM is below 4.5 GiB (both models used about 3.7 GiB in D15)")
    _print(
        {
            "pilot_verified_against_source": verified["verified"],
            "pilot_records_planned": len(records),
            "ordered_question_ids_sha256": manifest["ordered_question_ids_sha256"],
            "model_cache": cache_digest(cache),
            "memory": status,
            "warnings": warnings,
            "analysis_db_exists": analysis_db.exists(),
            "evaluation_db_exists": evaluation_db.exists(),
            "preflight_seconds": round(time.perf_counter() - started, 1),
        }
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    root, analysis_db, evaluation_db, _ = _paths(args)
    manifest, records = load_verified_pilot(root, args.limit)
    for path in (analysis_db, evaluation_db):
        path.parent.mkdir(parents=True, exist_ok=True)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    cache = root / CACHE_DIR
    before = cache_digest(cache)
    print(f"records planned: {len(records)}; memory before load: {memory_status()}", flush=True)

    import psutil
    import torch

    from secondlook.analysis import AnalysisConfig, SecondLookAnalyzer
    from secondlook.evaluation_storage import EvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    load_started = time.perf_counter()
    config = AnalysisConfig()
    analyzer = SecondLookAnalyzer.load(config, cache / "hub")
    load_seconds = time.perf_counter() - load_started
    run_config = {
        "pilot": pilot_identity(manifest),
        "analysis_config": config.to_dict(),
        "execution_fingerprint": analyzer.fingerprint.to_dict(),
        "record_limit": args.limit,
        "evaluator_version": EVALUATOR_VERSION,
    }
    run_id = evaluation_run_id(
        pilot_identity=run_config["pilot"],
        analysis_config=run_config["analysis_config"],
        execution_fingerprint=run_config["execution_fingerprint"],
        record_limit=args.limit,
    )
    print(f"models loaded in {load_seconds:.1f}s; evaluation run {run_id}", flush=True)

    process = psutil.Process()
    peaks = {"rss": process.memory_info().rss, "min_available": psutil.virtual_memory().available}
    torch.cuda.reset_peak_memory_stats()

    def sample() -> None:
        peaks["rss"] = max(peaks["rss"], process.memory_info().rss)
        peaks["min_available"] = min(peaks["min_available"], psutil.virtual_memory().available)

    stats = RunStats()
    with (
        AnalysisStore.open(StorageConfig(analysis_db)) as analysis_store,
        EvaluationStore.open(evaluation_db) as ledger,
    ):
        ledger.ensure_run(run_id, run_config, len(records))
        session = ledger.start_session(run_id)
        exit_status = "error"
        try:
            run_records(
                records,
                analyzer,
                analysis_store,
                ledger,
                run_id,
                progress=lambda line: print(line, flush=True),
                every=PROGRESS_EVERY,
                after_record=sample,
                stats=stats,
            )
            exit_status = "completed"
        except KeyboardInterrupt:
            exit_status = "interrupted"
            raise
        finally:
            sample()
            after = cache_digest(cache)
            ledger.end_session(
                run_id,
                session,
                {
                    "exit_status": exit_status,
                    "records_evaluated": stats.evaluated,
                    "analyses_run": stats.analyses_run,
                    "analyses_reused": stats.analyses_reused,
                    "wall_seconds": stats.wall_seconds,
                    "model_load_seconds": load_seconds,
                    "peak_rss_bytes": peaks["rss"],
                    "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "min_available_ram_bytes": peaks["min_available"],
                    "hf_cache_digest_before": before["sha256"],
                    "hf_cache_digest_after": after["sha256"],
                },
            )
        total = ledger.count(run_id)
    _print(
        {
            "evaluation_run_id": run_id,
            "exit_status": exit_status,
            "already_evaluated": stats.already_evaluated,
            "evaluated_this_session": stats.evaluated,
            "analyses_run": stats.analyses_run,
            "analyses_reused": stats.analyses_reused,
            "ledger_records_for_run": total,
            "hf_cache_unchanged": before["sha256"] == after["sha256"],
        }
    )
    return 0 if exit_status == "completed" and total == len(records) else 1


def _select_run(ledger: Any, limit: int | None) -> str:
    runs = [r for r in ledger.run_ids() if ledger.run_config(r)["record_limit"] == limit]
    if len(runs) != 1:
        raise PilotRunError(
            f"expected exactly one run with record_limit={limit}, found {len(runs)}"
        )
    return str(runs[0])


def cmd_report(args: argparse.Namespace) -> int:
    root, analysis_db, evaluation_db, output_dir = _paths(args)
    _manifest, records = load_verified_pilot(root, args.limit)
    from secondlook.evaluation_storage import EvaluationStore

    with EvaluationStore.open(evaluation_db, read_only=True) as ledger:
        run_id = _select_run(ledger, args.limit)
        evaluations = ledger.records(run_id)
        run_config = ledger.run_config(run_id)
        sessions = ledger.sessions(run_id)
    if len(evaluations) != len(records):
        raise PilotRunError(f"run has {len(evaluations)} of {len(records)} records; not reporting")
    pilot = {r.question_id: r for r in records}
    queue = audit_queue(evaluations, pilot, run_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "triviaqa_pilot_v1" if args.limit is None else f"triviaqa_pilot_v1_limit{args.limit}"
    queue_path = output_dir / f"{stem}_audit_queue.jsonl"
    tq._write_atomic(queue_path, "".join(canonical_json(e) + "\n" for e in queue).encode("utf-8"))
    assert run_config is not None
    summary = {
        "evaluation_run_id": run_id,
        "run_config": run_config,
        "metrics": summarize(evaluations),
        "sessions": [_session_summary(s) for s in sessions],
        "audit_queue": audit_counts(queue),
        "storage": {
            "analysis_db_bytes": analysis_db.stat().st_size,
            "evaluation_db_bytes": evaluation_db.stat().st_size,
            "audit_queue_bytes": queue_path.stat().st_size,
        },
    }
    summary_path = output_dir / f"{stem}_summary.json"
    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    tq._write_atomic(summary_path, summary_bytes)
    written = {"summary": summary_path.name, "audit_queue": queue_path.name}
    if args.write_doc:
        if args.limit is not None:
            raise PilotRunError("the tracked report is written only for the full pilot")
        document = render_markdown(summary, summary_path.stat().st_size)
        check_no_protected_text(document, records, evaluations)
        tq._write_atomic(root / TRACKED_DOC, document.encode("utf-8"))
        written["tracked_doc"] = TRACKED_DOC.as_posix()
    _print({"evaluation_run_id": run_id, "written": written, "audit_queue": summary["audit_queue"]})
    return 0


def _session_summary(session: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: (value.isoformat() if hasattr(value, "isoformat") else value)
        for key, value in session.items()
        if key != "evaluation_run_id"
    }


def cmd_verify(args: argparse.Namespace) -> int:
    root, analysis_db, evaluation_db, _ = _paths(args)
    manifest, records = load_verified_pilot(root, args.limit)
    from secondlook.evaluation_storage import EvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    checks: dict[str, bool] = {}
    with (
        EvaluationStore.open(evaluation_db, read_only=True) as ledger,
        AnalysisStore.open(StorageConfig(analysis_db, read_only=True)) as analysis_store,
    ):
        run_id = _select_run(ledger, args.limit)
        evaluations = ledger.records(run_id)
        sessions = ledger.sessions(run_id)
        checks["row_count_matches_pilot"] = len(evaluations) == len(records)
        checks["ordinals_are_0_to_n_minus_1"] = [e.ordinal for e in evaluations] == list(
            range(len(records))
        )
        checks["question_ids_unique"] = len({e.question_id for e in evaluations}) == len(
            evaluations
        )
        checks["question_ids_match_pilot_order"] = [e.question_id for e in evaluations] == [
            r.question_id for r in records
        ]
        checks["only_source_train_records"] = all(r.source_split == "train" for r in records)
        relabel_ok = analyses_ok = labels_ok = True
        analysis_ids = set()
        for evaluation, record in zip(evaluations, records, strict=False):
            stored = analysis_store.get(evaluation.analysis_id)
            analysis_ids.add(evaluation.analysis_id)
            if stored is None or stored.result_status != evaluation.analysis_status:
                analyses_ok = False
                continue
            if build_evaluation_record(run_id, record, stored.result) != evaluation:
                relabel_ok = False
            complete = evaluation.analysis_status == "complete"
            if complete != (evaluation.correctness_label is not None):
                labels_ok = False
        checks["every_evaluation_references_a_stored_analysis"] = analyses_ok
        checks["labels_reproduce_from_stored_analyses"] = relabel_ok
        checks["complete_has_one_label_cant_tell_has_none"] = labels_ok
        checks["analysis_ids_unique"] = len(analysis_ids) == len(evaluations)
        checks["sessions_recorded"] = bool(sessions) and sessions[-1]["exit_status"] == "completed"
        checks["hf_cache_unchanged_in_every_session"] = all(
            s["hf_cache_digest_before"] == s["hf_cache_digest_after"] for s in sessions
        )
    checks["pilot_membership_digest_matches"] = (
        args.limit is not None
        or tq.question_ids_sha256(sorted(r.question_id for r in records))
        == manifest["membership_sha256"]
    )
    if args.limit is None:
        document = (root / TRACKED_DOC).read_text(encoding="utf-8")
        try:
            check_no_protected_text(document, records, evaluations)
            checks["tracked_report_has_no_dataset_text"] = True
        except PilotRunError:
            checks["tracked_report_has_no_dataset_text"] = False
    _print({"evaluation_run_id": run_id, "records": len(evaluations), "checks": checks})
    return 0 if all(checks.values()) else 1


# --- tracked report -----------------------------------------------------------------------


def check_no_protected_text(
    document: str, records: Sequence[PilotRecord], evaluations: Sequence[EvaluationRecord]
) -> None:
    """Fail on any question ID or question, or any alias or answer of 5+ characters as a word."""
    for record in records:
        if record.question_id in document or record.question in document:
            raise PilotRunError("tracked report contains a question ID or question")
    texts = {a for r in records for a in r.usable_aliases} | {
        e.primary_answer_text for e in evaluations if e.primary_answer_text
    }
    for text in texts:
        if len(text.strip()) >= 5 and re.search(
            rf"(?<!\w){re.escape(text.strip())}(?!\w)", document
        ):
            raise PilotRunError("tracked report contains an alias or answer")
    if re.search(r"[A-Za-z]:[\\/]|/home/|/Users/", document):
        raise PilotRunError("tracked report contains an absolute path")


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def render_markdown(summary: Mapping[str, Any], summary_bytes: int) -> str:
    """Aggregate-only Markdown; every number comes from ``summary``."""
    m = summary["metrics"]
    c = m["counts"]
    cfg = summary["run_config"]
    a = cfg["analysis_config"]
    fp = cfg["execution_fingerprint"]
    pilot = cfg["pilot"]
    sessions = summary["sessions"]
    gib = 2**30
    lines = [
        "# TriviaQA pilot results (development data only)",
        "",
        "Generated by `experiments/run_triviaqa_pilot.py report --write-doc` from the stored",
        "pilot run. Aggregate statistics only: no question IDs, questions, aliases or answers.",
        "",
        "> These 500 source-train questions are development/pilot data (`DECISIONS.md` D31,",
        "> D32). Nothing here is calibrated, no threshold is chosen, and none of it is",
        "> evaluation evidence. SecondLook measures uncertainty, not truth: an answer labelled",
        "> correct only matched a reference alias exactly, and consistent samples can be wrong.",
        "",
        "## Run identity",
        "",
        f"- Evaluation run ID: `{summary['evaluation_run_id']}`",
        f"- Evaluator: `{m['evaluator_version']}`; matching rule: `{m['matching_rule_version']}`",
        f"- Analysis pipeline: `{fp['analysis_pipeline_version']}`; prompt: "
        f"`{a['expected_prompt_version']}`",
        f"- Generation: `{a['primary']['model_name']}` @ `{a['primary']['revision']}`, "
        f"{a['primary']['dtype']}, greedy, max_new_tokens {a['primary']['max_new_tokens']}",
        f"- Sampling: {a['sampling']['num_samples']} samples, temperature "
        f"{a['sampling']['temperature']}, top_p {a['sampling']['top_p']}, top_k "
        f"{a['sampling']['top_k']}, repetition_penalty {a['sampling']['repetition_penalty']}, "
        f"seed {a['sampling']['seed']}",
        f"- NLI: `{a['nli']['model_id']}` @ `{a['nli']['revision']}`; rule "
        f"`{a['equivalence_rule_version']}`; clustering `{a['clustering_algorithm_version']}`",
        f"- Pilot: `{pilot['selection_algorithm_version']}`, seed `{pilot['selection_seed']}`, "
        f"{pilot['selected_count']} records from source `{pilot['source_split']}` at "
        f"`{pilot['source_revision']}`",
        f"- Pilot ordered-ID digest `{pilot['ordered_question_ids_sha256']}`; membership digest "
        f"`{pilot['membership_sha256']}`",
        f"- Runtime: torch {fp['torch_version']}, transformers {fp['transformers_version']}, "
        f"CUDA {fp['cuda_runtime']}, "
        + ", ".join(d.get("gpu_name") or d["device"] for d in fp["devices"]),
        "",
        "## Outcomes",
        "",
        "| Records | Complete | Can't tell | Correct | Incorrect |",
        "|---|---|---|---|---|",
        f"| {c['records']} | {c['complete']} | {c['cant_tell']} | {c['correct']} | "
        f"{c['incorrect']} |",
        "",
        "Exact-match accuracy of complete analyses: "
        f"**{_f(m['exact_match_accuracy_of_complete'])}**"
        + (
            f" (Wilson 95% interval {_f(m['wilson_95_interval_accuracy'][0])} to "
            f"{_f(m['wilson_95_interval_accuracy'][1])})."
            if m["wilson_95_interval_accuracy"]
            else "."
        ),
        "Exact alias matching can mark a right answer incorrect (for example extra words or a",
        "different valid form); the audit queue samples such cases for manual review.",
        "",
        "Can't tell by reason: "
        + (
            ", ".join(f"`{k}` {v}" for k, v in m["cant_tell_by_reason"].items())
            if m["cant_tell_by_reason"]
            else "none"
        )
        + ".",
        "",
        "## Agreement and truncation",
        "",
        "| Cluster count | Questions | Correct | Accuracy |",
        "|---|---|---|---|",
        *(
            f"| {k} | {v['n']} | {v['correct']} | {_f(v['accuracy'])} |"
            for k, v in m["accuracy_by_cluster_count"].items()
        ),
        "",
        "| Dominant cluster share | Questions | Correct | Accuracy |",
        "|---|---|---|---|",
        *(
            f"| {k} | {v['n']} | {v['correct']} | {_f(v['accuracy'])} |"
            for k, v in m["accuracy_by_dominant_cluster_share"].items()
        ),
        "",
        f"- Primary answer matches a largest sample cluster: "
        f"{m['primary_matches_largest_cluster_count']} of {c['complete']}",
        f"- Truncated primary answers (no EOS within the token limit): "
        f"{m['primary_truncated_count']}",
        "- Truncated samples per question: "
        + ", ".join(f"{k}: {v}" for k, v in m["truncated_sample_count_distribution"].items()),
        "",
        "## Feature summaries (complete analyses)",
        "",
        "| Feature | Median correct | Median incorrect | Mean correct | Mean incorrect |",
        "|---|---|---|---|---|",
        *(
            f"| `{name}` | {_f(v['correct'].get('median'))} | {_f(v['incorrect'].get('median'))} | "
            f"{_f(v['correct'].get('mean'))} | {_f(v['incorrect'].get('mean'))} |"
            for name, v in m["feature_summaries"].items()
        ),
        "",
        "## Single-feature AUROC diagnostics",
        "",
        "Positive class: incorrect. Tie-aware (ties count one half). Directions were declared",
        "before the run; a value below 0.5 means the feature pointed the other way. No",
        "confidence intervals; with this sample size the values are rough.",
        "",
        "| Feature | Declared direction | n | AUROC |",
        "|---|---|---|---|",
        *(
            f"| `{name}` | {v['direction']} | {v['n']} | {_f(v['auroc_incorrect_positive'])} |"
            for name, v in m["single_feature_auroc_diagnostics"].items()
        ),
        "",
        "## Runtime and resources",
        "",
        "| Stage | Median s | p90 s | Mean s | Max s |",
        "|---|---|---|---|---|",
        *(
            f"| `{name}` | {_f(v.get('median'))} | {_f(v.get('p90'))} | {_f(v.get('mean'))} | "
            f"{_f(v.get('max'))} |"
            for name, v in m["timing_seconds"].items()
        ),
        "",
        "Per-stage times come from the stored analyses; a reused analysis keeps its original",
        "times.",
        "",
        "| Session | Status | Evaluated | Analyses run | Reused | Wall s | Model load s "
        "| Peak RSS GiB | Peak VRAM alloc GiB | Peak VRAM reserved GiB | Min free RAM GiB "
        "| Cache unchanged |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {s['session_index']} | {s['exit_status']} | {s['records_evaluated']} | "
            f"{s['analyses_run']} | {s['analyses_reused']} | {_f(s['wall_seconds'], 1)} | "
            f"{_f(s['model_load_seconds'], 1)} | {_f(s['peak_rss_bytes'] / gib, 2)} | "
            f"{_f(s['peak_vram_allocated_bytes'] / gib, 2)} | "
            f"{_f(s['peak_vram_reserved_bytes'] / gib, 2)} | "
            f"{_f(s['min_available_ram_bytes'] / gib, 2)} | "
            f"{_f(s['hf_cache_digest_before'] == s['hf_cache_digest_after'])} |"
            for s in sessions
        ),
        "",
        "## Stored outputs (git-ignored)",
        "",
        f"- Analysis store: {summary['storage']['analysis_db_bytes']:,} bytes",
        f"- Evaluation ledger: {summary['storage']['evaluation_db_bytes']:,} bytes",
        f"- Summary JSON: {summary_bytes:,} bytes; audit queue: "
        f"{summary['storage']['audit_queue_bytes']:,} bytes",
        f"- Audit queue entries: {summary['audit_queue']['entries']} ("
        + ", ".join(f"{k} {v}" for k, v in summary["audit_queue"]["by_stratum"].items())
        + ")",
        "",
        "## Limitations",
        "",
        "- 500 questions from one source split, one model, one prompt and one seed. The results",
        "  describe this configuration on this pilot only and say nothing about other data.",
        "- Labels come from exact normalized alias matching (D29) without manual audit yet;",
        "  correct answers phrased differently from every alias count as incorrect.",
        "- The NLI equivalence rule and clustering are provisional baselines (D24), not validated.",
        "- AUROCs are single-feature diagnostics on development data, not a fitted or calibrated",
        "  model, and must not be used to choose thresholds for the final test.",
        "- The model may have seen TriviaQA during pretraining (EXPERIMENT_CONTRACT §11).",
        "- Timings are wall-clock on one laptop GPU in one system state.",
        "",
    ]
    return "\n".join(lines)


# --- command line -------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_triviaqa_pilot.py",
        description="Run, report and verify the TriviaQA pilot evaluation (local files only).",
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    parser.add_argument("--analysis-db", type=Path, default=None, help="analysis store path")
    parser.add_argument("--evaluation-db", type=Path, default=None, help="evaluation ledger path")
    parser.add_argument("--output-dir", type=Path, default=None, help="ignored report directory")
    parser.add_argument("--limit", type=int, default=None, help="first N pilot records (smoke)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="verify inputs and report RAM/VRAM; loads no model")
    commands.add_parser("run", help="analyze, label and checkpoint each record (resumable)")
    report = commands.add_parser("report", help="write the summary, audit queue and report")
    report.add_argument("--write-doc", action="store_true", help="also write docs/PILOT_RESULTS.md")
    commands.add_parser("verify", help="fresh-process checks of stores and reports")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers = {
        "preflight": cmd_preflight,
        "run": cmd_run,
        "report": cmd_report,
        "verify": cmd_verify,
    }
    try:
        return handlers[args.command](args)
    except (PilotRunError, EvaluationError, tq.TriviaQAError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
