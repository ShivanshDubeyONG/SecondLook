"""Run, report and verify the frozen TriviaQA calibration-partition inference (D40).

Commands:
    preflight   verify the tracked manifest, the calibration JSONL, the frozen configuration,
                ignored output paths, stores, lock, CUDA, model cache, disk, RAM and VRAM;
                loads no model. The final-test file is checked by size and mtime only
    run         analyze, store, assess and checkpoint each calibration record in partition
                order; resumable; loads both models once, offline, behind a network guard
    report      write the ignored summary JSON and audit queue (no tracked document)
    verify      fresh-process checks of stores, labels, digests, model cache, network and
                summary

This is the only script that may load the calibration partition
(``secondlook.partition_evaluation.CALIBRATION_RUNNER``). It has no option for any other
partition: training has its own runner, and final test, reserve and source test are
refused. Calibration has no pilot prefix. Every scientific setting comes from the frozen
``secondlook_experiment_v1`` configuration; ``--limit`` (smoke runs) and the store paths are
operational and get their own run ID. Every command appends the files it opened to an
ignored access log.

Nothing here fits a calibrator or chooses a threshold: that is
``calibrate_triviaqa_combiners.py``, run later on the completed ledger.

``--help`` imports no torch, transformers, DuckDB or socket.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from run_triviaqa_training import (  # noqa: E402
    MIN_FREE_DISK_BYTES,
    cache_digest,
    frozen_check,
    git_status,
    install_network_guard,
    memory_status,
    models_cached,
    other_runner_processes,
)
from secondlook import partition_evaluation as pe  # noqa: E402
from secondlook.datasets import partitions as pt  # noqa: E402
from secondlook.datasets import triviaqa as tq  # noqa: E402

PARTITION = pt.CALIBRATION
RUNNER = pe.CALIBRATION_RUNNER
OUTPUT_DIR = PurePosixPath("artifacts/evaluation")
STEM = "triviaqa_calibration_v1"
ANALYSIS_DB = OUTPUT_DIR / f"{STEM}_analyses.duckdb"
EVALUATION_DB = OUTPUT_DIR / f"{STEM}_evaluations.duckdb"
LOCK_FILE = OUTPUT_DIR / f"{STEM}.lock"
ACCESS_LOG = OUTPUT_DIR / f"{STEM}_access_log.jsonl"
CACHE_DIR = PurePosixPath("hf_cache")
PROGRESS_EVERY = 100


class CalibrationRunError(Exception):
    """A preflight, run, report or verification check failed."""


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str), flush=True)


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root: Path = args.root.resolve()

    def resolve(value: Path | None, default: PurePosixPath) -> Path:
        return (value if value is not None else root / default).resolve()

    return {
        "root": root,
        "analysis_db": resolve(args.analysis_db, ANALYSIS_DB),
        "evaluation_db": resolve(args.evaluation_db, EVALUATION_DB),
        "output_dir": resolve(args.output_dir, OUTPUT_DIR),
        "lock": resolve(args.lock_file, LOCK_FILE),
        "access_log": root / ACCESS_LOG,
        "cache": root / CACHE_DIR,
    }


def _stem(limit: int | None) -> str:
    return STEM if limit is None else f"{STEM}_limit{limit}"


def load_calibration(root: Path, limit: int | None, opened: list[str]) -> pe.LoadedPartition:
    """The only call in the repository that names the calibration runner."""
    return pe.load_partition_input(root, PARTITION, limit=limit, opened=opened, runner=RUNNER)


def final_test_metadata(root: Path) -> dict[str, Any]:
    """Size and mtime of the final-test file from the tracked manifest; never reads it."""
    manifest = json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text("utf-8"))
    return pe.protected_file_metadata(root, manifest, pt.FINAL_TEST)


def record_access(paths: Mapping[str, Path], command: str, opened: Sequence[str]) -> None:
    """Append one canonical line to the ignored access log: what this command opened."""
    entry = {"command": command, "partition": PARTITION, "files_opened": list(opened)}
    log = paths["access_log"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(pe.canonical_json(entry) + "\n")


def allowed_files(loaded: pe.LoadedPartition) -> set[str]:
    return {
        pt.DEFAULT_PARTITION_MANIFEST.as_posix(),
        loaded.manifest["partitions"][PARTITION]["local_output"]["relative_path"],
    }


# --- commands -------------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    paths = _paths(args)
    root = paths["root"]
    started = time.perf_counter()
    opened: list[str] = []
    loaded = load_calibration(root, args.limit, opened)
    record_access(paths, "preflight", opened)
    from secondlook.analysis import AnalysisConfig
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    mismatches = frozen_check(AnalysisConfig())
    stores: dict[str, Any] = {}
    if paths["evaluation_db"].exists():
        with PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
            stores["evaluation_db"] = {
                "runs": {
                    r: (ledger.run_status(r) or {}) | {"records": ledger.count(r)}
                    for r in ledger.run_ids()
                }
            }
    else:
        stores["evaluation_db"] = "absent"
    if paths["analysis_db"].exists():
        with AnalysisStore.open(StorageConfig(paths["analysis_db"], read_only=True)) as store:
            stores["analysis_db"] = {"analyses": store.count()}
    else:
        stores["analysis_db"] = "absent"
    status = memory_status()
    disk = shutil.disk_usage(
        paths["evaluation_db"].parent if paths["evaluation_db"].parent.exists() else root
    )
    git = git_status(root, paths)
    cached = models_cached(paths["cache"])
    final_test = final_test_metadata(root)
    report: dict[str, Any] = {
        "partition": PARTITION,
        "records_planned": len(loaded.records),
        "identity": loaded.identity,
        "files_opened": opened,
        "final_test_file_metadata_only": final_test,
        "frozen_config_mismatches": mismatches,
        "git": git,
        "stores": stores,
        "models_cached": cached,
        "model_cache": cache_digest(paths["cache"]),
        "memory": status,
        "disk_free_gib": round(disk.free / 2**30, 1),
        "lock_present": paths["lock"].exists(),
        "other_runner_processes": other_runner_processes(),
        "preflight_seconds": round(time.perf_counter() - started, 1),
    }
    _print(report)
    ok = (
        not mismatches
        and set(opened) <= allowed_files(loaded)
        and git["partition_manifest_tracked"]
        and git["partition_manifest_unmodified"]
        and all(v != "NOT IGNORED" for v in git["outputs"].values())
        and status["cuda_available"]
        and all(cached.values())
        and disk.free >= MIN_FREE_DISK_BYTES
        and not report["lock_present"]
        and not report["other_runner_processes"]
        and final_test.get("size_matches_manifest", False)
    )
    print("preflight: " + ("OK" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    paths = _paths(args)
    network_attempts = [0]
    install_network_guard(network_attempts)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    others = other_runner_processes()
    if others:
        raise CalibrationRunError(f"other runner processes are active: {others}; not starting")
    lock = pe.RunLock(paths["lock"])
    lock.acquire(
        {"command": "run", "partition": PARTITION, "record_limit": args.limit},
        clear_stale=args.clear_stale_lock,
    )
    try:
        return _run_locked(args, paths, network_attempts)
    finally:
        lock.release()


def _run_locked(
    args: argparse.Namespace, paths: Mapping[str, Path], network_attempts: list[int]
) -> int:
    opened: list[str] = []
    loaded = load_calibration(paths["root"], args.limit, opened)
    record_access(paths, "run", opened)
    if not set(opened) <= allowed_files(loaded):
        raise CalibrationRunError(f"unexpected files were opened: {opened}")
    records = loaded.records
    for name in ("analysis_db", "evaluation_db"):
        paths[name].parent.mkdir(parents=True, exist_ok=True)

    import psutil  # type: ignore[import-untyped]
    import torch

    from secondlook.analysis import AnalysisConfig, SecondLookAnalyzer
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    config = AnalysisConfig()
    mismatches = frozen_check(config)
    if mismatches:
        raise CalibrationRunError(f"frozen configuration differs from live defaults: {mismatches}")
    if not torch.cuda.is_available():
        raise CalibrationRunError("CUDA is not available")
    before = cache_digest(paths["cache"])
    print(f"records planned: {len(records)}; memory before load: {memory_status()}", flush=True)
    load_started = time.perf_counter()
    analyzer = SecondLookAnalyzer.load(config, paths["cache"] / "hub")
    load_seconds = time.perf_counter() - load_started
    if analyzer.config != AnalysisConfig() or frozen_check(analyzer.config):
        raise CalibrationRunError("loaded analyzer configuration differs from the frozen defaults")
    frozen = pt.frozen_experiment_config()
    if analyzer.fingerprint.analysis_pipeline_version != frozen["analysis_pipeline_version"]:
        raise CalibrationRunError("analysis pipeline version differs from the frozen value")
    configuration = pe.run_config(
        partition_identity=loaded.identity,
        analysis_config=config.to_dict(),
        execution_fingerprint=analyzer.fingerprint.to_dict(),
        experiment_config=frozen,
        record_limit=args.limit,
    )
    run_id = pe.run_id_for(configuration)
    print(f"models loaded in {load_seconds:.1f}s; evaluation run {run_id}", flush=True)

    process = psutil.Process()
    peaks = {"rss": process.memory_info().rss, "min_available": psutil.virtual_memory().available}
    torch.cuda.reset_peak_memory_stats()

    def sample() -> None:
        peaks["rss"] = max(peaks["rss"], process.memory_info().rss)
        peaks["min_available"] = min(peaks["min_available"], psutil.virtual_memory().available)

    def resources() -> str:
        return (
            f"ram_avail={psutil.virtual_memory().available / 2**30:.2f}GiB "
            f"vram_alloc={torch.cuda.memory_allocated() / 2**30:.2f}GiB "
            f"vram_reserved={torch.cuda.memory_reserved() / 2**30:.2f}GiB"
        )

    stats = pe.PartitionRunStats()
    with (
        AnalysisStore.open(StorageConfig(paths["analysis_db"])) as analysis_store,
        PartitionEvaluationStore.open(paths["evaluation_db"]) as ledger,
    ):
        ledger.ensure_run(run_id, configuration, len(records))
        session = ledger.start_session(run_id)
        exit_status = "error"
        try:
            pe.run_partition(
                records,
                analyzer,
                analysis_store,
                ledger,
                run_id,
                progress=lambda line: print(line, flush=True),
                every=PROGRESS_EVERY,
                after_commit=sample,
                resources=resources,
                stats=stats,
            )
            if ledger.count(run_id) == len(records):
                ledger.mark_complete(run_id)
            exit_status = "completed"
        except KeyboardInterrupt:
            exit_status = "interrupted"
            raise
        finally:
            sample()
            after = cache_digest(paths["cache"])
            ledger.end_session(
                run_id,
                session,
                {
                    "exit_status": exit_status,
                    "records_evaluated": stats.evaluated,
                    "records_skipped": stats.skipped,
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
                    "network_attempts": network_attempts[0],
                    "pilot_prefix_status": "not_applicable",
                },
            )
        total = ledger.count(run_id)
        run_status = ledger.run_status(run_id)
    _print(
        {
            "evaluation_run_id": run_id,
            "exit_status": exit_status,
            "skipped_already_committed": stats.skipped,
            "evaluated_this_session": stats.evaluated,
            "analyses_run": stats.analyses_run,
            "analyses_reused": stats.analyses_reused,
            "ledger_records_for_run": total,
            "run_complete": run_status["completed"] if run_status else False,
            "hf_cache_unchanged": before["sha256"] == after["sha256"],
            "network_attempts": network_attempts[0],
            "files_opened": opened,
        }
    )
    return 0 if exit_status == "completed" and total == len(records) else 1


def _select_run(ledger: Any, limit: int | None) -> str:
    runs = [r for r in ledger.run_ids() if ledger.run_config(r)["record_limit"] == limit]
    if len(runs) != 1:
        raise CalibrationRunError(
            f"expected exactly one run with record_limit={limit}, found {len(runs)}"
        )
    return str(runs[0])


def build_report(
    paths: Mapping[str, Path], limit: int | None, opened: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[pe.PartitionEvaluation], pe.LoadedPartition]:
    """The summary and audit queue, regenerated from the stores; reads no model."""
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    loaded = load_calibration(paths["root"], limit, opened)
    with PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
        run_id = _select_run(ledger, limit)
        status = ledger.run_status(run_id)
        evaluations = ledger.records(run_id)
        configuration = ledger.run_config(run_id)
        sessions = ledger.sessions(run_id)
    if not status or not status["completed"] or len(evaluations) != len(loaded.records):
        raise CalibrationRunError("the run is not complete; not reporting")
    inputs = {r.question_id: r for r in loaded.records}
    queue = pe.audit_queue(evaluations, inputs, run_id)
    summary = {
        "evaluation_run_id": run_id,
        "run_config": configuration,
        "metrics": pe.summarize_partition(
            evaluations, {r.question_id: r.answer_type for r in loaded.records}
        ),
        "sessions": [
            {
                k: (v.isoformat() if hasattr(v, "isoformat") else v)
                for k, v in s.items()
                if k != "evaluation_run_id"
            }
            for s in sessions
        ],
        "audit_queue": pe.audit_counts(queue),
    }
    return summary, queue, evaluations, loaded


def _summary_bytes(summary: Mapping[str, Any]) -> bytes:
    return (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _queue_bytes(queue: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(pe.canonical_json(e) + "\n" for e in queue).encode("utf-8")


def cmd_report(args: argparse.Namespace) -> int:
    paths = _paths(args)
    opened: list[str] = []
    summary, queue, _, _ = build_report(paths, args.limit, opened)
    record_access(paths, "report", opened)
    output = paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    stem = _stem(args.limit)
    tq._write_atomic(output / f"{stem}_audit_queue.jsonl", _queue_bytes(queue))
    tq._write_atomic(output / f"{stem}_summary.json", _summary_bytes(summary))
    _print(
        {
            "evaluation_run_id": summary["evaluation_run_id"],
            "written": [f"{stem}_summary.json", f"{stem}_audit_queue.jsonl"],
            "audit_queue": summary["audit_queue"],
        }
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    paths = _paths(args)
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    opened: list[str] = []
    loaded = load_calibration(paths["root"], args.limit, opened)
    records = loaded.records
    checks: dict[str, bool] = {}
    with (
        PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger,
        AnalysisStore.open(StorageConfig(paths["analysis_db"], read_only=True)) as store,
    ):
        run_id = _select_run(ledger, args.limit)
        evaluations = ledger.records(run_id)
        sessions = ledger.sessions(run_id)
        status = ledger.run_status(run_id)
        configuration = ledger.run_config(run_id) or {}
        ids = [e.question_id for e in evaluations]
        checks["run_is_calibration_without_pilot_prefix"] = configuration.get("partition", {}).get(
            "partition"
        ) == PARTITION and not any(
            key.startswith("pilot") for key in configuration.get("partition", {})
        )
        checks["row_count_matches_partition"] = len(evaluations) == len(records)
        checks["ordinals_are_0_to_n_minus_1"] = [e.ordinal for e in evaluations] == list(
            range(len(records))
        )
        checks["question_ids_unique"] = len(set(ids)) == len(ids)
        checks["analysis_ids_unique"] = len({e.analysis_id for e in evaluations}) == len(ids)
        checks["question_ids_in_partition_order"] = ids == [r.question_id for r in records]
        if args.limit is None:
            entry = loaded.manifest["partitions"][PARTITION]
            checks["ordered_digest_matches_manifest"] = (
                tq.question_ids_sha256(ids) == entry["ordered_question_ids_sha256"]
            )
            checks["membership_digest_matches_manifest"] = (
                tq.question_ids_sha256(sorted(ids)) == entry["membership_sha256"]
            )
        reproduce = labels = True
        for evaluation, record in zip(evaluations, records, strict=False):
            stored = store.get(evaluation.analysis_id)
            if (
                stored is None
                or pe.build_partition_evaluation(run_id, record, stored.result) != evaluation
            ):
                reproduce = False
            label, target = evaluation.correctness_label, evaluation.binary_target
            if evaluation.analysis_status == "cant_tell":
                labels &= label is None and target is None
            else:
                labels &= (
                    label in ("correct", "incorrect", "ambiguous")
                    and target == {"correct": 0, "incorrect": 1, "ambiguous": None}[label]
                )
        checks["every_evaluation_reproduces_from_its_stored_analysis"] = reproduce
        checks["labels_and_targets_follow_policy"] = labels
        checks["analysis_store_holds_exactly_these_analyses"] = store.count() == len(evaluations)
        checks["run_marked_complete"] = bool(status and status["completed"])
        current_cache = cache_digest(paths["cache"])["sha256"]
        checks["hf_cache_unchanged"] = bool(sessions) and all(
            s["hf_cache_digest_before"] == s["hf_cache_digest_after"] == current_cache
            for s in sessions
        )
        checks["no_network_attempts"] = bool(sessions) and all(
            s["network_attempts"] == 0 for s in sessions
        )
    summary, queue, _, _ = build_report(paths, args.limit, opened)
    record_access(paths, "verify", opened)
    checks["only_calibration_files_opened"] = set(opened) <= allowed_files(loaded)
    output, stem = paths["output_dir"], _stem(args.limit)
    summary_path = output / f"{stem}_summary.json"
    checks["summary_regenerates_identically"] = (
        summary_path.is_file() and summary_path.read_bytes() == _summary_bytes(summary)
    )
    queue_path = output / f"{stem}_audit_queue.jsonl"
    checks["audit_queue_regenerates_identically"] = (
        queue_path.is_file() and queue_path.read_bytes() == _queue_bytes(queue)
    )
    _print({"evaluation_run_id": run_id, "records": len(evaluations), "checks": checks})
    return 0 if all(checks.values()) else 1


# --- command line ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_triviaqa_calibration.py",
        description=(
            "Run, report and verify the frozen TriviaQA calibration-partition inference. Local "
            "files only; training, final test, reserve and source test are never opened (the "
            "final-test file is checked by size and mtime only). Fits nothing."
        ),
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    parser.add_argument("--analysis-db", type=Path, default=None, help="analysis store path")
    parser.add_argument("--evaluation-db", type=Path, default=None, help="evaluation ledger path")
    parser.add_argument("--output-dir", type=Path, default=None, help="ignored report directory")
    parser.add_argument("--lock-file", type=Path, default=None, help="runner lock file path")
    parser.add_argument(
        "--limit", type=int, default=None, help="first N calibration records (smoke runs only)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="verify inputs and environment; loads no model")
    run = commands.add_parser("run", help="analyze, assess and checkpoint each record")
    run.add_argument(
        "--clear-stale-lock",
        action="store_true",
        help="remove a lock whose process no longer exists (never kills a process)",
    )
    commands.add_parser("report", help="write the ignored summary and audit queue")
    commands.add_parser("verify", help="fresh-process checks of stores and the summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "preflight": cmd_preflight,
        "run": cmd_run,
        "report": cmd_report,
        "verify": cmd_verify,
    }
    try:
        return handlers[args.command](args)
    except (CalibrationRunError, pe.PartitionEvaluationError, tq.TriviaQAError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
