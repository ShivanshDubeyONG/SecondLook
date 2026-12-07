"""Run, report and verify the frozen TriviaQA training-partition evaluation (D37).

Commands:
    preflight   verify inputs, frozen configuration, stores, lock, CUDA, model cache, disk,
                RAM and VRAM; loads no model
    run         analyze, store, assess and checkpoint each training record in partition
                order; resumable; loads both models once, offline
    report      write the ignored summary JSON and audit queue; with --write-doc also the
                tracked aggregate-only docs/TRAINING_RUN_RESULTS.md
    verify      fresh-process checks of stores, labels, pilot prefix, summary and report

Only the training partition of ``triviaqa_partitions_v1`` can be evaluated: calibration,
final test, reserve and source test are never opened. Every scientific setting comes from
the frozen ``secondlook_experiment_v1`` configuration and is checked against the live
defaults; there are no command-line overrides for them. ``--limit`` (smoke runs) and the
store paths are operational and get their own run ID.

``--help`` imports no torch, transformers, DuckDB or socket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondlook import partition_evaluation as pe  # noqa: E402
from secondlook.datasets import partitions as pt  # noqa: E402
from secondlook.datasets import triviaqa as tq  # noqa: E402

PARTITION = pt.TRAINING
OUTPUT_DIR = PurePosixPath("artifacts/evaluation")
ANALYSIS_DB = OUTPUT_DIR / "triviaqa_training_v1_analyses.duckdb"
EVALUATION_DB = OUTPUT_DIR / "triviaqa_training_v1_evaluations.duckdb"
LOCK_FILE = OUTPUT_DIR / "triviaqa_training_v1.lock"
PILOT_ANALYSIS_DB = OUTPUT_DIR / "triviaqa_pilot_v1_analyses.duckdb"
POLICY_ARTIFACT = OUTPUT_DIR / "triviaqa_correctness_policy_v1.json"
POLICY_ARTIFACT_SHA256 = "e6891f78611ca8ad453e58b89181e93358129708077f33f0bdae2b24750ded5f"
TRACKED_DOC = PurePosixPath("docs/TRAINING_RUN_RESULTS.md")
CACHE_DIR = PurePosixPath("hf_cache")
STEM = "triviaqa_training_v1"
PROGRESS_EVERY = 100
MIN_FREE_DISK_BYTES = 2 * 2**30
RUNNER_SCRIPTS = (
    "run_triviaqa_training.py",
    "run_triviaqa_pilot.py",
    "run_triviaqa_calibration.py",
)
BLOCKED_EVENTS = frozenset(
    {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.bind",
        "socket.sendto",
        "socket.sendmsg",
        "urllib.Request",
        "http.client.connect",
    }
)


class TrainingRunError(Exception):
    """A preflight, run, report or verification check failed."""


class PilotPrefixMismatch(TrainingRunError):
    """A recomputed pilot-prefix record differs scientifically from the pilot."""


# --- helpers --------------------------------------------------------------------------------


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
        "pilot_db": root / PILOT_ANALYSIS_DB,
        "policy": root / POLICY_ARTIFACT,
        "cache": root / CACHE_DIR,
    }


def _stem(limit: int | None) -> str:
    return STEM if limit is None else f"{STEM}_limit{limit}"


def cache_digest(cache_dir: Path) -> dict[str, Any]:
    """SHA-256 of the sorted (relative path, size) listing; a download would change it."""
    entries = sorted(
        (path.relative_to(cache_dir).as_posix(), path.stat().st_size)
        for path in cache_dir.rglob("*")
        if path.is_file()
    )
    digest = hashlib.sha256(pe.canonical_json(entries).encode("utf-8")).hexdigest()
    return {"files": len(entries), "bytes": sum(size for _, size in entries), "sha256": digest}


def models_cached(cache_dir: Path) -> dict[str, bool]:
    frozen = pt.frozen_experiment_config()
    result = {}
    for section in ("primary_generation", "nli"):
        model_id, revision = frozen[section]["model_id"], frozen[section]["revision"]
        folder = cache_dir / "hub" / ("models--" + model_id.replace("/", "--"))
        result[model_id] = (folder / "snapshots" / revision).is_dir()
    return result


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


def other_runner_processes() -> list[int]:
    """PIDs of other Python processes running a SecondLook evaluation runner script."""
    import psutil

    # The venv's python.exe on Windows is a launcher whose child is the real interpreter,
    # with the same command line: this process's own ancestors are therefore excluded.
    me = psutil.Process()
    own = {me.pid, *(p.pid for p in me.parents())}
    found = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.info["pid"] in own:
            continue
        name = (process.info.get("name") or "").lower()
        argv = process.info.get("cmdline") or []
        if not name.startswith("python"):
            continue
        if any(Path(a).name in RUNNER_SCRIPTS for a in argv) and "run" in argv:
            found.append(int(process.info["pid"]))
    return found


def git_status(root: Path, paths: Mapping[str, Path]) -> dict[str, Any]:
    """Tracked manifest and ignored outputs, via local git only."""

    def git(*args: str) -> int:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=False).returncode

    manifest = pt.DEFAULT_PARTITION_MANIFEST.as_posix()
    ignored = {}
    for name in ("analysis_db", "evaluation_db", "output_dir", "lock"):
        path = paths[name]
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            ignored[name] = "outside repository"
            continue
        ignored[name] = "ignored" if git("check-ignore", "-q", relative) == 0 else "NOT IGNORED"
    return {
        "partition_manifest_tracked": git("ls-files", "--error-unmatch", manifest) == 0,
        "partition_manifest_unmodified": git("diff", "--quiet", "--", manifest) == 0,
        "outputs": ignored,
    }


def frozen_check(config: Any) -> list[str]:
    return pe.frozen_config_mismatches(
        pt.frozen_experiment_config(), pe.live_experiment_values(config)
    )


def load_policy(path: Path) -> dict[int, dict[str, Any]]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != POLICY_ARTIFACT_SHA256:
        raise TrainingRunError("correctness-policy artifact does not match its recorded SHA-256")
    records = json.loads(data)["records"]
    return {int(r["ordinal"]): r for r in records}


def install_network_guard(counter: list[int]) -> None:
    """Block and count every network attempt in this process; there is no fallback."""

    def hook(event: str, _args: tuple[Any, ...]) -> None:
        if event in BLOCKED_EVENTS:
            counter[0] += 1
            raise RuntimeError(f"network access blocked: {event}")

    sys.addaudithook(hook)


# --- pilot prefix ---------------------------------------------------------------------------


def verify_pilot_prefix(
    records: Sequence[pe.PartitionInput],
    ledger: Any,
    run_id: str,
    training_store: Any,
    pilot_store: Any,
    policy: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare every committed prefix record with the pilot. Content-free result."""
    compared = 0
    for record in records:
        evaluation = ledger.get_record(run_id, record.ordinal)
        if evaluation is None:
            raise PilotPrefixMismatch(f"prefix ordinal {record.ordinal} is not committed")
        new = training_store.get(evaluation.analysis_id)
        old = pilot_store.get(evaluation.analysis_id)
        if new is None:
            raise PilotPrefixMismatch(f"prefix ordinal {record.ordinal}: training analysis missing")
        problems = pe.compare_pilot_record(
            new.result, None if old is None else old.result, evaluation, policy.get(record.ordinal)
        )
        if problems:
            raise PilotPrefixMismatch(f"prefix ordinal {record.ordinal}: {problems[0]}")
        compared += 1
    return {"status": "passed", "compared": compared}


# --- commands -------------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    paths = _paths(args)
    root = paths["root"]
    started = time.perf_counter()
    opened: list[str] = []
    loaded = pe.load_partition_input(root, PARTITION, limit=args.limit, opened=opened)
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
        config = StorageConfig(paths["analysis_db"], read_only=True)
        with AnalysisStore.open(config) as store:
            stores["analysis_db"] = {"analyses": store.count()}
    else:
        stores["analysis_db"] = "absent"
    load_policy(paths["policy"])
    status = memory_status()
    disk = shutil.disk_usage(
        paths["evaluation_db"].parent if paths["evaluation_db"].parent.exists() else root
    )
    lock = pe.RunLock(paths["lock"])
    git = git_status(root, paths)
    cached = models_cached(paths["cache"])
    report: dict[str, Any] = {
        "partition": PARTITION,
        "records_planned": len(loaded.records),
        "pilot_prefix_count": loaded.pilot_prefix_count,
        "identity": loaded.identity,
        "files_opened": opened,
        "frozen_config_mismatches": mismatches,
        "git": git,
        "stores": stores,
        "pilot_analysis_store_present": paths["pilot_db"].is_file(),
        "policy_artifact_verified": True,
        "models_cached": cached,
        "model_cache": cache_digest(paths["cache"]),
        "memory": status,
        "disk_free_gib": round(disk.free / 2**30, 1),
        "lock_present": paths["lock"].exists(),
        "lock_content": lock.read() if paths["lock"].exists() else None,
        "other_runner_processes": other_runner_processes(),
        "preflight_seconds": round(time.perf_counter() - started, 1),
    }
    _print(report)
    allowed = {
        pt.DEFAULT_PARTITION_MANIFEST.as_posix(),
        loaded.manifest["partitions"][PARTITION]["local_output"]["relative_path"],
        tq.DEFAULT_PILOT_MANIFEST.as_posix(),
        json.loads((root / tq.DEFAULT_PILOT_MANIFEST).read_text("utf-8"))["local_output"][
            "relative_path"
        ],
    }
    ok = (
        not mismatches
        and set(opened) <= allowed
        and git["partition_manifest_tracked"]
        and git["partition_manifest_unmodified"]
        and all(v != "NOT IGNORED" for v in git["outputs"].values())
        and status["cuda_available"]
        and all(cached.values())
        and disk.free >= MIN_FREE_DISK_BYTES
        and not report["lock_present"]
        and not report["other_runner_processes"]
        and report["pilot_analysis_store_present"]
    )
    print("preflight: " + ("OK" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    paths = _paths(args)
    root = paths["root"]
    network_attempts = [0]
    install_network_guard(network_attempts)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    others = other_runner_processes()
    if others:
        raise TrainingRunError(f"other runner processes are active: {others}; not starting")
    lock = pe.RunLock(paths["lock"])
    lock.acquire(
        {"command": "run", "partition": PARTITION, "record_limit": args.limit},
        clear_stale=args.clear_stale_lock,
    )
    try:
        return _run_locked(args, paths, root, network_attempts)
    finally:
        lock.release()


def _run_locked(
    args: argparse.Namespace, paths: Mapping[str, Path], root: Path, network_attempts: list[int]
) -> int:
    loaded = pe.load_partition_input(root, PARTITION, limit=args.limit)
    records = loaded.records
    prefix = min(loaded.pilot_prefix_count, len(records))
    policy = load_policy(paths["policy"])
    for name in ("analysis_db", "evaluation_db"):
        paths[name].parent.mkdir(parents=True, exist_ok=True)

    import psutil
    import torch

    from secondlook.analysis import AnalysisConfig, SecondLookAnalyzer
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    config = AnalysisConfig()
    mismatches = frozen_check(config)
    if mismatches:
        raise TrainingRunError(f"frozen configuration differs from live defaults: {mismatches}")
    if not torch.cuda.is_available():
        raise TrainingRunError("CUDA is not available")
    before = cache_digest(paths["cache"])
    print(f"records planned: {len(records)}; memory before load: {memory_status()}", flush=True)
    load_started = time.perf_counter()
    analyzer = SecondLookAnalyzer.load(config, paths["cache"] / "hub")
    load_seconds = time.perf_counter() - load_started
    if analyzer.config != AnalysisConfig() or frozen_check(analyzer.config):
        raise TrainingRunError("loaded analyzer configuration differs from the frozen defaults")
    frozen = pt.frozen_experiment_config()
    if analyzer.fingerprint.analysis_pipeline_version != frozen["analysis_pipeline_version"]:
        raise TrainingRunError("analysis pipeline version differs from the frozen value")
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
    prefix_state = {"status": "not_reached"}
    with (
        AnalysisStore.open(StorageConfig(paths["analysis_db"])) as analysis_store,
        AnalysisStore.open(StorageConfig(paths["pilot_db"], read_only=True)) as pilot_store,
        PartitionEvaluationStore.open(paths["evaluation_db"]) as ledger,
    ):
        ledger.ensure_run(run_id, configuration, len(records))

        def gate(record: pe.PartitionInput) -> None:
            if record.ordinal == prefix and prefix_state["status"] != "passed":
                result = verify_pilot_prefix(
                    records[:prefix], ledger, run_id, analysis_store, pilot_store, policy
                )
                prefix_state["status"] = result["status"]
                print(f"pilot prefix verified: {result}", flush=True)

        def check(
            record: pe.PartitionInput, data: Mapping[str, Any], evaluation: pe.PartitionEvaluation
        ) -> None:
            if record.ordinal >= prefix:
                return
            old = pilot_store.get(evaluation.analysis_id)
            problems = pe.compare_pilot_record(
                data, None if old is None else old.result, evaluation, policy.get(record.ordinal)
            )
            if problems:
                prefix_state["status"] = f"mismatch at ordinal {record.ordinal}"
                raise PilotPrefixMismatch(f"prefix ordinal {record.ordinal}: {problems[0]}")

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
                before_record=gate,
                check_record=check,
                after_commit=sample,
                resources=resources,
                stats=stats,
            )
            if prefix_state["status"] != "passed":
                result = verify_pilot_prefix(
                    records[:prefix], ledger, run_id, analysis_store, pilot_store, policy
                )
                prefix_state["status"] = result["status"]
            if ledger.count(run_id) == len(records):
                ledger.mark_complete(run_id)
            exit_status = "completed"
        except KeyboardInterrupt:
            exit_status = "interrupted"
            raise
        except PilotPrefixMismatch:
            exit_status = "pilot_prefix_mismatch"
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
                    "pilot_prefix_status": prefix_state["status"],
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
            "pilot_prefix": prefix_state["status"],
            "hf_cache_unchanged": before["sha256"] == after["sha256"],
            "network_attempts": network_attempts[0],
        }
    )
    return 0 if exit_status == "completed" and total == len(records) else 1


def _select_run(ledger: Any, limit: int | None) -> str:
    runs = [r for r in ledger.run_ids() if ledger.run_config(r)["record_limit"] == limit]
    if len(runs) != 1:
        raise TrainingRunError(
            f"expected exactly one run with record_limit={limit}, found {len(runs)}"
        )
    return str(runs[0])


def build_report(
    paths: Mapping[str, Path], limit: int | None
) -> tuple[dict[str, Any], list[dict[str, Any]], list[pe.PartitionEvaluation], pe.LoadedPartition]:
    """The summary and audit queue, regenerated from the stores; reads no model."""
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    loaded = pe.load_partition_input(paths["root"], PARTITION, limit=limit)
    with PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
        run_id = _select_run(ledger, limit)
        status = ledger.run_status(run_id)
        evaluations = ledger.records(run_id)
        configuration = ledger.run_config(run_id)
        sessions = ledger.sessions(run_id)
    if not status or not status["completed"] or len(evaluations) != len(loaded.records):
        raise TrainingRunError("the run is not complete; not reporting")
    inputs = {r.question_id: r for r in loaded.records}
    queue = pe.audit_queue(evaluations, inputs, run_id)
    queue_bytes = "".join(pe.canonical_json(e) + "\n" for e in queue).encode("utf-8")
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
        "audit_queue": pe.audit_counts(queue) | {"bytes": len(queue_bytes)},
        "storage": {
            "analysis_db_bytes": paths["analysis_db"].stat().st_size,
            "evaluation_db_bytes": paths["evaluation_db"].stat().st_size,
        },
    }
    return summary, queue, evaluations, loaded


def _summary_bytes(summary: Mapping[str, Any]) -> bytes:
    return (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def cmd_report(args: argparse.Namespace) -> int:
    paths = _paths(args)
    summary, queue, evaluations, loaded = build_report(paths, args.limit)
    output = paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    stem = _stem(args.limit)
    queue_path = output / f"{stem}_audit_queue.jsonl"
    summary_path = output / f"{stem}_summary.json"
    tq._write_atomic(queue_path, "".join(pe.canonical_json(e) + "\n" for e in queue).encode())
    data = _summary_bytes(summary)
    tq._write_atomic(summary_path, data)
    written = {"summary": summary_path.name, "audit_queue": queue_path.name}
    if args.write_doc:
        if args.limit is not None:
            raise TrainingRunError("the tracked report is written only for the full partition")
        document = render_markdown(summary, len(data))
        check_no_protected_text(document, loaded.records, evaluations)
        tq._write_atomic(paths["root"] / TRACKED_DOC, document.encode("utf-8"))
        written["tracked_doc"] = TRACKED_DOC.as_posix()
    _print(
        {
            "evaluation_run_id": summary["evaluation_run_id"],
            "written": written,
            "audit_queue": summary["audit_queue"],
        }
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    paths = _paths(args)
    root = paths["root"]
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    loaded = pe.load_partition_input(root, PARTITION, limit=args.limit)
    records = loaded.records
    prefix = min(loaded.pilot_prefix_count, len(records))
    policy = load_policy(paths["policy"])
    checks: dict[str, bool] = {}
    with (
        PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger,
        AnalysisStore.open(StorageConfig(paths["analysis_db"], read_only=True)) as store,
        AnalysisStore.open(StorageConfig(paths["pilot_db"], read_only=True)) as pilot_store,
    ):
        run_id = _select_run(ledger, args.limit)
        evaluations = ledger.records(run_id)
        sessions = ledger.sessions(run_id)
        status = ledger.run_status(run_id)
        ids = [e.question_id for e in evaluations]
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
        checks["only_training_partition_ids"] = set(ids) <= {r.question_id for r in records} and (
            all(loaded.manifest["overlap_audit"]["checks"].values())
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
        try:
            verify_pilot_prefix(records[:prefix], ledger, run_id, store, pilot_store, policy)
            checks["pilot_prefix_reproduces"] = True
        except PilotPrefixMismatch as error:
            print(f"pilot prefix: {error}", flush=True)
            checks["pilot_prefix_reproduces"] = False
        checks["run_marked_complete"] = bool(status and status["completed"])
        current_cache = cache_digest(paths["cache"])["sha256"]
        checks["hf_cache_unchanged"] = bool(sessions) and all(
            s["hf_cache_digest_before"] == s["hf_cache_digest_after"] == current_cache
            for s in sessions
        )
        checks["no_network_attempts"] = bool(sessions) and all(
            s["network_attempts"] == 0 for s in sessions
        )
    summary, queue, _, _ = build_report(paths, args.limit)
    stem = _stem(args.limit)
    output = paths["output_dir"]
    summary_path = output / f"{stem}_summary.json"
    checks["summary_regenerates_identically"] = (
        summary_path.is_file() and summary_path.read_bytes() == _summary_bytes(summary)
    )
    queue_path = output / f"{stem}_audit_queue.jsonl"
    checks["audit_queue_regenerates_identically"] = queue_path.is_file() and (
        queue_path.read_bytes()
        == "".join(pe.canonical_json(e) + "\n" for e in queue).encode("utf-8")
    )
    if args.limit is None:
        doc_path = root / TRACKED_DOC
        checks["tracked_report_exists"] = doc_path.is_file()
        # a checkout with core.autocrlf may turn LF into CRLF
        document = (
            doc_path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            if doc_path.is_file()
            else ""
        )
        try:
            check_no_protected_text(document, records, evaluations)
            checks["tracked_report_has_no_dataset_text"] = True
        except TrainingRunError:
            checks["tracked_report_has_no_dataset_text"] = False
        checks["tracked_report_matches_summary"] = document == render_markdown(
            summary, len(_summary_bytes(summary))
        )
    _print({"evaluation_run_id": run_id, "records": len(evaluations), "checks": checks})
    return 0 if all(checks.values()) else 1


# --- tracked report -------------------------------------------------------------------------


# Fixed configuration-parameter names that the report must print and that also occur as
# reference aliases or answers. They are template text, never copied from a record.
TEMPLATE_TERMS = frozenset({"temperature"})


def check_no_protected_text(
    document: str,
    records: Sequence[pe.PartitionInput],
    evaluations: Sequence[pe.PartitionEvaluation],
) -> None:
    """Fail on any question ID or question, or any alias or answer of 5+ characters as a word."""
    for record in records:
        if record.question_id in document or record.question in document:
            raise TrainingRunError("tracked report contains a question ID or question")
    texts = {a for r in records for a in r.usable_aliases} | {
        t for e in evaluations if (t := e.primary_answer_text)
    }
    for text in texts:
        if text.strip() in TEMPLATE_TERMS:
            continue
        if len(text.strip()) >= 5 and re.search(
            rf"(?<!\w){re.escape(text.strip())}(?!\w)", document
        ):
            raise TrainingRunError("tracked report contains an alias or answer")
    if re.search(r"[A-Za-z]:[\\/]|/home/|/Users/", document):
        raise TrainingRunError("tracked report contains an absolute path")


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10_000 else str(value)
    return f"{value:.{digits}f}"


def _dist(values: Mapping[str, int]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in values.items()) or "none"


def render_markdown(summary: Mapping[str, Any], summary_bytes: int) -> str:
    """Aggregate-only Markdown; every number comes from ``summary``."""
    m = summary["metrics"]
    c = m["counts"]
    cfg = summary["run_config"]
    part = cfg["partition"]
    a = cfg["analysis_config"]
    fp = cfg["execution_fingerprint"]
    sessions = summary["sessions"]
    gib = 2**30
    total_wall = sum(s["wall_seconds"] or 0 for s in sessions)
    evaluated = sum(s["records_evaluated"] or 0 for s in sessions)
    t = m["timing_seconds"]["total_seconds"]
    labels = ("correct", "ambiguous", "incorrect", "cant_tell")

    def by_label_table(title: str, key: str) -> list[str]:
        table = m[key]
        values = sorted({v for label in labels for v in table[label]}, key=_sort_key)
        return [
            f"| {title} | " + " | ".join(labels) + " |",
            "|---|" + "---|" * len(labels),
            *(
                f"| {v} | " + " | ".join(str(table[label].get(v, 0)) for label in labels) + " |"
                for v in values
            ),
        ]

    lines = [
        "# TriviaQA training-partition run (development data)",
        "",
        "Generated by `experiments/run_triviaqa_training.py report --write-doc` from the stored",
        "run. Aggregate statistics only: no question IDs, questions, aliases or answers.",
        "",
        "> **Read this first.**",
        "> - These are the 8,000 records of the frozen **training/development** partition",
        ">   (`triviaqa_partitions_v1`, D36, D37). This is **not** calibration and **not** final",
        ">   evaluation. The calibration and final-test partitions were not touched.",
        "> - **No model was fitted** (no feature combiner, no Platt scaling) and **no threshold",
        ">   was selected**. The AUROCs below are single-feature development diagnostics.",
        "> - Labels come from `exact_with_forward_containment_ambiguity_v1` (D35): exact alias",
        ">   matching is the only route to `correct`; forward containment is `ambiguous`.",
        ">   Ambiguous and can't-tell records are **excluded from binary metrics**.",
        "> - Exact matching misses valid paraphrases and alias gaps (those count as incorrect),",
        ">   and containment does not imply correctness.",
        "> - The model may have seen TriviaQA during pretraining (EXPERIMENT_CONTRACT section 11).",
        "> - SecondLook measures uncertainty, not truth. Agreement between samples is not",
        ">   correctness: consistent samples can be consistently wrong.",
        "",
        "## Run identity",
        "",
        f"- Evaluation run ID: `{summary['evaluation_run_id']}`",
        f"- Runner `{cfg['runner_version']}`; record schema `{cfg['record_schema_version']}`; "
        f"experiment contract `{cfg['experiment_contract_version']}`",
        f"- Correctness policy `{cfg['correctness_policy_version']}`; matching rule "
        f"`{cfg['matching_rule_version']}`",
        f"- Analysis pipeline `{fp['analysis_pipeline_version']}`; prompt "
        f"`{a['expected_prompt_version']}`",
        f"- Generation `{a['primary']['model_name']}` @ `{a['primary']['revision']}`, "
        f"{a['primary']['dtype']}, greedy, max_new_tokens {a['primary']['max_new_tokens']}, "
        f"{a['primary']['num_alternatives']} next-token alternatives",
        f"- Sampling: {a['sampling']['num_samples']} samples, seed {a['sampling']['seed']}, "
        f"temperature {a['sampling']['temperature']}, top_p {a['sampling']['top_p']}, top_k "
        f"{a['sampling']['top_k']}, repetition_penalty {a['sampling']['repetition_penalty']}",
        f"- NLI `{a['nli']['model_id']}` @ `{a['nli']['revision']}`; rule "
        f"`{a['equivalence_rule_version']}`; clustering `{a['clustering_algorithm_version']}`",
        f"- Partition `{part['partition_version']}` / `{part['partition']}`, "
        f"{part['expected_count']:,} records from source `{part['source_split']}` at "
        f"`{part['source_revision']}`",
        f"- Ordered-ID digest `{part['ordered_question_ids_sha256']}`; membership digest "
        f"`{part['membership_sha256']}`; JSONL SHA-256 `{part['jsonl_sha256']}`",
        f"- Runtime: torch {fp['torch_version']}, transformers {fp['transformers_version']}, "
        f"CUDA {fp['cuda_runtime']}, "
        + ", ".join(d.get("gpu_name") or d["device"] for d in fp["devices"]),
        "",
        "## Pilot-prefix reproducibility",
        "",
        f"The first {part['pilot_prefix_count']} training records are the original pilot. Each "
        "recomputed analysis was compared with the stored pilot analysis of the same analysis ID",
        "with timing values removed: generated token IDs and texts, the five samples, token",
        "statistics, NLI probabilities and clusters had to be exactly equal, and the tri-state",
        "output had to equal the stored correctness-policy artifact. Session results: "
        + ", ".join(f"session {s['session_index']}: {s['pilot_prefix_status']}" for s in sessions)
        + ".",
        "",
        "## Outcomes",
        "",
        "| Records | Complete | Can't tell | Correct | Ambiguous | Incorrect | Determinate |",
        "|---|---|---|---|---|---|---|",
        f"| {c['records']:,} | {c['complete']:,} | {c['cant_tell']} | {c['correct']:,} | "
        f"{c['ambiguous']} | {c['incorrect']:,} | {c['determinate']:,} |",
        "",
        f"- Ambiguity rate of complete analyses: **{_f(m['ambiguity_rate_of_complete'])}**",
        f"- Determinate exact accuracy, correct / (correct + incorrect): "
        f"**{_f(m['determinate_exact_accuracy'])}**",
        f"- Can't tell by reason: {_dist(m['cant_tell_by_reason'])}; by stage: "
        f"{_dist(m['cant_tell_by_stage'])}",
        "",
        "## Agreement, clustering and truncation by label",
        "",
        *by_label_table("Cluster count", "cluster_count_by_label"),
        "",
        *by_label_table("Dominant cluster share", "dominant_cluster_share_by_label"),
        "",
        *by_label_table("Primary-to-cluster relationship", "primary_relationship_by_label"),
        "",
        "`in_largest_cluster`: the primary answer is bidirectionally equivalent to every sample",
        "of a largest cluster; `in_smaller_cluster`: to every sample of a smaller cluster only;",
        "`partial_equivalence_only`: to some samples but no complete cluster;",
        "`no_equivalent_sample`: to none.",
        "",
        *by_label_table("Primary truncated", "primary_truncated_by_label"),
        "",
        *by_label_table("Truncated samples", "truncated_sample_count_by_label"),
        "",
        "## Answer types",
        "",
        "| Answer type | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
        *(
            f"| {k} | " + " | ".join(str(v.get(label, 0)) for label in labels) + " |"
            for k, v in m["answer_type_by_label"].items()
        ),
        "",
        "## Feature summaries",
        "",
        "Medians (means in parentheses). `ambiguous` is shown separately and is not part of",
        "`all determinate`.",
        "",
        "| Feature | All determinate | Correct | Incorrect | Ambiguous |",
        "|---|---|---|---|---|",
        *(
            f"| `{name}` | "
            + " | ".join(
                f"{_f(v[g].get('median'))} ({_f(v[g].get('mean'))})"
                for g in ("all_determinate", "correct", "incorrect", "ambiguous")
            )
            + " |"
            for name, v in m["feature_summaries"].items()
        ),
        "",
        "## Single-feature AUROC (determinate records only)",
        "",
        "Positive class: incorrect (correct = 0, incorrect = 1); ambiguous and can't-tell",
        "records excluded. Tie-aware; directions declared before the pilot run (D32). No",
        "confidence intervals are reported yet. These are development diagnostics: no feature",
        "is selected and no combined model is fitted from them.",
        "",
        "| Feature | Declared sign | n correct | n incorrect | excluded ambiguous "
        "| excluded can't tell | AUROC |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| `{name}` | {v['direction']} | {v['n_correct']:,} | {v['n_incorrect']:,} | "
            f"{v['n_excluded_ambiguous']} | {v['n_excluded_cant_tell']} | "
            f"{_f(v['auroc_incorrect_positive'])} |"
            for name, v in m["single_feature_auroc_determinate"].items()
        ),
        "",
        "## Runtime and resources",
        "",
        f"- Wall time over all sessions: {total_wall / 3600:.2f} h for {evaluated:,} newly "
        f"evaluated records ({evaluated / total_wall * 60 if total_wall else 0:.1f} records/min)",
        f"- Per-record total latency (s): median {_f(t.get('median'))}, p90 {_f(t.get('p90'))}, "
        f"p99 {_f(t.get('p99'))}, max {_f(t.get('max'))}",
        f"- Warm-up: median total latency of the first 100 records "
        f"{_f(m['warm_up_total_seconds']['first_100_median'])} s, remaining "
        f"{_f(m['warm_up_total_seconds']['remaining_median'])} s",
        "",
        "| Stage | Median s | p90 s | p99 s | Mean s | Max s |",
        "|---|---|---|---|---|---|",
        *(
            f"| `{name}` | {_f(v.get('median'))} | {_f(v.get('p90'))} | {_f(v.get('p99'))} | "
            f"{_f(v.get('mean'))} | {_f(v.get('max'))} |"
            for name, v in m["timing_seconds"].items()
        ),
        "",
        "| Session | Status | Evaluated | Skipped | Analyses run | Reused | Wall s | Load s "
        "| Peak RSS GiB | Peak VRAM alloc GiB | Peak VRAM reserved GiB | Min free RAM GiB "
        "| Cache unchanged | Network attempts |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {s['session_index']} | {s['exit_status']} | {s['records_evaluated']} | "
            f"{s['records_skipped']} | {s['analyses_run']} | {s['analyses_reused']} | "
            f"{_f(s['wall_seconds'], 1)} | {_f(s['model_load_seconds'], 1)} | "
            f"{_f(s['peak_rss_bytes'] / gib, 2)} | {_f(s['peak_vram_allocated_bytes'] / gib, 2)} | "
            f"{_f(s['peak_vram_reserved_bytes'] / gib, 2)} | "
            f"{_f(s['min_available_ram_bytes'] / gib, 2)} | "
            f"{_f(s['hf_cache_digest_before'] == s['hf_cache_digest_after'])} | "
            f"{s['network_attempts']} |"
            for s in sessions
        ),
        "",
        "Per-stage times come from the stored analyses; a reused analysis keeps its original",
        "times. All durations are wall-clock on one laptop GPU in one system state.",
        "",
        "## Stored outputs (git-ignored)",
        "",
        f"- Analysis store: {summary['storage']['analysis_db_bytes']:,} bytes",
        f"- Evaluation ledger: {summary['storage']['evaluation_db_bytes']:,} bytes",
        f"- Summary JSON: {summary_bytes:,} bytes; audit queue: "
        f"{summary['audit_queue']['bytes']:,} bytes, {summary['audit_queue']['entries']} entries ("
        + ", ".join(f"{k} {v}" for k, v in summary["audit_queue"]["by_stratum"].items())
        + ")",
        "",
        "## Limitations",
        "",
        "- One source split, one model, one prompt and one sampling seed; the numbers describe",
        "  this configuration on these development records only.",
        "- Labels are automatic. Exact matching misses valid paraphrases, reorderings and alias",
        "  gaps; forward containment is held out as ambiguous rather than resolved.",
        "- Excluding ambiguous and can't-tell records changes the evaluated population.",
        "- The NLI equivalence rule and clustering are provisional baselines (D24), not validated.",
        "- Single-feature AUROCs are not a fitted or calibrated model and are not final results.",
        "- Token-level values are local uncertainty indicators, not calibrated correctness",
        "  probabilities.",
        "",
    ]
    return "\n".join(lines)


def _sort_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


# --- command line ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_triviaqa_training.py",
        description=(
            "Run, report and verify the frozen TriviaQA training-partition evaluation. Local "
            "files only; calibration, final test, reserve and source test are never opened."
        ),
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    parser.add_argument("--analysis-db", type=Path, default=None, help="analysis store path")
    parser.add_argument("--evaluation-db", type=Path, default=None, help="evaluation ledger path")
    parser.add_argument("--output-dir", type=Path, default=None, help="ignored report directory")
    parser.add_argument("--lock-file", type=Path, default=None, help="runner lock file path")
    parser.add_argument(
        "--limit", type=int, default=None, help="first N training records (smoke runs only)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="verify inputs and environment; loads no model")
    run = commands.add_parser("run", help="analyze, assess and checkpoint each record")
    run.add_argument(
        "--clear-stale-lock",
        action="store_true",
        help="remove a lock whose process no longer exists (never kills a process)",
    )
    report = commands.add_parser("report", help="write the summary, audit queue and report")
    report.add_argument(
        "--write-doc", action="store_true", help="also write docs/TRAINING_RUN_RESULTS.md"
    )
    commands.add_parser("verify", help="fresh-process checks of stores and reports")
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
    except (TrainingRunError, pe.PartitionEvaluationError, tq.TriviaQAError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
