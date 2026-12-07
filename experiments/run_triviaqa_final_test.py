"""Preflight, run, report and verify the frozen TriviaQA final test (D42).

Commands:
    preflight   check the plan, protocol and executor IDs, the D39 combiners, the D41
                calibrators and state policy, package versions, the manifest's final-test
                entry, the frozen configuration, git, stores, lock, CUDA, model cache, disk,
                RAM and processes. Opens the manifest and the nine artifact files only: the
                final-test file is checked by size and mtime, never read. Loads no model
    run         analyze, label and checkpoint each final-test record in partition order;
                resumable, write-once; loads both models once, offline, behind a network
                guard, under an exclusive lock
    report      apply the four frozen combiners and calibrators and the token-only state
                policy, compute the frozen plan's metrics, and write the ignored summary,
                scores and audit queue plus the tracked report and figures; refuses until
                every final-test ordinal has a committed evaluation
    verify      fresh-process checks of the ledger, labels, artifact links, probabilities,
                states, metrics, report and figures, access log, model cache and network

This is the only script that may load the final-test partition
(``secondlook.partition_evaluation.FINAL_TEST_RUNNER``), and it can do so only after
``secondlook.final_test.authorize`` has checked every frozen input with the network guard
installed and the final-test lock held. It has no option to choose a partition, a path, a
record limit, an artifact, a threshold or a setting: the only option is the project root.
Nothing here fits a model or selects a threshold. A stale lock is never removed: inspect the
stores, then delete it by hand. Every command appends the files it opened to an ignored
access log.

``--help`` imports no torch, transformers, DuckDB, scikit-learn or socket.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from run_triviaqa_training import (  # noqa: E402
    MIN_FREE_DISK_BYTES,
    RUNNER_SCRIPTS,
    cache_digest,
    frozen_check,
    git_status,
    memory_status,
    models_cached,
)
from secondlook import partition_evaluation as pe  # noqa: E402
from secondlook.datasets import partitions as pt  # noqa: E402
from secondlook.datasets import triviaqa as tq  # noqa: E402

if TYPE_CHECKING:
    from secondlook import final_test as ft_module

PARTITION = pt.FINAL_TEST
RUNNER = pe.FINAL_TEST_RUNNER
CACHE_DIR = PurePosixPath("hf_cache")
PROGRESS_EVERY = 100
# Test seams only. The real final-test entry is refused with anything but the frozen inputs
# (final_test.check_inputs) and with any resample count but the plan's.
EXPECTED_INPUTS: Any = None  # None means secondlook.final_test.FROZEN_INPUTS
RESAMPLES: int | None = None  # None means the plan's 2,000


class FinalTestRunError(Exception):
    """A preflight, run, report or verification check failed."""


def _ft() -> Any:
    from secondlook import final_test

    return final_test


def _inputs() -> ft_module.FrozenInputs:
    inputs: ft_module.FrozenInputs = (
        _ft().FROZEN_INPUTS if EXPECTED_INPUTS is None else EXPECTED_INPUTS
    )
    return inputs


def _resamples(inputs: ft_module.FrozenInputs) -> int:
    from secondlook import calibration as cal

    resamples = cal.BOOTSTRAP_RESAMPLES if RESAMPLES is None else RESAMPLES
    if inputs == _ft().FROZEN_INPUTS and resamples != cal.BOOTSTRAP_RESAMPLES:
        raise FinalTestRunError("the real final test uses exactly the plan's 2,000 resamples")
    return resamples


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str), flush=True)


def _paths(root: Path) -> dict[str, Path]:
    ft = _ft()
    root = root.resolve()
    return {
        "root": root,
        "analysis_db": root / ft.ANALYSIS_DB,
        "evaluation_db": root / ft.EVALUATION_DB,
        "output_dir": root / ft.OUTPUT_DIR,
        "lock": root / ft.LOCK_FILE,
        "access_log": root / ft.ACCESS_LOG,
        "summary": root / ft.SUMMARY,
        "scores": root / ft.SCORES,
        "audit_queue": root / ft.AUDIT_QUEUE,
        "cache": root / CACHE_DIR,
    }


def record_access(paths: Mapping[str, Path], command: str, opened: Sequence[str]) -> None:
    """Append one canonical line to the ignored access log: what this command opened."""
    entry = {"command": command, "partition": PARTITION, "files_opened": list(opened)}
    log = paths["access_log"]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(pe.canonical_json(entry) + "\n")


def load_final_test(
    root: Path, authorization: ft_module.FinalTestAuthorization, opened: list[str]
) -> pe.LoadedPartition:
    """The only call in the repository that names the final-test runner."""
    return pe.load_partition_input(
        root, PARTITION, opened=opened, runner=RUNNER, authorization=authorization
    )


def other_runner_processes() -> list[int]:
    """PIDs of other Python processes running any SecondLook runner, this one included."""
    import psutil  # type: ignore[import-untyped]

    names = {*RUNNER_SCRIPTS, Path(__file__).name}
    me = psutil.Process()
    own = {me.pid, *(p.pid for p in me.parents())}
    found = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.info["pid"] in own:
            continue
        name = (process.info.get("name") or "").lower()
        argv = process.info.get("cmdline") or []
        if name.startswith("python") and any(Path(a).name in names for a in argv):
            found.append(int(process.info["pid"]))
    return found


def install_guard() -> list[int]:
    attempts = [0]
    _ft().install_network_guard(attempts)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    return attempts


@contextmanager
def authorized(
    paths: Mapping[str, Path], command: str
) -> Iterator[tuple[ft_module.FinalTestAuthorization, ft_module.CheckedInputs, list[int]]]:
    """Network guard, exclusive lock, authorization. A stale lock is never removed."""
    attempts = install_guard()
    others = other_runner_processes()
    if others:
        raise FinalTestRunError(f"other runner processes are active: {others}; not starting")
    lock = pe.RunLock(paths["lock"])
    lock.acquire({"command": command, "partition": PARTITION}, clear_stale=False)
    try:
        authorization, checked = _ft().authorize(paths["root"], lock=lock, inputs=_inputs())
        yield authorization, checked, attempts
    finally:
        lock.release()


def _write_once(path: Path, data: bytes) -> None:
    """Write ``data`` unless the file exists; an existing different file is never replaced."""
    if path.exists():
        if path.read_bytes() != data:
            raise FinalTestRunError(f"{path.name} exists with different content; not replacing")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tq._write_atomic(path, data)


# --- preflight ------------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    paths = _paths(args.root)
    root = paths["root"]
    started = time.perf_counter()
    ft = _ft()
    checked = ft.check_inputs(root, _inputs())
    _resamples(_inputs())
    record_access(paths, "preflight", checked.opened)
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
    disk = shutil.disk_usage(paths["output_dir"] if paths["output_dir"].exists() else root)
    git = git_status(root, paths)
    cached = models_cached(paths["cache"])
    report: dict[str, Any] = {
        "partition": PARTITION,
        "execution_id": ft.FROZEN_EXECUTION_ID,
        "records_planned": checked.manifest["partitions"][PARTITION]["count"],
        "files_opened": checked.opened,
        "final_test_file_metadata_only": checked.file_metadata,
        "package_versions": checked.package_versions,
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
    final_name = checked.manifest["partitions"][PARTITION]["local_output"]["relative_path"]
    ok = (
        not mismatches
        and final_name not in checked.opened
        and set(checked.opened) < ft.allowed_files(checked.manifest)
        and git["partition_manifest_tracked"]
        and git["partition_manifest_unmodified"]
        and all(v == "ignored" for v in git["outputs"].values())
        and status["cuda_available"]
        and all(cached.values())
        and disk.free >= MIN_FREE_DISK_BYTES
        and not report["lock_present"]
        and not report["other_runner_processes"]
    )
    print("preflight: " + ("OK" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


# --- run ------------------------------------------------------------------------------------


def load_analyzer(cache: Path) -> tuple[Any, float]:
    """Both models, once, offline. Replaced only in synthetic tests."""
    import torch

    from secondlook.analysis import AnalysisConfig, SecondLookAnalyzer

    if not torch.cuda.is_available():
        raise FinalTestRunError("CUDA is not available")
    started = time.perf_counter()
    analyzer = SecondLookAnalyzer.load(AnalysisConfig(), cache / "hub")
    return analyzer, time.perf_counter() - started


class Resources:
    """Peak RAM and VRAM over a session. Replaced only in synthetic tests."""

    def __init__(self) -> None:
        import psutil
        import torch

        self._psutil, self._torch = psutil, torch
        self._process = psutil.Process()
        self.rss = self._process.memory_info().rss
        self.min_available = psutil.virtual_memory().available
        torch.cuda.reset_peak_memory_stats()

    def sample(self) -> None:
        self.rss = max(self.rss, self._process.memory_info().rss)
        self.min_available = min(self.min_available, self._psutil.virtual_memory().available)

    def line(self) -> str:
        cuda = self._torch.cuda
        return (
            f"ram_avail={self._psutil.virtual_memory().available / 2**30:.2f}GiB "
            f"vram_alloc={cuda.memory_allocated() / 2**30:.2f}GiB "
            f"vram_reserved={cuda.memory_reserved() / 2**30:.2f}GiB"
        )

    def peaks(self) -> dict[str, int]:
        cuda = self._torch.cuda
        return {
            "peak_rss_bytes": self.rss,
            "peak_vram_allocated_bytes": cuda.max_memory_allocated(),
            "peak_vram_reserved_bytes": cuda.max_memory_reserved(),
            "min_available_ram_bytes": self.min_available,
        }


def run_configuration(
    loaded: pe.LoadedPartition, analyzer: Any, inputs: ft_module.FrozenInputs
) -> dict[str, Any]:
    """The run identity: the partition-evaluation configuration plus the final-test binding."""
    ft = _ft()
    from secondlook.analysis import AnalysisConfig

    if analyzer.config != AnalysisConfig() or frozen_check(analyzer.config):
        raise FinalTestRunError("the analyzer configuration differs from the frozen defaults")
    frozen = pt.frozen_experiment_config()
    if analyzer.fingerprint.analysis_pipeline_version != frozen["analysis_pipeline_version"]:
        raise FinalTestRunError("analysis pipeline version differs from the frozen value")
    return pe.run_config(
        partition_identity=loaded.identity,
        analysis_config=analyzer.config.to_dict(),
        execution_fingerprint=analyzer.fingerprint.to_dict(),
        experiment_config=frozen,
        record_limit=None,
        final_test_binding=ft.binding(inputs),
    )


def cmd_run(args: argparse.Namespace) -> int:
    paths = _paths(args.root)
    with authorized(paths, "run") as (authorization, checked, attempts):
        opened = list(checked.opened)
        loaded = load_final_test(paths["root"], authorization, opened)
        record_access(paths, "run", opened)
        if not set(opened) <= _ft().allowed_files(loaded.manifest):
            raise FinalTestRunError(f"unexpected files were opened: {opened}")
        return _run_locked(paths, loaded, authorization, attempts, opened)


def _run_locked(
    paths: Mapping[str, Path],
    loaded: pe.LoadedPartition,
    authorization: ft_module.FinalTestAuthorization,
    attempts: list[int],
    opened: list[str],
) -> int:
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    records = loaded.records
    if len(records) != authorization.inputs.final_test["record_count"]:
        raise FinalTestRunError("the partition size differs from the frozen expectation")
    paths["output_dir"].mkdir(parents=True, exist_ok=True)
    before = cache_digest(paths["cache"])
    print(f"records planned: {len(records)}; memory before load: {memory_status()}", flush=True)
    analyzer, load_seconds = load_analyzer(paths["cache"])
    configuration = run_configuration(loaded, analyzer, authorization.inputs)
    run_id = pe.run_id_for(configuration)
    print(f"models loaded in {load_seconds:.1f}s; final-test run {run_id}", flush=True)
    resources = Resources()
    stats = pe.PartitionRunStats()
    with (
        AnalysisStore.open(StorageConfig(paths["analysis_db"])) as analysis_store,
        PartitionEvaluationStore.open(paths["evaluation_db"]) as ledger,
    ):
        existing = ledger.run_ids()
        if any(r != run_id for r in existing):
            raise FinalTestRunError("the final-test ledger holds a different run; not starting")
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
                after_commit=resources.sample,
                resources=resources.line,
                stats=stats,
            )
            if ledger.count(run_id) == len(records):
                ledger.mark_complete(run_id)
            exit_status = "completed"
        except KeyboardInterrupt:
            exit_status = "interrupted"
            raise
        finally:
            resources.sample()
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
                    **resources.peaks(),
                    "hf_cache_digest_before": before["sha256"],
                    "hf_cache_digest_after": after["sha256"],
                    "network_attempts": attempts[0],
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
            "network_attempts": attempts[0],
            "files_opened": opened,
        }
    )
    return 0 if exit_status == "completed" and total == len(records) else 1


# --- report ---------------------------------------------------------------------------------


def _summary_bytes(summary: Mapping[str, Any]) -> bytes:
    return (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _lines_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(pe.canonical_json(r) + "\n" for r in rows).encode("utf-8")


def _the_run(ledger: Any, loaded: pe.LoadedPartition, inputs: Any) -> tuple[str, dict[str, Any]]:
    """The single complete final-test run, bound to the frozen inputs, or an error."""
    runs = ledger.run_ids()
    if len(runs) != 1:
        raise FinalTestRunError(f"expected exactly one final-test run, found {len(runs)}")
    run_id = str(runs[0])
    configuration = ledger.run_config(run_id) or {}
    if (
        pe.run_id_for(configuration) != run_id
        or configuration.get("partition") != loaded.identity
        or configuration.get("record_limit") is not None
        or configuration.get("final_test_binding") != _ft().binding(inputs)
    ):
        raise FinalTestRunError("the final-test run is not bound to the frozen inputs")
    status = ledger.run_status(run_id)
    if not status or not status["completed"] or ledger.count(run_id) != len(loaded.records):
        raise FinalTestRunError("the final-test run is not complete; not reporting")
    return run_id, configuration


def build_outputs(
    paths: Mapping[str, Path],
    loaded: pe.LoadedPartition,
    authorization: ft_module.FinalTestAuthorization,
    checked: ft_module.CheckedInputs,
    progress: Callable[[str], None] | None = None,
) -> tuple[Any, dict[str, Any], dict[PurePosixPath, bytes]]:
    """The result, the ignored summary and every output's bytes, from the ledger alone."""
    ft = _ft()
    from secondlook import final_test_report as report
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    inputs = authorization.inputs
    with PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger:
        run_id, _ = _the_run(ledger, loaded, inputs)
        evaluations = ledger.records(run_id)
        sessions = ledger.sessions(run_id)
    data = ft.final_test_data(
        evaluations,
        run_id,
        inputs.final_test,
        {r.question_id: r.answer_type for r in loaded.records},
    )
    result = ft.evaluate(
        data,
        checked.artifacts,
        ft.identity(authorization, run_id),
        resamples=_resamples(inputs),
        progress=progress,
    )
    summary = result.summary()
    queue = pe.audit_queue(evaluations, {r.question_id: r for r in loaded.records}, run_id)
    ignored = {
        "sessions": [
            {
                k: v
                for k, v in s.items()
                if k
                in (
                    "exit_status",
                    "records_evaluated",
                    "records_skipped",
                    "network_attempts",
                    "hf_cache_digest_before",
                    "hf_cache_digest_after",
                )
            }
            for s in sessions
        ],
        "audit_queue": pe.audit_counts(queue),
    }
    outputs = {
        ft.SUMMARY: _summary_bytes(summary | {"run": ignored}),
        ft.SCORES: _lines_bytes(result.score_rows()),
        ft.AUDIT_QUEUE: _lines_bytes(queue),
        **report.render_outputs(summary),
    }
    return result, summary, outputs


def cmd_report(args: argparse.Namespace) -> int:
    paths = _paths(args.root)
    with authorized(paths, "report") as (authorization, checked, _):
        opened = list(checked.opened)
        loaded = load_final_test(paths["root"], authorization, opened)
        record_access(paths, "report", opened)
        _, summary, outputs = build_outputs(
            paths, loaded, authorization, checked, lambda line: print(line, flush=True)
        )
        for relative, data in outputs.items():
            _write_once(paths["root"] / relative, data)
    _print(
        {
            "evaluation_run_id": summary["identity"]["evaluation_run_id"],
            "written": sorted(str(p) for p in outputs),
            "promise_checks": summary["states"]["promise_checks"],
        }
    )
    return 0


# --- verify ---------------------------------------------------------------------------------


@contextmanager
def _no_fitting() -> Iterator[None]:
    """Every fitting and selection entry point raises while the result is recomputed."""
    from secondlook import calibration as cal
    from secondlook import combiner as cb
    from secondlook import state_policy as sp

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise FinalTestRunError("a fitting or threshold-selection function was called")

    targets = [
        (cal, "fit_platt"),
        (cal, "crossfit"),
        (cal, "run_calibration"),
        (cb, "fit_combiner"),
        (sp, "select_thresholds"),
    ]
    saved = [(module, name, getattr(module, name)) for module, name in targets]
    try:
        for module, name, _ in saved:
            setattr(module, name, refuse)
        yield
    finally:
        for module, name, original in saved:
            setattr(module, name, original)


def _independent_checks(result: Any, artifacts: Mapping[str, Any]) -> dict[str, bool]:
    """Recompute logits, probabilities and states from the stored artifact parameters."""
    import math

    from secondlook import calibration as cal
    from secondlook import combiner as cb
    from secondlook import combiner_selection as cs
    from secondlook import state_policy as sp

    ft = _ft()
    data = result.data
    position = {int(p): j for j, p in enumerate(data.complete)}
    logits_ok = probabilities_ok = True
    for m in cb.METHODS:
        combiner = artifacts["combiners"][m]
        calibrator = artifacts["calibrators"][m]
        columns = [cs.ALL_INPUTS.index(f) for f in combiner["feature_order"]]
        for i, j in position.items():
            values = data.records[i].values
            z = float(combiner["intercept"]) + math.fsum(
                c * (values[k] - mu) / s
                for c, k, mu, s in zip(
                    combiner["coefficients"],
                    columns,
                    combiner["scaler"]["mean"],
                    combiner["scaler"]["scale"],
                    strict=True,
                )
            )
            stored_z = float(result.logits[m][j])
            logits_ok &= math.isclose(z, stored_z, rel_tol=1e-12, abs_tol=1e-12)
            p = ft.math_probability(calibrator["slope"], calibrator["intercept"], stored_z)
            probabilities_ok &= math.isclose(
                p, float(result.probabilities[m][j]), rel_tol=1e-12, abs_tol=1e-15
            )
    policy = artifacts["policy"]
    low, high = policy["consistent"]["threshold_z"], policy["high_risk"]["threshold_z"]
    states_ok = len(result.states) == len(data.records)
    for i, record in enumerate(data.records):
        state = result.states[i]
        if record.analysis_status != "complete":
            states_ok &= state == sp.NOT_ASSESSED
            continue
        z = float(result.logits[cal.DEPLOYMENT_METHOD][position[i]])
        if low is not None and z <= low and record.dominant_cluster_share == 1.0:
            expected = sp.CONSISTENT
        elif high is not None and z >= high:
            expected = sp.HIGH_RISK
        else:
            expected = sp.UNCERTAIN
        states_ok &= state == expected
    return {
        "logits_reproduce_from_combiner_parameters": logits_ok,
        "probabilities_reproduce_from_calibrator_parameters": probabilities_ok,
        "states_reproduce_from_policy_thresholds": states_ok,
        "exactly_one_state_per_record": len(result.states) == len(data.records)
        and all(s in sp.STATES for s in result.states),
    }


def cmd_verify(args: argparse.Namespace) -> int:
    paths = _paths(args.root)
    ft = _ft()
    from secondlook import calibration as cal
    from secondlook import final_test_plan as fp
    from secondlook.correctness import AMBIGUOUS
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    checks: dict[str, bool] = {}
    with authorized(paths, "verify") as (authorization, checked, attempts):
        opened = list(checked.opened)
        loaded = load_final_test(paths["root"], authorization, opened)
        records = loaded.records
        entry = loaded.manifest["partitions"][PARTITION]
        with (
            PartitionEvaluationStore.open(paths["evaluation_db"], read_only=True) as ledger,
            AnalysisStore.open(StorageConfig(paths["analysis_db"], read_only=True)) as store,
        ):
            run_id, configuration = _the_run(ledger, loaded, authorization.inputs)
            evaluations = ledger.records(run_id)
            sessions = ledger.sessions(run_id)
            ids = [e.question_id for e in evaluations]
            checks["run_is_final_test_without_limit_or_pilot_prefix"] = (
                configuration["partition"]["partition"] == PARTITION
                and configuration["record_limit"] is None
                and not any(k.startswith("pilot") for k in configuration["partition"])
            )
            checks["run_bound_to_frozen_inputs"] = configuration[
                "final_test_binding"
            ] == ft.binding(authorization.inputs)
            checks["record_count_is_frozen_count"] = (
                len(evaluations) == len(records) == authorization.inputs.final_test["record_count"]
            )
            checks["ordinals_are_0_to_n_minus_1"] = [e.ordinal for e in evaluations] == list(
                range(len(records))
            )
            checks["question_ids_unique"] = len(set(ids)) == len(ids)
            checks["question_ids_in_manifest_order"] = ids == [r.question_id for r in records]
            checks["ordered_digest_matches_manifest"] = (
                tq.question_ids_sha256(ids) == entry["ordered_question_ids_sha256"]
            )
            checks["membership_digest_matches_manifest"] = (
                tq.question_ids_sha256(sorted(ids)) == entry["membership_sha256"]
            )
            checks["no_other_partition_records"] = all(
                e.partition == PARTITION for e in evaluations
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
            checks["every_evaluation_and_label_reproduces_from_its_stored_analysis"] = reproduce
            checks["labels_and_targets_follow_policy"] = labels
            checks["analysis_store_holds_exactly_these_analyses"] = store.count() == len(
                evaluations
            )
            current_cache = cache_digest(paths["cache"])["sha256"]
            checks["model_cache_unchanged"] = bool(sessions) and all(
                s["hf_cache_digest_before"] == s["hf_cache_digest_after"] == current_cache
                for s in sessions
            )
            checks["no_network_attempts"] = (
                bool(sessions)
                and all(s["network_attempts"] == 0 for s in sessions)
                and attempts[0] == 0
            )
        with _no_fitting():
            result, summary, outputs = build_outputs(paths, loaded, authorization, checked)
        checks["no_fitting_or_threshold_selection"] = True
        checks.update(_independent_checks(result, checked.artifacts))
        data = result.data
        checks["ambiguous_and_failed_records_have_no_binary_target"] = all(
            (r.target is None) == (r.label in (None, AMBIGUOUS)) for r in data.records
        )
        checks["not_assessed_exactly_for_failed_analyses"] = all(
            (state == "not_assessed") == (r.analysis_status != "complete")
            for r, state in zip(data.records, result.states, strict=True)
        )
        checks["failed_analyses_keep_stage_and_reason"] = all(
            bool(r.failed_stage and r.failure_reason_code)
            for r in data.records
            if r.analysis_status != "complete"
        )
        checks["frozen_ids_unchanged"] = (
            fp.plan_id() == fp.FROZEN_PLAN_ID == summary["identity"]["plan_id"]
            and cal.protocol_id() == cal.FROZEN_PROTOCOL_ID
            and ft.execution_id() == ft.FROZEN_EXECUTION_ID == summary["identity"]["execution_id"]
        )
        checks["artifact_hashes_in_report_match_binding"] = summary["identity"]["artifacts"] == {
            "combiners": ft.binding(authorization.inputs)["combiners"],
            "calibrators": ft.binding(authorization.inputs)["calibrators"],
            "state_policy": ft.binding(authorization.inputs)["state_policy"],
        }
        regenerated = True
        for relative, data_bytes in outputs.items():
            path = paths["root"] / relative
            regenerated &= path.is_file() and path.read_bytes() == data_bytes
        checks["summary_scores_report_and_figures_regenerate_byte_identically"] = regenerated
        record_access(paths, "verify", opened)
        allowed = ft.allowed_files(loaded.manifest)
        log = [json.loads(line) for line in paths["access_log"].read_text("utf-8").splitlines()]
        checks["access_log_holds_only_authorized_final_test_inputs"] = all(
            e["partition"] == PARTITION and set(e["files_opened"]) <= allowed for e in log
        )
    _print({"evaluation_run_id": run_id, "records": len(records), "checks": checks})
    return 0 if all(checks.values()) else 1


# --- command line ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_triviaqa_final_test.py",
        description=(
            "Preflight, run, report and verify the frozen TriviaQA final test (D42). Local "
            "files only; training, calibration, reserve and source test are never opened. "
            "The final test is opened only after every frozen input is checked, behind a "
            "network guard and an exclusive lock. Fits nothing and selects no threshold."
        ),
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "preflight", help="check inputs and environment; reads no final-test record"
    )
    commands.add_parser("run", help="analyze, label and checkpoint each final-test record")
    commands.add_parser("report", help="compute the frozen metrics; write summary, report, figures")
    commands.add_parser("verify", help="fresh-process checks of everything the report depends on")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "preflight": cmd_preflight,
        "run": cmd_run,
        "report": cmd_report,
        "verify": cmd_verify,
    }
    ft = _ft()
    try:
        return handlers[args.command](args)
    except (
        FinalTestRunError,
        ft.FinalTestError,
        pe.PartitionEvaluationError,
        tq.TriviaQAError,
    ) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
