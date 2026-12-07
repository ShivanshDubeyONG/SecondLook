"""Tests for secondlook.final_test and secondlook.final_test_report.

All content is SYNTHETIC: invented partitions from the synthetic Parquet fixtures, a fake
analyzer, and combiners, calibrators and a state policy fitted on invented data. No real
final-test record is read, and no number here is a result.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pytest

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import final_test as ft
from secondlook import final_test_plan as fp
from secondlook import final_test_report as ftr
from secondlook import partition_evaluation as pe
from secondlook import state_policy as sp
from secondlook.analysis import AnalysisConfig
from secondlook.datasets import partitions as pt
from secondlook.fingerprint import DeviceFingerprint
from secondlook.generation import EmptyAnswerError
from secondlook.nli import NLIScorer
from secondlook.partition_evaluation_storage import PartitionEvaluationStore
from secondlook.storage import AnalysisStore, StorageConfig
from test_analysis import (
    FINGERPRINT,
    METADATA,
    PairTokenizer,
    RecordingScorer,
    SameAnswerModel,
    build,
    make_primary,
    make_samples,
)
from test_calibration import CAL_RUN
from test_final_test_plan import synthetic_inputs
from test_partition_evaluation import synthetic_answer
from test_partitions import config as partition_config
from test_partitions import project
from triviaqa_fixtures import row

REPOSITORY = Path(__file__).resolve().parents[1]
N = 48  # SYNTHETIC final-test size: i % 4 -> correct, ambiguous, incorrect, cant_tell
RESAMPLES = 40
FROZEN_EXECUTION_ID = "a61df2c473c96d3724f0aa792eef807c44509877ea69c63bca80aa20f3bd5a83"


# --- synthetic environment ------------------------------------------------------------------


@functools.cache
def bundle() -> dict[str, Any]:
    """Combiners, calibrators and a policy fitted on INVENTED data, with their hashes."""
    return synthetic_inputs()


def synthetic_analyzer(answer: Callable[[str], str] = synthetic_answer) -> Any:
    """The fake analyzer of the partition-evaluation tests, with the frozen default config."""

    config = AnalysisConfig()
    metadata = dataclasses.replace(METADATA, device=config.primary.device)

    def primary(question: str) -> Any:
        text = answer(question)
        if not text:
            raise EmptyAnswerError("synthetic empty answer")
        return make_primary(question, text, config=config.primary, metadata=metadata)

    def samples(question: str) -> Any:
        text = answer(question) or "x"
        i = int(question.rsplit(" ", 1)[1].rstrip("?"))
        texts = (text,) * 5 if i % 2 == 0 else (text, "Kilo", "Lima", "Mike", "Nova")
        return make_samples(texts, question, metadata=metadata)

    scorer = RecordingScorer([])
    tokenizer = PairTokenizer()
    scorer.inner = NLIScorer(
        SameAnswerModel(tokenizer),
        tokenizer,
        config.nli,
        {"contradiction": 0, "entailment": 1, "neutral": 2},
    )
    fingerprint = dataclasses.replace(
        FINGERPRINT,
        cuda_runtime="12.0",
        devices=(DeviceFingerprint("cuda:0", "Synthetic GPU", "8.9"),),
    )
    analyzer, _, _ = build(
        primary=primary, samples=samples, scorer=scorer, config=config, fingerprint=fingerprint
    )
    return analyzer


def expectation_of(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text("utf-8"))
    entry = manifest["partitions"][pt.FINAL_TEST]
    return {
        "partition": pt.FINAL_TEST,
        "record_count": entry["count"],
        "source_split": entry["source_split"],
        "ordered_question_ids_sha256": entry["ordered_question_ids_sha256"],
        "membership_sha256": entry["membership_sha256"],
        "jsonl_sha256": entry["local_output"]["sha256"],
    }


def final_test_root(tmp_path: Path, n: int = N) -> tuple[Path, ft.FrozenInputs]:
    """A SYNTHETIC project with a final-test partition and the frozen-artifact files."""
    validation = [
        row(f"val_{i}", f"Synthetic validation question {i}?", [f"Answer {i}"]) for i in range(n)
    ]
    root = project(tmp_path / "root", validation=validation)
    pt.write_partition_outputs(
        pt.build_partitions(root, partition_config(expected_final_test_count=n))
    )
    b = bundle()
    for m in cb.METHODS:
        for directory, files in (
            (ft.COMBINER_DIR, "combiner_files"),
            (ft.CALIBRATOR_DIR, "calibrator_files"),
        ):
            path = root / directory / f"{m}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b[files][m])
    (root / ft.POLICY_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / ft.POLICY_FILE).write_bytes(b["policy_file"])
    inputs = ft.FrozenInputs(
        combiners=b["expected_combiners"],
        calibrators=b["expected_calibrators"],
        policy=b["expected_policy"],
        final_test=expectation_of(root),
        calibration_run_id=CAL_RUN,
    )
    return root, inputs


def final_name(root: Path) -> str:
    manifest = json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text("utf-8"))
    return str(manifest["partitions"][pt.FINAL_TEST]["local_output"]["relative_path"])


@pytest.fixture
def guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mark the guard installed without adding an irremovable audit hook to pytest."""
    monkeypatch.setitem(ft._GUARD, "installed", True)


def lock_for(root: Path) -> pe.RunLock:
    lock = pe.RunLock(root / ft.LOCK_FILE)
    lock.acquire({"command": "test"})
    return lock


def evaluations_for(
    root: Path, authorization: ft.FinalTestAuthorization
) -> tuple[list[pe.PartitionEvaluation], pe.LoadedPartition, str]:
    loaded = pe.load_partition_input(
        root, pt.FINAL_TEST, runner=pe.FINAL_TEST_RUNNER, authorization=authorization
    )
    run_id = "f" * 64
    with (
        AnalysisStore.open(StorageConfig(root / "scratch_analyses.duckdb")) as store,
        PartitionEvaluationStore.open(root / "scratch_evaluations.duckdb") as ledger,
    ):
        ledger.ensure_run(run_id, {"record_limit": None}, len(loaded.records))
        pe.run_partition(
            loaded.records, synthetic_analyzer(), store, ledger, run_id, progress=lambda _: None
        )
        evaluations = ledger.records(run_id)
    return evaluations, loaded, run_id


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One SYNTHETIC final-test evaluation shared by the read-only tests."""
    tmp = tmp_path_factory.mktemp("final")
    root, inputs = final_test_root(tmp)
    ft._GUARD["installed"] = True
    try:
        lock = lock_for(root)
        authorization, checked = ft.authorize(root, lock=lock, inputs=inputs)
        evaluations, loaded, run_id = evaluations_for(root, authorization)
        lock.release()
    finally:
        ft._GUARD["installed"] = False
    answer_types = {r.question_id: r.answer_type for r in loaded.records}
    data = ft.final_test_data(evaluations, run_id, inputs.final_test, answer_types)
    identity = ft.identity(authorization, run_id)
    result = ft.evaluate(data, checked.artifacts, identity, resamples=RESAMPLES)
    return {
        "root": root,
        "inputs": inputs,
        "artifacts": checked.artifacts,
        "evaluations": evaluations,
        "answer_types": answer_types,
        "run_id": run_id,
        "data": data,
        "identity": identity,
        "result": result,
        "summary": result.summary(),
    }


# --- frozen executor specification -----------------------------------------------------------


def test_executor_specification_is_frozen_and_linked() -> None:
    assert ft.check_execution() == ft.FROZEN_EXECUTION_ID == FROZEN_EXECUTION_ID
    definition = ft.execution_definition()
    assert definition["plan_id"] == fp.FROZEN_PLAN_ID
    assert definition["calibration_protocol_id"] == cal.FROZEN_PROTOCOL_ID
    assert definition["runner"] == pe.FINAL_TEST_RUNNER
    assert definition["record_limit"] is None
    assert definition["inputs"]["calibration_run_id"] == ft.CALIBRATION_RUN_ID
    assert definition["inputs"]["final_test"] == dict(fp.FINAL_TEST_EXPECTATION)
    assert set(definition["clarifications"]) == {
        "prevalence_and_diagnostic_intervals",
        "figures",
        "state_one_sided_bound_column",
    }
    binding = ft.binding()
    assert binding["execution_id"] == FROZEN_EXECUTION_ID
    assert binding["calibrators"] == {m: list(ft.FROZEN_CALIBRATORS[m]) for m in cb.METHODS}
    assert binding["combiners"] == {m: list(cal.FROZEN_COMBINERS[m]) for m in cb.METHODS}


def test_d41_hashes_are_the_recorded_ones() -> None:
    assert ft.CALIBRATION_RUN_ID.startswith("a9cda50b")
    assert ft.FROZEN_CALIBRATORS[cb.TOKEN] == (
        "18b2fef438f391fb764891115166068fd86777a8c4f62c918f6ac30a99e50fbc",
        "1ac94b7806dddffb0d0c667dc449916bfb8d800e4592b56ca8c2ed7b36f1ee8b",
    )
    assert ft.FROZEN_POLICY == (
        "872a061d182238c83304192aa0c83953936cf667682da8d8791810dfb6260af5",
        "f79802d125c551867e2b114e1755cd6045c74b5b5f5f96b5a1fee7ecd8912598",
    )


@pytest.mark.parametrize(
    "change",
    [
        ("EXECUTION_VERSION", "triviaqa_final_test_execution_v2"),
        ("RUNNER", "another_runner"),
        ("FROZEN_INPUTS", dataclasses.replace(ft.FROZEN_INPUTS, calibration_run_id="0" * 64)),
    ],
)
def test_any_executor_change_is_refused(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    monkeypatch.setattr(ft, change[0], change[1])
    with pytest.raises(ft.FinalTestError, match="executor specification"):
        ft.check_execution()


def test_changed_palette_or_figure_spec_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ft.DASHES, cb.TOKEN, "1 1")
    with pytest.raises(ft.FinalTestError, match="executor specification"):
        ft.check_execution()


def test_tracked_d39_d41_artifacts_pass_the_frozen_input_check() -> None:
    """Readiness on the real tracked artifacts only (aggregate JSON; no partition file)."""
    files = {
        kind: {m: (REPOSITORY / d / f"{m}.json").read_bytes() for m in cb.METHODS}
        for kind, d in (("combiners", ft.COMBINER_DIR), ("calibrators", ft.CALIBRATOR_DIR))
    }
    checked = fp.check_final_test_inputs(
        combiner_files=files["combiners"],
        calibrator_files=files["calibrators"],
        policy_file=(REPOSITORY / ft.POLICY_FILE).read_bytes(),
        expected_calibrators=ft.FROZEN_CALIBRATORS,
        expected_policy=ft.FROZEN_POLICY,
        plan=fp.FROZEN_PLAN_ID,
    )
    assert {c["calibration_run_id"] for c in checked["calibrators"].values()} == {
        ft.CALIBRATION_RUN_ID
    }
    assert checked["policy"]["artifact_sha256"] == ft.FROZEN_POLICY[0]


# --- authorization ----------------------------------------------------------------------------


def test_authorization_needs_the_guard_and_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, inputs = final_test_root(tmp_path)
    lock = lock_for(root)
    with pytest.raises(ft.FinalTestError, match="network guard"):
        ft.authorize(root, lock=lock, inputs=inputs)
    monkeypatch.setitem(ft._GUARD, "installed", True)
    other = pe.RunLock(root / "artifacts/other.lock")
    other.acquire({})
    with pytest.raises(ft.FinalTestError, match="lock"):
        ft.authorize(root, lock=other, inputs=inputs)
    lock.release()
    with pytest.raises(ft.FinalTestError, match="lock"):
        ft.authorize(root, lock=lock, inputs=inputs)
    lock = lock_for(root)
    authorization, checked = ft.authorize(root, lock=lock, inputs=inputs)
    assert set(checked.opened) == ft.allowed_files(checked.manifest) - {final_name(root)}
    assert final_name(root) not in checked.opened
    ft.check_authorization(authorization)
    lock.release()
    with pytest.raises(ft.FinalTestError, match="lock"):
        ft.check_authorization(authorization)


def test_check_inputs_never_opens_the_final_test_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, inputs = final_test_root(tmp_path)
    name = Path(final_name(root)).name
    original = Path.read_bytes

    def guarded(self: Path) -> bytes:
        if self.name == name:
            raise AssertionError("the final-test file was read")
        return original(self)

    original_open = Path.open

    def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == name:
            raise AssertionError("the final-test file was opened")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    monkeypatch.setattr(Path, "open", guarded_open)
    checked = ft.check_inputs(root, inputs)
    assert checked.file_metadata["size_matches_manifest"] is True
    assert set(checked.file_metadata) == {
        "partition",
        "present",
        "size_bytes",
        "size_matches_manifest",
        "mtime_ns",
    }


def _corrupt(root: Path, relative: PurePosixPath) -> None:
    path = root / relative
    path.write_bytes(path.read_bytes().replace(b"}\n", b',"x":1}\n'))


@pytest.mark.parametrize(
    "problem",
    [
        "combiner",
        "calibrator",
        "policy",
        "calibrator_hash",
        "policy_hash",
        "combiner_hash",
        "manifest_entry",
        "final_file_size",
        "calibration_run",
        "plan",
        "protocol",
        "packages",
    ],
)
def test_authorization_refuses_any_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: None, problem: str
) -> None:
    root, inputs = final_test_root(tmp_path)
    if problem == "combiner":
        _corrupt(root, ft.COMBINER_DIR / "combined.json")
    elif problem == "calibrator":
        _corrupt(root, ft.CALIBRATOR_DIR / "token_only.json")
    elif problem == "policy":
        _corrupt(root, ft.POLICY_FILE)
    elif problem == "calibrator_hash":
        inputs = dataclasses.replace(
            inputs, calibrators={**inputs.calibrators, cb.TOKEN: ("0" * 64, "0" * 64)}
        )
    elif problem == "policy_hash":
        inputs = dataclasses.replace(inputs, policy=("0" * 64, inputs.policy[1]))
    elif problem == "combiner_hash":
        inputs = dataclasses.replace(
            inputs, combiners={**inputs.combiners, cb.SINGLE: ("0" * 64, "0" * 64)}
        )
    elif problem == "manifest_entry":
        inputs = dataclasses.replace(
            inputs, final_test={**inputs.final_test, "membership_sha256": "0" * 64}
        )
    elif problem == "final_file_size":
        with (root / final_name(root)).open("ab") as stream:
            stream.write(b"\n")
    elif problem == "calibration_run":
        inputs = dataclasses.replace(inputs, calibration_run_id="0" * 64)
    elif problem == "plan":
        monkeypatch.setattr(fp, "PLAN_VERSION", "triviaqa_final_test_plan_v2")
    elif problem == "protocol":
        monkeypatch.setattr(cal, "MIN_SLOPE", 1e-3)
    elif problem == "packages":
        monkeypatch.setattr(
            cb, "REQUIRED_PACKAGE_VERSIONS", {**cb.REQUIRED_PACKAGE_VERSIONS, "numpy": "0.0.1"}
        )
    lock = lock_for(root)
    try:
        with pytest.raises(ft.FinalTestError):
            ft.authorize(root, lock=lock, inputs=inputs)
    finally:
        lock.release()


def test_the_real_final_test_entry_needs_the_frozen_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: None
) -> None:
    root, inputs = final_test_root(tmp_path)
    # Pretend the SYNTHETIC entry is the real one: then synthetic artifacts are refused.
    monkeypatch.setattr(fp, "FINAL_TEST_EXPECTATION", dict(inputs.final_test))
    monkeypatch.setattr(fp, "check_plan", lambda: fp.FROZEN_PLAN_ID)
    lock = lock_for(root)
    try:
        with pytest.raises(ft.FinalTestError, match="only with the frozen"):
            ft.authorize(root, lock=lock, inputs=inputs)
    finally:
        lock.release()


def test_a_conflicting_ledger_run_is_refused(tmp_path: Path, guard: None) -> None:
    root, inputs = final_test_root(tmp_path)
    (root / ft.EVALUATION_DB).parent.mkdir(parents=True, exist_ok=True)
    with PartitionEvaluationStore.open(root / ft.EVALUATION_DB) as ledger:
        ledger.ensure_run("r" * 64, {"partition": {"partition": pt.FINAL_TEST}}, N)
    lock = lock_for(root)
    try:
        with pytest.raises(ft.FinalTestError, match="conflicting run"):
            ft.authorize(root, lock=lock, inputs=inputs)
    finally:
        lock.release()


def test_forged_or_stale_authorizations_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: None
) -> None:
    root, inputs = final_test_root(tmp_path)
    lock = lock_for(root)
    authorization, _ = ft.authorize(root, lock=lock, inputs=inputs)
    forged = dataclasses.replace(authorization, token=object())
    other_pid = dataclasses.replace(authorization, pid=os.getpid() + 1)
    for bad in (forged, other_pid, None, "authorized"):
        with pytest.raises(ft.FinalTestError):
            ft.check_authorization(bad)
        with pytest.raises(pe.PartitionEvaluationError, match="authorization"):
            pe.load_partition_input(
                root, pt.FINAL_TEST, runner=pe.FINAL_TEST_RUNNER, authorization=bad
            )
    monkeypatch.setitem(ft._GUARD, "installed", False)
    with pytest.raises(ft.FinalTestError, match="network guard"):
        ft.check_authorization(authorization)
    monkeypatch.setitem(ft._GUARD, "installed", True)
    monkeypatch.setattr(fp, "PLAN_VERSION", "changed")
    with pytest.raises(ft.FinalTestError, match="frozen ID"):
        ft.check_authorization(authorization)
    monkeypatch.undo()
    monkeypatch.setitem(ft._GUARD, "installed", True)
    versions = {**authorization.package_versions, "numpy": "0.0.1"}
    with pytest.raises(ft.FinalTestError, match="package"):
        ft.check_authorization(dataclasses.replace(authorization, package_versions=versions))
    lock.release()


def test_loader_opens_the_final_test_only_with_runner_and_authorization(
    tmp_path: Path, guard: None
) -> None:
    root, inputs = final_test_root(tmp_path)
    lock = lock_for(root)
    authorization, _ = ft.authorize(root, lock=lock, inputs=inputs)
    for runner in (None, pe.CALIBRATION_RUNNER, "run_triviaqa_training"):
        opened: list[str] = []
        with pytest.raises(pe.PartitionEvaluationError, match="only by run_triviaqa_final_test"):
            pe.load_partition_input(
                root, pt.FINAL_TEST, runner=runner, authorization=authorization, opened=opened
            )
        assert opened == []
    for partition in (pt.RESERVE, "source_test"):
        with pytest.raises(pe.PartitionEvaluationError, match="may not be evaluated"):
            pe.load_partition_input(
                root, partition, runner=pe.FINAL_TEST_RUNNER, authorization=authorization
            )
    opened = []
    loaded = pe.load_partition_input(
        root,
        pt.FINAL_TEST,
        runner=pe.FINAL_TEST_RUNNER,
        authorization=authorization,
        opened=opened,
    )
    lock.release()
    assert len(loaded.records) == N
    assert {r.origin for r in loaded.records} == {pt.ORIGIN_SOURCE_ORDER}
    assert loaded.identity["partition"] == pt.FINAL_TEST
    assert not any(k.startswith("pilot") for k in loaded.identity)
    assert set(opened) == {pt.DEFAULT_PARTITION_MANIFEST.as_posix(), final_name(root)}


# --- ledger checks ----------------------------------------------------------------------------


def test_final_test_data_keeps_every_record(evaluated: dict[str, Any]) -> None:
    data = evaluated["data"]
    assert [r.ordinal for r in data.records] == list(range(N))
    labels = [r.label for r in data.records]
    assert labels == ["correct", "ambiguous", "incorrect", None] * (N // 4)
    assert data.determinate.size == N // 2
    for r in data.records:
        if r.label == "ambiguous" or r.label is None:
            assert r.target is None
        if r.analysis_status != "complete":
            assert r.failed_stage and r.failure_reason_code and r.values is None


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "reordered_ids", "run", "partition", "count"]
)
def test_final_test_data_refuses_a_wrong_ledger(evaluated: dict[str, Any], problem: str) -> None:
    evaluations = list(evaluated["evaluations"])
    expectation = dict(evaluated["inputs"].final_test)
    run_id = evaluated["run_id"]
    if problem == "missing":
        evaluations = evaluations[:-1]
        expectation["record_count"] = N - 1
    elif problem == "duplicate":
        evaluations[5] = evaluations[4]
    elif problem == "reordered_ids":
        a, b = evaluations[0], evaluations[4]
        evaluations[0] = dataclasses.replace(a, question_id=b.question_id)
        evaluations[4] = dataclasses.replace(b, question_id=a.question_id)
    elif problem == "run":
        run_id = "0" * 64
    elif problem == "partition":
        evaluations[0] = dataclasses.replace(evaluations[0], partition=pt.CALIBRATION)
    elif problem == "count":
        expectation["record_count"] = N + 1
    with pytest.raises(ft.FinalTestError):
        ft.final_test_data(evaluations, run_id, expectation, evaluated["answer_types"])


# --- evaluation -------------------------------------------------------------------------------


def test_probabilities_reproduce_from_the_calibrator_parameters(evaluated: dict[str, Any]) -> None:
    result = evaluated["result"]
    for m in cb.METHODS:
        calibrator = evaluated["artifacts"]["calibrators"][m]
        for z, p in zip(result.logits[m], result.probabilities[m], strict=True):
            expected = ft.math_probability(calibrator["slope"], calibrator["intercept"], float(z))
            assert math.isclose(float(p), expected, rel_tol=1e-12, abs_tol=1e-15)
        assert len(result.logits[m]) == evaluated["data"].complete.size


def test_incorrect_is_the_positive_class(evaluated: dict[str, Any]) -> None:
    population = evaluated["summary"]["population"]
    assert population["correct"] == population["incorrect"] == N // 4
    assert population["ambiguous"] == population["cant_tell"] == N // 4
    assert population["prevalence_incorrect"] == 0.5
    assert population["determinate"] == N // 2
    assert population["cant_tell_by_stage"]


def test_every_record_gets_exactly_one_state(evaluated: dict[str, Any]) -> None:
    result = evaluated["result"]
    assert len(result.states) == N
    for record, state in zip(evaluated["data"].records, result.states, strict=True):
        assert state in sp.STATES
        assert (state == sp.NOT_ASSESSED) == (record.analysis_status != "complete")
    table = result.state_table()
    assert sum(r["records"] for r in table) == N
    assert sum(r["determinate"] for r in table) == N // 2


def _with_thresholds(evaluated: dict[str, Any], low: float | None, high: float | None) -> Any:
    artifacts = dict(evaluated["artifacts"])
    policy = dict(artifacts["policy"])
    policy["consistent"] = {**policy["consistent"], "threshold_z": low}
    policy["high_risk"] = {**policy["high_risk"], "threshold_z": high}
    artifacts["policy"] = policy
    return ft.evaluate(evaluated["data"], artifacts, evaluated["identity"], resamples=RESAMPLES)


def test_states_at_exact_threshold_boundaries(evaluated: dict[str, Any]) -> None:
    data = evaluated["data"]
    z = evaluated["result"].logits[cb.TOKEN]
    position = {int(p): j for j, p in enumerate(data.complete)}
    agreeing = [i for i in position if data.records[i].dominant_cluster_share == 1.0]
    split = [i for i in position if data.records[i].dominant_cluster_share != 1.0]
    low_index, high_index = agreeing[0], split[0]
    low = float(z[position[low_index]])
    high = max(float(v) for v in z) + 1.0
    result = _with_thresholds(evaluated, low, high)
    assert result.states[low_index] == sp.CONSISTENT  # z == t_low, all samples agree
    exact_high = float(z[position[high_index]])
    if exact_high > low:
        result = _with_thresholds(evaluated, low, exact_high)
        assert result.states[high_index] == sp.HIGH_RISK  # z == t_high
    assert (
        sp.assign_state("complete", low, 0.8, consistent_threshold=low, high_risk_threshold=high)
        == sp.UNCERTAIN
    )
    assert (
        sp.assign_state(
            "complete",
            math.nextafter(low, math.inf),
            1.0,
            consistent_threshold=low,
            high_risk_threshold=high,
        )
        == sp.UNCERTAIN
    )
    assert (
        sp.assign_state(
            "complete",
            math.nextafter(high, -math.inf),
            0.2,
            consistent_threshold=low,
            high_risk_threshold=high,
        )
        == sp.UNCERTAIN
    )


def test_failed_promises_are_reported_and_change_no_threshold(evaluated: dict[str, Any]) -> None:
    z = evaluated["result"].logits[cb.TOKEN]
    low, high = float(np.max(z)) + 1.0, float(np.max(z)) + 2.0
    result = _with_thresholds(evaluated, low, high)
    checks = result.promise_checks()
    # Every agreeing record is "consistent", half of determinate ones are incorrect: not met.
    assert checks[sp.CONSISTENT]["status"] == "not met"
    assert checks[sp.HIGH_RISK]["status"] == "state empty"
    assert checks[sp.HIGH_RISK]["bound"] is None
    summary = result.summary()
    assert summary["states"]["consistent_threshold_z"] == low
    assert summary["states"]["high_risk_threshold_z"] == high
    empty = _with_thresholds(evaluated, None, None).promise_checks()
    assert {c["status"] for c in empty.values()} == {"state empty"}


def test_state_bound_column_follows_the_clarification(evaluated: dict[str, Any]) -> None:
    table = {r["risk_state"]: r for r in evaluated["result"].state_table()}
    assert table[sp.UNCERTAIN]["one_sided_bound"] is None
    assert table[sp.NOT_ASSESSED]["one_sided_bound"] is None
    for state, side in ((sp.CONSISTENT, "upper"), (sp.HIGH_RISK, "lower")):
        if table[state]["determinate"]:
            assert table[state]["one_sided_bound"]["side"] == side
    report = ftr.render_report(evaluated["summary"])
    assert report.count("n/a (no promise)") == 2


def test_extra_intervals_reuse_the_paired_bootstrap_resamples(evaluated: dict[str, Any]) -> None:
    data, result = evaluated["data"], evaluated["result"]
    y, ordinals = data.targets, data.ordinals
    rows = np.array([int(np.where(data.complete == p)[0][0]) for p in data.determinate])
    p = result.probabilities[cb.TOKEN][rows]
    reference = cal.bootstrap(
        y, {"x": p}, ordinals, resamples=RESAMPLES, seed_name=fp.BOOTSTRAP_SEED_NAME, pairs=()
    )["methods"]["x"]["metrics"]["auroc"]
    values = [
        cs.auroc(y[index], p[index])
        for index in ft.bootstrap_indices(y.size, RESAMPLES, fp.BOOTSTRAP_SEED_NAME)
    ]
    assert ft._interval(np.array(values)) == reference
    assert result.intervals["methods"][cb.TOKEN]["metrics"]["auroc"] == reference
    prevalences = [
        float(np.mean(y[i]))
        for i in ft.bootstrap_indices(y.size, RESAMPLES, fp.BOOTSTRAP_SEED_NAME)
    ]
    assert evaluated["summary"]["prevalence_interval"] == ft._interval(np.array(prevalences))
    assert result.intervals["seed_name"] == fp.BOOTSTRAP_SEED_NAME
    assert set(result.intervals["pairs"]) == {f"{a}-{b}" for a, b in cs.PAIRS}


def test_reliability_bins_and_selective_rows_are_the_frozen_ones(evaluated: dict[str, Any]) -> None:
    for m in cb.METHODS:
        metrics = evaluated["summary"]["methods"][m]
        for scheme in (cal.EQUAL_MASS, cal.EQUAL_WIDTH):
            rows = metrics[f"reliability_{scheme}"]
            assert [r["bin"] for r in rows] == list(range(cal.ECE_BINS))
            assert sum(r["n"] for r in rows) == N // 2
        assert [r["coverage"] for r in metrics["selective"]] == list(cal.SELECTIVE_COVERAGES)


def test_evaluation_fits_and_selects_nothing(
    evaluated: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("fitting or selection was called")

    for module, name in (
        (cal, "fit_platt"),
        (cal, "crossfit"),
        (cal, "run_calibration"),
        (cb, "fit_combiner"),
        (sp, "select_thresholds"),
    ):
        monkeypatch.setattr(module, name, refuse)
    again = ft.evaluate(
        evaluated["data"], evaluated["artifacts"], evaluated["identity"], resamples=RESAMPLES
    )
    assert again.summary() == evaluated["summary"]


def test_summary_is_aggregate_only(evaluated: dict[str, Any]) -> None:
    text = json.dumps(evaluated["summary"])
    for forbidden in ("val_", "Synthetic validation question", "Answer ", '"question_id"'):
        assert forbidden not in text
    rows = evaluated["result"].score_rows()
    assert len(rows) == N and rows[0]["question_id"] == "val_0"  # ignored output only


# --- report and figures ---------------------------------------------------------------------


def test_report_follows_the_frozen_layout(evaluated: dict[str, Any]) -> None:
    report = ftr.render_report(evaluated["summary"])
    headings = [line for line in report.splitlines() if line.startswith("## ")]
    assert headings == [
        f"## {i}. {entry['section']}" for i, entry in enumerate(fp.REPORT_LAYOUT, 1)
    ]
    for entry in fp.REPORT_LAYOUT:
        if "table" in entry:
            assert " | ".join(entry["table"]) in report, entry["section"]
    assert report.count("**token_only (deployment), equal_mass**") == 1
    assert "figures/final_test/reliability_equal_mass.svg" in report
    assert "figures/final_test/selective_risk.svg" in report
    assert "not a truth detector" in report
    assert "No out-of-distribution result exists yet" in report
    assert "Descriptive only" in report and "deployment method stays token-only" in report
    assert "Labels are automatic" in report
    assert report.endswith("\n") and not report.endswith("\n\n")


def test_report_and_figures_are_byte_deterministic(evaluated: dict[str, Any]) -> None:
    first = ftr.render_outputs(evaluated["summary"])
    reloaded = json.loads(json.dumps(evaluated["summary"], sort_keys=True))
    assert ftr.render_outputs(reloaded) == first
    assert set(first) == {ft.TRACKED_DOC, *ft.FIGURE_FILES}


def test_protected_text_never_reaches_tracked_outputs(evaluated: dict[str, Any]) -> None:
    for data in ftr.render_outputs(evaluated["summary"]).values():
        text = data.decode("utf-8")
        for forbidden in ("val_", "Synthetic validation question", "Answer 1", "question_id"):
            assert forbidden not in text
        lowered = text.lower()
        for claim in ("hallucination", "fact-check", "verified true", "alternative facts"):
            assert claim not in lowered


def test_figures_are_valid_accessible_svg(evaluated: dict[str, Any]) -> None:
    figures = ftr.render_figures(evaluated["summary"])
    namespace = "{http://www.w3.org/2000/svg}"
    for path, data in figures.items():
        assert path.suffix == ".svg"
        tree = ET.fromstring(data)
        assert tree.find(f"{namespace}title") is not None
        assert tree.find(f"{namespace}desc") is not None
        text = data.decode("utf-8")
        assert "prefers-color-scheme: dark" in text
        assert "NaN" not in text and "inf" not in text.replace("info", "")
    selective = ET.fromstring(figures[ft.FIGURE_FILES[2]])
    assert len(selective.findall(f"{namespace}polyline")) == len(cb.METHODS)
    reliability = figures[ft.FIGURE_FILES[0]].decode("utf-8")
    assert reliability.count("n per bin 0-9:") == len(cb.METHODS)


def test_nothing_but_the_final_test_runner_names_the_final_test_runner() -> None:
    allowed = {
        "src/secondlook/partition_evaluation.py",
        "src/secondlook/final_test.py",
        "experiments/run_triviaqa_final_test.py",
    }
    for folder in ("src", "experiments"):
        for path in (REPOSITORY / folder).rglob("*.py"):
            text = path.read_text("utf-8")
            relative = path.relative_to(REPOSITORY).as_posix()
            if "FINAL_TEST_RUNNER" in text or "authorization=" in text:
                assert relative in allowed, relative
