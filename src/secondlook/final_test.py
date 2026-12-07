"""Frozen TriviaQA final-test executor ``triviaqa_final_test_execution_v1`` (D42).

Implements ``triviaqa_final_test_plan_v1`` (``docs/FINAL_TEST_PLAN.md``) with the three
clarifications recorded in D42. The final test is evaluation only. Nothing here fits a
model, selects a threshold or changes a frozen artifact: raw logits come from the four D39
combiners, probabilities from the four D41 calibrators, and states from the D41 token-only
state policy.

What this module provides:

- **Authorization.** :func:`authorize` checks the plan, the calibration protocol, this
  executor specification, the D39 combiners, the D41 calibrators and state policy (content
  and file hashes and every link), the analysis package versions, the tracked manifest's
  final-test entry, the final-test file's size (metadata only: nothing is read), the
  lock, the network guard and the evaluation ledger (no conflicting run). Only an
  authorization from :func:`authorize` lets ``secondlook.partition_evaluation`` load the
  final-test partition, and only for ``run_triviaqa_final_test``. This guards against
  accidental use; it is not a security boundary.
- **Run identity.** The usual partition-evaluation run configuration plus a
  ``final_test_binding`` naming every frozen input (:func:`binding`).
- **Evaluation.** :func:`final_test_data` checks the complete ledger; :func:`evaluate`
  computes exactly the plan's metrics, intervals, states and promise checks.

Calibrated probabilities and states describe groups of answers. They do not show that an
individual answer is correct or wrong; agreement between samples is not correctness.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from secondlook import calibration as cal
from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook import final_test_plan as fp
from secondlook import partition_evaluation as pe
from secondlook import state_policy as sp
from secondlook.correctness import AMBIGUOUS, CORRECT, INCORRECT, POLICY_VERSION
from secondlook.datasets import partitions as pt
from secondlook.datasets.triviaqa import canonical_json, question_ids_sha256

if TYPE_CHECKING:
    from secondlook.partition_evaluation import PartitionEvaluation

__all__ = [
    "ACCESS_LOG",
    "ANALYSIS_DB",
    "AUDIT_QUEUE",
    "BLOCKED_EVENTS",
    "CALIBRATION_RUN_ID",
    "CALIBRATOR_DIR",
    "COMBINER_DIR",
    "EVALUATION_DB",
    "EXECUTION_VERSION",
    "FIGURE_DIR",
    "FIGURE_FILES",
    "FROZEN_CALIBRATORS",
    "FROZEN_EXECUTION_ID",
    "FROZEN_INPUTS",
    "FROZEN_POLICY",
    "LOCK_FILE",
    "OUTPUT_DIR",
    "POLICY_FILE",
    "SCORES",
    "SUMMARY",
    "TRACKED_DOC",
    "CheckedInputs",
    "FinalTestAuthorization",
    "FinalTestData",
    "FinalTestError",
    "FinalTestRecord",
    "FinalTestResult",
    "FrozenInputs",
    "allowed_files",
    "authorize",
    "binding",
    "bootstrap_indices",
    "check_authorization",
    "check_execution",
    "check_inputs",
    "evaluate",
    "execution_definition",
    "execution_id",
    "final_test_data",
    "identity",
    "install_network_guard",
    "network_guard_installed",
]

EXECUTION_VERSION: Final = "triviaqa_final_test_execution_v1"
RESULT_SCHEMA_VERSION: Final = "secondlook.final_test_result.v1"
RUNNER: Final = pe.FINAL_TEST_RUNNER

# D41: the calibration run and the frozen artifacts (content hash, SHA-256 of the file bytes).
CALIBRATION_RUN_ID: Final = "a9cda50bd6f32a52a3a8241d071aabc42545270c01b0ef88846e0387a89897a7"
FROZEN_CALIBRATORS: Final[Mapping[str, tuple[str, str]]] = {
    cb.SINGLE: (
        "e6fd2156dd1485a74cf84f9eadf455a247afc6756056784f707bd20738df9c08",
        "13342a1cd3b7f95bacae1e0c582aba72206fbb587a74d23a12357466b97457aa",
    ),
    cb.SEMANTIC: (
        "e93a605280d2aac361502dd789d057dea27d1e9b19aea1da033a2b0c531fe8b2",
        "0b0622b4d988c11c339c83b8ad099ba11b78469d0e01b50ffee47536a64d01bf",
    ),
    cb.TOKEN: (
        "18b2fef438f391fb764891115166068fd86777a8c4f62c918f6ac30a99e50fbc",
        "1ac94b7806dddffb0d0c667dc449916bfb8d800e4592b56ca8c2ed7b36f1ee8b",
    ),
    cb.COMBINED: (
        "564a9ce9c841c2a861002bb01ac48524b900f3ccae102415f32adac89f3c6cab",
        "521d3f786a68325afa574db49f7eb417832ddd57435743cd16adb8c71973e1fb",
    ),
}
FROZEN_POLICY: Final = (
    "872a061d182238c83304192aa0c83953936cf667682da8d8791810dfb6260af5",
    "f79802d125c551867e2b114e1755cd6045c74b5b5f5f96b5a1fee7ecd8912598",
)

# Fixed paths, relative to the project root. The runner has no option to change them.
COMBINER_DIR: Final = PurePosixPath("data/combiners/triviaqa_combiner_selection_v1")
CALIBRATOR_DIR: Final = PurePosixPath("data/calibrators/triviaqa_calibration_v1")
POLICY_FILE: Final = PurePosixPath("data/state_policies/triviaqa_state_policy_v1.json")
OUTPUT_DIR: Final = PurePosixPath("artifacts/final_test")  # git-ignored
STEM: Final = "triviaqa_final_test_v1"
ANALYSIS_DB: Final = OUTPUT_DIR / f"{STEM}_analyses.duckdb"
EVALUATION_DB: Final = OUTPUT_DIR / f"{STEM}_evaluations.duckdb"
LOCK_FILE: Final = OUTPUT_DIR / f"{STEM}.lock"
ACCESS_LOG: Final = OUTPUT_DIR / f"{STEM}_access_log.jsonl"
SUMMARY: Final = OUTPUT_DIR / f"{STEM}_summary.json"
SCORES: Final = OUTPUT_DIR / f"{STEM}_scores.jsonl"
AUDIT_QUEUE: Final = OUTPUT_DIR / f"{STEM}_audit_queue.jsonl"
TRACKED_DOC: Final = PurePosixPath("docs/FINAL_TEST_RESULTS.md")
FIGURE_DIR: Final = PurePosixPath("docs/figures/final_test")
FIGURE_FILES: Final = (
    FIGURE_DIR / "reliability_equal_mass.svg",
    FIGURE_DIR / "reliability_equal_width.svg",
    FIGURE_DIR / "selective_risk.svg",
)

# Same events as the training and calibration runners' guard.
BLOCKED_EVENTS: Final = frozenset(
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


class FinalTestError(ValueError):
    """A frozen input, an authorization or a final-test record check failed. Fails closed."""


# --- frozen inputs and executor specification -------------------------------------------------


@dataclass(frozen=True)
class FrozenInputs:
    """Everything the final test is bound to. Production uses :data:`FROZEN_INPUTS` only."""

    combiners: Mapping[str, tuple[str, str]]
    calibrators: Mapping[str, tuple[str, str]]
    policy: tuple[str, str]
    final_test: Mapping[str, Any]
    calibration_run_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "combiners": {m: list(self.combiners[m]) for m in cb.METHODS},
            "calibrators": {m: list(self.calibrators[m]) for m in cb.METHODS},
            "state_policy": list(self.policy),
            "final_test": dict(self.final_test),
            "calibration_run_id": self.calibration_run_id,
        }


FROZEN_INPUTS: Final = FrozenInputs(
    combiners=cal.FROZEN_COMBINERS,
    calibrators=FROZEN_CALIBRATORS,
    policy=FROZEN_POLICY,
    final_test=fp.FINAL_TEST_EXPECTATION,
    calibration_run_id=CALIBRATION_RUN_ID,
)

PALETTE: Final[Mapping[str, Mapping[str, str]]] = {
    # Categorical slots 1-4 of the reference palette, validated for adjacent-pair CVD
    # separation in both modes; light-mode contrast relief is direct labels plus tables.
    "light": {
        cb.SINGLE: "#257de0",
        cb.SEMANTIC: "#f47230",
        cb.TOKEN: "#00b894",
        cb.COMBINED: "#f2a600",
        "surface": "#ffffff",
        "text": "#191919",
        "text_secondary": "#666666",
        "grid": "#e5e5e5",
        "reference": "#9c9c9c",
    },
    "dark": {
        cb.SINGLE: "#338ced",
        cb.SEMANTIC: "#e76624",
        cb.TOKEN: "#00a888",
        cb.COMBINED: "#d28e05",
        "surface": "#191919",
        "text": "#efefef",
        "text_secondary": "#9c9c9c",
        "grid": "#383838",
        "reference": "#666666",
    },
}
DASHES: Final[Mapping[str, str]] = {
    cb.SINGLE: "6 3",
    cb.SEMANTIC: "2 3",
    cb.TOKEN: "none",
    cb.COMBINED: "10 3 2 3",
}


def execution_definition() -> dict[str, Any]:
    """Every executor choice not already frozen by the plan. Its hash is the execution ID."""
    return {
        "execution_version": EXECUTION_VERSION,
        "plan_id": fp.FROZEN_PLAN_ID,
        "calibration_protocol_id": cal.FROZEN_PROTOCOL_ID,
        "combiner_protocol_id": cs.FROZEN_PROTOCOL_ID,
        "runner": RUNNER,
        "inputs": FROZEN_INPUTS.to_dict(),
        "run_identity": (
            "partition_evaluation.run_config(final-test partition identity from the tracked "
            "manifest, full analysis configuration, execution fingerprint, frozen experiment "
            "configuration, record_limit None, final_test_binding); run ID = SHA-256 of its "
            "canonical JSON"
        ),
        "record_limit": None,
        "authorization": [
            "plan ID, calibration protocol ID and execution ID are the frozen ones",
            "D39 combiners, D41 calibrators and D41 state policy match content and file hashes "
            "and every link",
            "analysis package versions are the pinned ones",
            "the manifest's final-test entry equals the frozen expectation",
            "the final-test file is present with the manifest size (metadata only)",
            "the real final-test entry can be authorized only with the frozen inputs",
            "the evaluation ledger holds no run bound to anything else",
            "this process holds the final-test lock",
            "the network guard is installed",
        ],
        "outputs": {
            "ignored": [
                str(p) for p in (ANALYSIS_DB, EVALUATION_DB, LOCK_FILE, ACCESS_LOG, SUMMARY, SCORES)
            ]
            + [str(AUDIT_QUEUE)],
            "tracked": [str(TRACKED_DOC), *(str(p) for p in FIGURE_FILES)],
        },
        "processing": {
            "logits": "each D39 combiner's raw logit for every complete record",
            "probabilities": "each method's D41 calibrator applied to its own raw logit",
            "states": "D41 token-only policy thresholds via state_policy.assign_state",
            "failed_analyses": "not_assessed; no logit, probability or binary target",
            "fitting": "none",
            "threshold_selection": "none",
        },
        "clarifications": {
            "prevalence_and_diagnostic_intervals": (
                "incorrect prevalence and the diagnostic's AUROC and AUPRC get 95% percentile "
                "intervals from the same 2,000 resample index vectors as every method metric "
                "(PCG64 seeded from the plan's seed name; one integers(0, n, size=n) draw per "
                "replicate)"
            ),
            "figures": (
                "three hand-written deterministic SVG files under docs/figures/final_test/: one "
                "reliability diagram per binning scheme with four method panels and the bin "
                "counts, and one selective-risk-against-coverage figure with four lines"
            ),
            "state_one_sided_bound_column": (
                "consistent: one-sided upper bound; high_risk: one-sided lower bound; uncertain "
                "and not_assessed: n/a (no promise)"
            ),
        },
        "figures": {
            "format": "svg",
            "generator": "secondlook.final_test_report, no plotting dependency",
            "files": [str(p) for p in FIGURE_FILES],
            "palette": {mode: dict(values) for mode, values in PALETTE.items()},
            "dashes": dict(DASHES),
            "axes": "probability 0 to 1; risk 0 to 1; coverage 0 to 1",
        },
        "report": {
            "document": str(TRACKED_DOC),
            "layout": "final_test_plan.REPORT_LAYOUT, sections and columns in order",
            "renders_only_when": "every final-test ordinal has a committed evaluation",
        },
    }


def execution_id() -> str:
    return hashlib.sha256(canonical_json(execution_definition()).encode("utf-8")).hexdigest()


# Frozen by D42. Any change to the executor specification changes this value.
FROZEN_EXECUTION_ID: Final = "a61df2c473c96d3724f0aa792eef807c44509877ea69c63bca80aa20f3bd5a83"


def check_execution() -> str:
    current = execution_id()
    if current != FROZEN_EXECUTION_ID:
        raise FinalTestError("the executor specification differs from the frozen one")
    return current


def binding(inputs: FrozenInputs = FROZEN_INPUTS) -> dict[str, Any]:
    """The ``final_test_binding`` of the run configuration: every frozen input."""
    return {
        "execution_version": EXECUTION_VERSION,
        "execution_id": FROZEN_EXECUTION_ID,
        "plan_id": fp.FROZEN_PLAN_ID,
        "calibration_protocol_id": cal.FROZEN_PROTOCOL_ID,
        **inputs.to_dict(),
    }


# --- network guard --------------------------------------------------------------------------

_GUARD: dict[str, Any] = {"installed": False, "counter": None}


def install_network_guard(counter: list[int]) -> None:
    """Block and count every network attempt in this process. Audit hooks cannot be removed."""

    def hook(event: str, _args: tuple[Any, ...]) -> None:
        if event in BLOCKED_EVENTS:
            counter[0] += 1
            raise RuntimeError(f"network access blocked: {event}")

    sys.addaudithook(hook)
    _GUARD["installed"] = True
    _GUARD["counter"] = counter


def network_guard_installed() -> bool:
    return bool(_GUARD["installed"])


# --- authorization --------------------------------------------------------------------------

_TOKEN: Final = object()


@dataclass(frozen=True)
class FinalTestAuthorization:
    """Issued only by :func:`authorize`; checked again by the partition loader."""

    root: str
    plan_id: str
    protocol_id: str
    execution_id: str
    inputs: FrozenInputs
    package_versions: Mapping[str, str]
    lock_path: str
    pid: int
    token: object = field(repr=False, compare=False)


def _lock_pid(path: Path) -> object:
    try:
        return json.loads(path.read_text("utf-8")).get("pid")
    except (OSError, ValueError, AttributeError):
        return None


def _expected_entry_matches(entry: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return bool(
        entry.get("count") == expected["record_count"]
        and entry.get("source_split") == expected["source_split"]
        and entry.get("ordered_question_ids_sha256") == expected["ordered_question_ids_sha256"]
        and entry.get("membership_sha256") == expected["membership_sha256"]
        and entry.get("local_output", {}).get("sha256") == expected["jsonl_sha256"]
    )


@dataclass(frozen=True)
class CheckedInputs:
    """The result of :func:`check_inputs`: nothing here comes from a final-test record."""

    artifacts: Mapping[str, Any]
    manifest: Mapping[str, Any]
    file_metadata: Mapping[str, Any]
    package_versions: Mapping[str, str]
    opened: list[str]


def check_inputs(root: Path, inputs: FrozenInputs = FROZEN_INPUTS) -> CheckedInputs:
    """Every frozen-input check that needs no lock: IDs, package versions, the manifest's
    final-test entry, the final-test file size (metadata only), the four combiners, the four
    calibrators, the state policy and the ledger. Opens the manifest and the nine artifact
    files only; never the final-test JSONL."""
    root = root.resolve()
    opened: list[str] = []

    def read(relative: PurePosixPath) -> bytes:
        opened.append(relative.as_posix())
        return (root / relative).read_bytes()

    check_execution()
    try:
        fp.check_plan()
        cal.check_protocol()
        versions = cb.check_package_versions()
    except (fp.FinalTestPlanError, cal.CalibrationError, cb.CombinerError) as error:
        raise FinalTestError(str(error)) from error
    manifest = json.loads(read(PurePosixPath(pt.DEFAULT_PARTITION_MANIFEST.as_posix())))
    entry = manifest["partitions"][pt.FINAL_TEST]
    if not _expected_entry_matches(entry, inputs.final_test):
        raise FinalTestError("the manifest's final-test entry differs from the frozen one")
    if inputs != FROZEN_INPUTS and _expected_entry_matches(entry, fp.FINAL_TEST_EXPECTATION):
        raise FinalTestError(
            "the real final-test partition can be authorized only with the frozen D39/D41 inputs"
        )
    metadata = pe.protected_file_metadata(root, manifest, pt.FINAL_TEST)
    if not metadata["present"] or not metadata["size_matches_manifest"]:
        raise FinalTestError("the final-test file is missing or its size differs")
    combiner_files = {m: read(COMBINER_DIR / f"{m}.json") for m in cb.METHODS}
    calibrator_files = {m: read(CALIBRATOR_DIR / f"{m}.json") for m in cb.METHODS}
    policy_file = read(POLICY_FILE)
    try:
        artifacts = fp.check_final_test_inputs(
            combiner_files=combiner_files,
            calibrator_files=calibrator_files,
            policy_file=policy_file,
            expected_calibrators=inputs.calibrators,
            expected_policy=inputs.policy,
            plan=fp.FROZEN_PLAN_ID,
            expected_combiners=inputs.combiners,
        )
    except fp.FinalTestPlanError as error:
        raise FinalTestError(str(error)) from error
    if any(
        c["calibration_run_id"] != inputs.calibration_run_id
        for c in artifacts["calibrators"].values()
    ):
        raise FinalTestError("the calibrators come from a different calibration run")
    _check_no_conflicting_run(root / EVALUATION_DB, inputs)
    return CheckedInputs(artifacts, manifest, metadata, dict(versions), opened)


def authorize(
    root: Path, *, lock: pe.RunLock, inputs: FrozenInputs = FROZEN_INPUTS
) -> tuple[FinalTestAuthorization, CheckedInputs]:
    """:func:`check_inputs`, plus the network guard and the final-test lock held by this
    process. The authorization is what lets the partition loader open the final test."""
    root = root.resolve()
    if not network_guard_installed():
        raise FinalTestError("the network guard is not installed")
    if (
        not lock.held
        or lock.path.resolve() != (root / LOCK_FILE).resolve()
        or _lock_pid(lock.path) != os.getpid()
    ):
        raise FinalTestError("this process does not hold the final-test lock")
    checked = check_inputs(root, inputs)
    authorization = FinalTestAuthorization(
        root=str(root),
        plan_id=fp.FROZEN_PLAN_ID,
        protocol_id=cal.FROZEN_PROTOCOL_ID,
        execution_id=FROZEN_EXECUTION_ID,
        inputs=inputs,
        package_versions=dict(checked.package_versions),
        lock_path=str(lock.path.resolve()),
        pid=os.getpid(),
        token=_TOKEN,
    )
    return authorization, checked


def identity(authorization: FinalTestAuthorization, run_id: str) -> dict[str, Any]:
    """Section 1 of the report: IDs, partition digests, artifact hashes, package versions."""
    inputs = authorization.inputs
    expectation = inputs.final_test
    return {
        "plan_id": authorization.plan_id,
        "calibration_protocol_id": authorization.protocol_id,
        "combiner_protocol_id": cs.FROZEN_PROTOCOL_ID,
        "execution_id": authorization.execution_id,
        "evaluation_run_id": run_id,
        "calibration_run_id": inputs.calibration_run_id,
        "partition": {
            k: expectation[k]
            for k in (
                "record_count",
                "source_split",
                "ordered_question_ids_sha256",
                "membership_sha256",
                "jsonl_sha256",
            )
        },
        "artifacts": {
            "combiners": {m: list(inputs.combiners[m]) for m in cb.METHODS},
            "calibrators": {m: list(inputs.calibrators[m]) for m in cb.METHODS},
            "state_policy": list(inputs.policy),
        },
        "package_versions": dict(sorted(authorization.package_versions.items())),
        "correctness_policy_version": POLICY_VERSION,
    }


def allowed_files(manifest: Mapping[str, Any]) -> set[str]:
    """Every file a final-test command may open."""
    return {
        pt.DEFAULT_PARTITION_MANIFEST.as_posix(),
        manifest["partitions"][pt.FINAL_TEST]["local_output"]["relative_path"],
        *((COMBINER_DIR / f"{m}.json").as_posix() for m in cb.METHODS),
        *((CALIBRATOR_DIR / f"{m}.json").as_posix() for m in cb.METHODS),
        POLICY_FILE.as_posix(),
    }


def _check_no_conflicting_run(ledger_path: Path, inputs: FrozenInputs) -> None:
    if not ledger_path.exists():
        return
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    expected = binding(inputs)
    with PartitionEvaluationStore.open(ledger_path, read_only=True) as ledger:
        for run in ledger.run_ids():
            config = ledger.run_config(run) or {}
            if (
                config.get("partition", {}).get("partition") != pt.FINAL_TEST
                or config.get("record_limit") is not None
                or config.get("final_test_binding") != expected
            ):
                raise FinalTestError("the final-test ledger holds a conflicting run")


def check_authorization(authorization: object) -> None:
    """Raise unless ``authorization`` was issued by :func:`authorize` in this process and
    every condition it checked still holds."""
    if not isinstance(authorization, FinalTestAuthorization) or authorization.token is not _TOKEN:
        raise FinalTestError("no final-test authorization from secondlook.final_test.authorize")
    if authorization.pid != os.getpid():
        raise FinalTestError("the authorization was issued to another process")
    if not network_guard_installed():
        raise FinalTestError("the network guard is not installed")
    if _lock_pid(Path(authorization.lock_path)) != os.getpid():
        raise FinalTestError("this process no longer holds the final-test lock")
    if (
        authorization.plan_id != fp.FROZEN_PLAN_ID
        or authorization.protocol_id != cal.FROZEN_PROTOCOL_ID
        or authorization.execution_id != FROZEN_EXECUTION_ID
        or fp.plan_id() != fp.FROZEN_PLAN_ID
        or cal.protocol_id() != cal.FROZEN_PROTOCOL_ID
        or execution_id() != FROZEN_EXECUTION_ID
    ):
        raise FinalTestError("a frozen ID differs")
    if dict(authorization.package_versions) != dict(cb.REQUIRED_PACKAGE_VERSIONS):
        raise FinalTestError("package versions differ from the pinned ones")


# --- final-test records ---------------------------------------------------------------------


@dataclass(frozen=True)
class FinalTestRecord:
    """One final-test ledger record. Holds a question ID: ignored outputs only."""

    ordinal: int
    question_id: str
    analysis_status: str
    failed_stage: str | None
    failure_reason_code: str | None
    label: str | None
    target: int | None
    values: tuple[float, ...] | None  # cs.ALL_INPUTS order; complete records only
    diagnostic: float | None
    dominant_cluster_share: float | None
    primary_is_truncated: bool | None
    answer_type: str


@dataclass(frozen=True, eq=False)
class FinalTestData:
    run_id: str
    records: tuple[FinalTestRecord, ...]
    complete: NDArray[np.intp]
    determinate: NDArray[np.intp]

    @property
    def targets(self) -> NDArray[np.int64]:
        return np.array([self.records[i].target for i in self.determinate], dtype=np.int64)

    @property
    def ordinals(self) -> NDArray[np.int64]:
        return np.array([self.records[i].ordinal for i in self.determinate], dtype=np.int64)

    def matrix(self, positions: NDArray[np.intp], features: Sequence[str]) -> NDArray[np.float64]:
        columns = [cs.ALL_INPUTS.index(name) for name in features]
        rows = []
        for i in positions:
            values = self.records[i].values
            if values is None:
                raise FinalTestError("a record without features was asked for features")
            rows.append([values[c] for c in columns])
        return np.array(rows, dtype=np.float64).reshape(len(rows), len(columns))


def final_test_data(
    evaluations: Sequence[PartitionEvaluation],
    run_id: str,
    expectation: Mapping[str, Any],
    answer_types: Mapping[str, str | None],
) -> FinalTestData:
    """Check the whole final-test ledger and keep every record in ordinal order."""
    count = expectation["record_count"]
    if len(evaluations) != count:
        raise FinalTestError("the ledger does not hold every final-test record")
    ordered = sorted(evaluations, key=lambda e: e.ordinal)
    if [e.ordinal for e in ordered] != list(range(count)):
        raise FinalTestError("ledger ordinals are not 0..n-1")
    ids = [e.question_id for e in ordered]
    if len(set(ids)) != len(ids):
        raise FinalTestError("the ledger repeats a question ID")
    if (question_ids_sha256(ids), question_ids_sha256(sorted(ids))) != (
        expectation["ordered_question_ids_sha256"],
        expectation["membership_sha256"],
    ):
        raise FinalTestError("ledger question IDs differ from the final-test partition")
    if set(ids) != set(answer_types):
        raise FinalTestError("answer types do not cover exactly the final-test records")
    records = []
    for e in ordered:
        if e.partition != pt.FINAL_TEST:
            raise FinalTestError(f"a {e.partition!r} record is in the final-test ledger")
        if e.evaluation_run_id != run_id:
            raise FinalTestError("a ledger record belongs to a different run")
        if e.correctness_policy_version != POLICY_VERSION:
            raise FinalTestError("a ledger record used a different correctness policy")
        answer_type = str(answer_types[e.question_id])
        if e.analysis_status != "complete":
            if e.analysis_status != "cant_tell" or e.correctness_label is not None:
                raise FinalTestError("an incomplete record has a label or unknown status")
            if e.binary_target is not None or not e.failed_stage or not e.failure_reason_code:
                raise FinalTestError("a failed record must keep its stage and reason only")
            records.append(
                FinalTestRecord(
                    e.ordinal,
                    e.question_id,
                    e.analysis_status,
                    e.failed_stage,
                    e.failure_reason_code,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    answer_type,
                )
            )
            continue
        label = e.correctness_label
        if label not in (CORRECT, INCORRECT, AMBIGUOUS):
            raise FinalTestError("a complete record has no tri-state label")
        expected_target = {CORRECT: 0, INCORRECT: 1}.get(label)
        if e.binary_target != expected_target or type(e.binary_target) is not type(expected_target):
            raise FinalTestError("binary target does not follow the label")
        fields = e.field_map
        try:
            values = cs._input_values(fields)
            share = cs._number(fields, "dominant_cluster_share")
            diagnostic = cs._number(fields, cb.DIAGNOSTIC_INPUT)
        except cs.SelectionError as error:
            raise FinalTestError(f"record {e.ordinal}: {error}") from error
        truncated = fields["primary_is_truncated"]
        if type(truncated) is not bool:
            raise FinalTestError("primary_is_truncated must be a boolean")
        records.append(
            FinalTestRecord(
                e.ordinal,
                e.question_id,
                "complete",
                None,
                None,
                label,
                e.binary_target,
                values,
                diagnostic,
                share,
                truncated,
                answer_type,
            )
        )
    rows = tuple(records)
    complete = np.array(
        [i for i, r in enumerate(rows) if r.analysis_status == "complete"], dtype=np.intp
    )
    determinate = np.array([i for i, r in enumerate(rows) if r.target is not None], dtype=np.intp)
    if determinate.size == 0 or len({rows[i].target for i in determinate}) != 2:
        raise FinalTestError("binary metrics need both correct and incorrect records")
    return FinalTestData(run_id, rows, complete, determinate)


# --- evaluation -----------------------------------------------------------------------------


def bootstrap_indices(n: int, resamples: int, seed_name: str) -> Iterator[NDArray[np.int64]]:
    """The resample index vectors of :func:`secondlook.calibration.bootstrap`, in order."""
    rng = np.random.Generator(np.random.PCG64(cal.bootstrap_seed(seed_name)))
    for _ in range(resamples):
        yield rng.integers(0, n, size=n, dtype=np.int64)


def _interval(values: NDArray[np.float64]) -> list[float]:
    tail = (1.0 - cal.CI_LEVEL) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail], method="linear")
    return [float(low), float(high)]


def _extra_intervals(
    y: NDArray[np.int64], diagnostic: NDArray[np.float64], resamples: int, seed_name: str
) -> dict[str, list[float]]:
    """Prevalence and diagnostic AUROC / AUPRC on the same resamples (D42 clarification)."""
    prevalence = np.empty(resamples)
    auroc = np.empty(resamples)
    auprc = np.empty(resamples)
    for b, index in enumerate(bootstrap_indices(y.size, resamples, seed_name)):
        sample = y[index]
        if sample.min() == sample.max():
            raise FinalTestError("a bootstrap resample has only one class")
        prevalence[b] = float(np.mean(sample))
        auroc[b] = cs.auroc(sample, diagnostic[index])
        auprc[b] = cs.average_precision(sample, diagnostic[index])
    return {
        "prevalence_incorrect": _interval(prevalence),
        "diagnostic_auroc": _interval(auroc),
        "diagnostic_auprc": _interval(auprc),
    }


@dataclass(frozen=True, eq=False)
class FinalTestResult:
    data: FinalTestData
    identity: Mapping[str, Any]
    calibrators: Mapping[str, Mapping[str, Any]]
    policy: Mapping[str, Any]
    logits: Mapping[str, NDArray[np.float64]]  # data.complete order
    probabilities: Mapping[str, NDArray[np.float64]]  # data.complete order
    states: tuple[str, ...]  # data.records order
    metrics: Mapping[str, Mapping[str, Any]]
    diagnostic: Mapping[str, Any]
    intervals: Mapping[str, Any]
    extra_intervals: Mapping[str, list[float]]

    def state_table(self) -> list[dict[str, Any]]:
        """Per state: counts by label, observed determinate error, exact intervals, and the
        one-sided bound of the state's own promise (n/a for states without one)."""
        records = self.data.records
        labels = [r.label or "cant_tell" for r in records]
        n_determinate = int(self.data.determinate.size)
        rows = []
        for state in sp.STATES:
            members = [i for i, s in enumerate(self.states) if s == state]
            counts = Counter(labels[i] for i in members)
            determinate = counts[CORRECT] + counts[INCORRECT]
            row: dict[str, Any] = {
                "risk_state": state,
                "ui_label": sp.UI_LABELS[state],
                "records": len(members),
                "share_of_records": len(members) / len(records),
                "determinate": determinate,
                "share_of_determinate": determinate / n_determinate,
                "correct": counts[CORRECT],
                "incorrect": counts[INCORRECT],
                "ambiguous": counts[AMBIGUOUS],
                "cant_tell": counts["cant_tell"],
                "truncated_primary": sum(1 for i in members if records[i].primary_is_truncated),
                "observed_error": None,
                "clopper_pearson_95": None,
                "one_sided_bound": None,
            }
            if determinate:
                errors = counts[INCORRECT]
                tail = (1.0 - cal.CI_LEVEL) / 2.0
                row["observed_error"] = errors / determinate
                row["clopper_pearson_95"] = [
                    sp.clopper_pearson_lower(errors, determinate, tail),
                    sp.clopper_pearson_upper(errors, determinate, tail),
                ]
                if state == sp.CONSISTENT:
                    row["one_sided_bound"] = {
                        "side": "upper",
                        "value": sp.clopper_pearson_upper(errors, determinate),
                    }
                elif state == sp.HIGH_RISK:
                    row["one_sided_bound"] = {
                        "side": "lower",
                        "value": sp.clopper_pearson_lower(errors, determinate),
                    }
            rows.append(row)
        return rows

    def promise_checks(self) -> dict[str, dict[str, Any]]:
        """Each calibration promise, checked independently on the final test. A failed
        promise changes no threshold."""
        table = {row["risk_state"]: row for row in self.state_table()}
        checks = {}
        for state, target, side in (
            (sp.CONSISTENT, sp.CONSISTENT_MAX_ERROR_UPPER_BOUND, "upper"),
            (sp.HIGH_RISK, sp.HIGH_RISK_MIN_ERROR_LOWER_BOUND, "lower"),
        ):
            row = table[state]
            if row["determinate"] == 0:
                checks[state] = {
                    "target": target,
                    "side": side,
                    "bound": None,
                    "status": "state empty",
                }
                continue
            bound = row["one_sided_bound"]["value"]
            met = bound <= target if side == "upper" else bound >= target
            checks[state] = {
                "target": target,
                "side": side,
                "bound": bound,
                "status": "met" if met else "not met",
            }
        return checks

    def answer_type_table(self) -> list[dict[str, Any]]:
        groups: dict[str, Counter[str]] = {}
        for record, state in zip(self.data.records, self.states, strict=True):
            counter = groups.setdefault(record.answer_type, Counter())
            counter["records"] += 1
            counter[record.label or "cant_tell"] += 1
            counter[state] += 1
        return [
            {
                "answer_type": name,
                "records": c["records"],
                "correct": c[CORRECT],
                "ambiguous": c[AMBIGUOUS],
                "incorrect": c[INCORRECT],
                "cant_tell": c["cant_tell"],
                **{state: c[state] for state in sp.STATES},
            }
            for name, c in sorted(groups.items())
        ]

    def population(self) -> dict[str, Any]:
        records = self.data.records
        y = self.data.targets
        failed = [r for r in records if r.analysis_status != "complete"]
        labels = Counter(r.label or "cant_tell" for r in records)
        return {
            "records": len(records),
            "complete": int(self.data.complete.size),
            "correct": labels[CORRECT],
            "ambiguous": labels[AMBIGUOUS],
            "incorrect": labels[INCORRECT],
            "cant_tell": labels["cant_tell"],
            "determinate": int(y.size),
            "prevalence_incorrect": float(np.mean(y)),
            "cant_tell_by_stage": dict(
                sorted(Counter(str(r.failed_stage) for r in failed).items())
            ),
            "cant_tell_by_reason": dict(
                sorted(Counter(str(r.failure_reason_code) for r in failed).items())
            ),
            "truncated_primary_by_label": dict(
                sorted(Counter(r.label for r in records if r.primary_is_truncated).items())
            ),
        }

    def summary(self) -> dict[str, Any]:
        """Aggregates only: no question IDs, questions, aliases or answers."""
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "identity": dict(self.identity),
            "population": self.population(),
            "methods": {
                m: {
                    "calibrator": {
                        "slope": self.calibrators[m]["slope"],
                        "intercept": self.calibrators[m]["intercept"],
                        "artifact_sha256": self.calibrators[m]["artifact_sha256"],
                    },
                    **dict(self.metrics[m]),
                    "intervals": self.intervals["methods"][m],
                }
                for m in cb.METHODS
            },
            "primary_endpoint": {
                "method": cal.DEPLOYMENT_METHOD,
                "values": {
                    k: self.metrics[cal.DEPLOYMENT_METHOD]["values"][k]
                    for k in ("auroc", "ece_equal_mass", "brier", "log_loss")
                },
                "intervals": {
                    k: self.intervals["methods"][cal.DEPLOYMENT_METHOD]["metrics"][k]
                    for k in ("auroc", "ece_equal_mass", "brier", "log_loss")
                },
            },
            "prevalence_interval": self.extra_intervals["prevalence_incorrect"],
            "diagnostic_uncalibrated": {
                **dict(self.diagnostic),
                "auroc_interval": self.extra_intervals["diagnostic_auroc"],
                "auprc_interval": self.extra_intervals["diagnostic_auprc"],
            },
            "comparisons": {
                f"{a}-{b}": {
                    "point": {
                        k: self.metrics[a]["values"][k] - self.metrics[b]["values"][k]
                        for k in cal.METRIC_NAMES
                    },
                    "interval": self.intervals["pairs"][f"{a}-{b}"],
                }
                for a, b in cs.PAIRS
            },
            "states": {
                "method": cal.DEPLOYMENT_METHOD,
                "policy_artifact_sha256": self.policy["artifact_sha256"],
                "consistent_threshold_z": self.policy["consistent"]["threshold_z"],
                "high_risk_threshold_z": self.policy["high_risk"]["threshold_z"],
                "table": self.state_table(),
                "promise_checks": self.promise_checks(),
            },
            "answer_types": self.answer_type_table(),
            "bootstrap": {
                "resamples": self.intervals["resamples"],
                "seed_name": self.intervals["seed_name"],
            },
        }

    def score_rows(self) -> list[dict[str, Any]]:
        """Per-record rows with question IDs. Ignored outputs only."""
        complete = {int(p): j for j, p in enumerate(self.data.complete)}
        rows = []
        for i, record in enumerate(self.data.records):
            j = complete.get(i)
            rows.append(
                {
                    "ordinal": record.ordinal,
                    "question_id": record.question_id,
                    "analysis_status": record.analysis_status,
                    "failed_stage": record.failed_stage,
                    "failure_reason_code": record.failure_reason_code,
                    "correctness_label": record.label,
                    "binary_target": record.target,
                    "answer_type": record.answer_type,
                    "dominant_cluster_share": record.dominant_cluster_share,
                    "primary_is_truncated": record.primary_is_truncated,
                    "z": {m: None if j is None else float(self.logits[m][j]) for m in cb.METHODS},
                    "probability": {
                        m: None if j is None else float(self.probabilities[m][j])
                        for m in cb.METHODS
                    },
                    "risk_state": self.states[i],
                }
            )
        return rows


def evaluate(
    data: FinalTestData,
    artifacts: Mapping[str, Any],
    identity: Mapping[str, Any],
    *,
    resamples: int = cal.BOOTSTRAP_RESAMPLES,
    progress: Callable[[str], None] | None = None,
) -> FinalTestResult:
    """Apply the frozen artifacts and compute the plan's results. Fits and selects nothing."""
    say = progress or (lambda _message: None)
    combiners = artifacts["combiners"]
    calibrators = artifacts["calibrators"]
    policy = artifacts["policy"]
    logits = {
        m: cb.artifact_logit(
            combiners[m], data.matrix(data.complete, combiners[m]["feature_order"])
        )
        for m in cb.METHODS
    }
    probabilities = {
        m: cal.calibrator_probability(
            calibrators[m]["slope"], calibrators[m]["intercept"], logits[m]
        )
        for m in cb.METHODS
    }
    position = {int(p): j for j, p in enumerate(data.complete)}
    t_low = policy["consistent"]["threshold_z"]
    t_high = policy["high_risk"]["threshold_z"]
    states = tuple(
        sp.assign_state(
            record.analysis_status,
            None if i not in position else float(logits[cal.DEPLOYMENT_METHOD][position[i]]),
            record.dominant_cluster_share,
            consistent_threshold=t_low,
            high_risk_threshold=t_high,
        )
        for i, record in enumerate(data.records)
    )
    rows = np.array([position[int(p)] for p in data.determinate], dtype=np.intp)
    y, ordinals = data.targets, data.ordinals
    p_det = {m: probabilities[m][rows] for m in cb.METHODS}
    metrics = {}
    for m in cb.METHODS:
        say(f"metrics: {m}")
        p = p_det[m]
        metrics[m] = {
            "values": cal.metric_values(y, p, ordinals),
            "raw_score_auroc": cs.auroc(y, logits[m][rows]),
            "reliability_equal_mass": cal.reliability(y, p, ordinals, cal.EQUAL_MASS),
            "reliability_equal_width": cal.reliability(y, p, ordinals, cal.EQUAL_WIDTH),
            "selective": cal.selective_table(y, p, ordinals),
        }
    diagnostic_score = np.array(
        [1.0 - float(data.records[i].diagnostic) for i in data.determinate],
        dtype=np.float64,
    )
    diagnostic = {
        "score": "1 - minimum_selected_probability_diagnostic (uncalibrated)",
        "auroc": cs.auroc(y, diagnostic_score),
        "auprc": cs.average_precision(y, diagnostic_score),
    }
    say(f"paired bootstrap: {resamples} resamples")
    intervals = cal.bootstrap(
        y, p_det, ordinals, resamples=resamples, seed_name=fp.BOOTSTRAP_SEED_NAME, pairs=cs.PAIRS
    )
    extra = _extra_intervals(y, diagnostic_score, resamples, fp.BOOTSTRAP_SEED_NAME)
    return FinalTestResult(
        data=data,
        identity=identity,
        calibrators=calibrators,
        policy=policy,
        logits=logits,
        probabilities=probabilities,
        states=states,
        metrics=metrics,
        diagnostic=diagnostic,
        intervals=intervals,
        extra_intervals=extra,
    )


def math_probability(slope: float, intercept: float, z: float) -> float:
    """Independent scalar form of the calibrator, for verification."""
    t = slope * z + intercept
    return 1.0 / (1.0 + math.exp(-t)) if t >= 0 else math.exp(t) / (1.0 + math.exp(t))
