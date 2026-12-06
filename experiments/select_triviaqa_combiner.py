"""Training-only combiner selection, protocol ``triviaqa_combiner_selection_v1`` (D38).

Commands:
    preflight   check the pinned analysis packages, the frozen protocol ID, the tracked
                partition manifest's training entry and the completed training ledger;
                fits nothing
    run         nested cross-validated comparison of S1, semantic-only, token-only and
                combined; writes ignored per-record outputs under artifacts/combiner/ and
                the four tracked frozen-model artifacts under data/combiners/
    verify      recompute everything in a fresh process and require byte-identical outputs

Only the completed training-partition evaluation ledger is read. No partition JSONL file is
opened, and calibration, final test, reserve and source test cannot be selected: there is no
option for them. No Platt scaling or state threshold is fitted. Out-of-fold probabilities
are uncalibrated development values, not calibrated correctness probabilities.

``--help`` imports no scikit-learn, torch, transformers or DuckDB.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from run_triviaqa_training import install_network_guard  # noqa: E402

if TYPE_CHECKING:
    from secondlook import combiner_selection as cs_module

EVALUATION_DB = PurePosixPath("artifacts/evaluation/triviaqa_training_v1_evaluations.duckdb")
PARTITION_MANIFEST = PurePosixPath("data/manifests/triviaqa_partitions_v1.json")
OUTPUT_DIR = PurePosixPath("artifacts/combiner")
STEM = "triviaqa_combiner_selection_v1"
SUMMARY = OUTPUT_DIR / f"{STEM}_summary.json"
OUT_OF_FOLD = OUTPUT_DIR / f"{STEM}_oof.jsonl"
ARTIFACT_DIR = PurePosixPath("data/combiners/triviaqa_combiner_selection_v1")

# Tests substitute a synthetic expectation; ``None`` means the frozen training expectation.
EXPECTATION: Any = None


class CombinerSelectionError(Exception):
    """A preflight, run or verification check failed."""


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False), flush=True)


def _expectation() -> cs_module.TrainingExpectation:
    from secondlook import combiner_selection as cs

    return EXPECTATION if EXPECTATION is not None else cs.TRAINING_EXPECTATION


def load_training_data(root: Path) -> cs_module.TrainingData:
    """The tracked manifest's training entry and the completed training ledger; nothing else."""
    from secondlook import combiner_selection as cs
    from secondlook.datasets import partitions as pt
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    cs.require_training_partition(pt.TRAINING)
    expectation = _expectation()
    manifest = json.loads((root / PARTITION_MANIFEST).read_text("utf-8"))
    cs.training_manifest_entry(manifest, expectation)
    ledger_path = root / EVALUATION_DB
    if not ledger_path.is_file():
        raise CombinerSelectionError("the training evaluation ledger does not exist")
    with PartitionEvaluationStore.open(ledger_path, read_only=True) as ledger:
        run_id = expectation.run_id
        cs.check_training_run(ledger.run_config(run_id), ledger.run_status(run_id), expectation)
        evaluations = ledger.records(run_id)
    return cs.eligible_training_data(evaluations, expectation)


def render_outputs(result: cs_module.SelectionResult) -> dict[PurePosixPath, bytes]:
    from secondlook import combiner as cb
    from secondlook.datasets.triviaqa import canonical_json

    summary = json.dumps(
        result.summary(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    outputs = {
        SUMMARY: (summary + "\n").encode("utf-8"),
        OUT_OF_FOLD: "".join(canonical_json(row) + "\n" for row in result.oof_rows()).encode(
            "utf-8"
        ),
    }
    for method in cb.METHODS:
        outputs[ARTIFACT_DIR / f"{method}.json"] = cb.artifact_bytes(result.artifacts[method])
    return outputs


def check_no_protected_text(
    outputs: Mapping[PurePosixPath, bytes], question_ids: Sequence[str], root: Path
) -> None:
    """The summary and the tracked artifacts hold aggregates and parameters only."""
    for path, data in outputs.items():
        if path == OUT_OF_FOLD:
            continue  # ignored per-record file: question IDs are expected there
        text = data.decode("utf-8")
        if str(root) in text or str(root).replace("\\", "/") in text:
            raise CombinerSelectionError(f"{path} contains a local path")
        if any(question_id in text for question_id in question_ids):
            raise CombinerSelectionError(f"{path} contains a question ID")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _compute(root: Path, progress: Callable[[str], None]) -> tuple[Any, dict[PurePosixPath, bytes]]:
    from secondlook import combiner as cb
    from secondlook import combiner_selection as cs

    cb.check_package_versions()
    protocol = cs.check_protocol()
    data = load_training_data(root)
    result = cs.run_selection(data, protocol=protocol, progress=progress)
    outputs = render_outputs(result)
    check_no_protected_text(outputs, data.question_ids, root)
    return result, outputs


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def cmd_preflight(args: argparse.Namespace) -> int:
    from secondlook import combiner as cb
    from secondlook import combiner_selection as cs

    root: Path = args.root.resolve()
    versions = cb.check_package_versions()
    protocol = cs.check_protocol()
    data = load_training_data(root)
    _print(
        {
            "protocol_id": protocol,
            "package_versions": versions,
            "training_run_id": data.run_id,
            "label_counts": dict(data.label_counts),
            "eligible": int(data.targets.size),
            "eligible_data_digest": data.eligible_digest,
            "outputs_present": {
                str(path): (root / path).exists()
                for path in (
                    SUMMARY,
                    OUT_OF_FOLD,
                    *(ARTIFACT_DIR / f"{m}.json" for m in cb.METHODS),
                )
            },
        }
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    result, outputs = _compute(root, _progress)
    conflicts = [
        str(path)
        for path, data in outputs.items()
        if (root / path).exists() and (root / path).read_bytes() != data
    ]
    if conflicts:
        raise CombinerSelectionError(f"refusing to replace different existing outputs: {conflicts}")
    for path, data in outputs.items():
        if not (root / path).exists():
            _atomic_write(root / path, data)
    _print(
        {
            "protocol_id": result.protocol_id,
            "selected_method": result.selected_method,
            "outputs": sorted(str(path) for path in outputs),
        }
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from secondlook import combiner as cb

    root: Path = args.root.resolve()
    result, outputs = _compute(root, _progress)
    checks: dict[str, bool] = {}
    for path, data in outputs.items():
        target = root / path
        checks[f"{path} regenerates identically"] = target.is_file() and target.read_bytes() == data
    for method in cb.METHODS:
        target = root / ARTIFACT_DIR / f"{method}.json"
        try:
            cb.load_artifact(target.read_bytes(), expected_protocol_id=result.protocol_id)
            checks[f"{method} artifact is valid"] = True
        except (OSError, cb.CombinerError):
            checks[f"{method} artifact is valid"] = False
    _print({"protocol_id": result.protocol_id, "checks": checks})
    return 0 if all(checks.values()) else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="select_triviaqa_combiner.py",
        description=(
            "Training-only combiner selection (triviaqa_combiner_selection_v1). Reads only the "
            "completed training evaluation ledger and the tracked partition manifest; "
            "calibration, final test, reserve and source test are never opened."
        ),
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="check packages, protocol and training inputs; no fit")
    commands.add_parser("run", help="run the frozen selection protocol on the training ledger")
    commands.add_parser("verify", help="recompute and require byte-identical outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "preflight": cmd_preflight,
        "run": cmd_run,
        "verify": cmd_verify,
    }
    install_network_guard([0])
    from secondlook import combiner as cb
    from secondlook import combiner_selection as cs
    from secondlook.partition_evaluation import PartitionEvaluationError

    try:
        return handlers[args.command](args)
    except (
        CombinerSelectionError,
        cs.SelectionError,
        cb.CombinerError,
        PartitionEvaluationError,
        OSError,
        KeyError,
        json.JSONDecodeError,
    ) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
