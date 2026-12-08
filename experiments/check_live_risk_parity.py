"""Live-risk parity check against the frozen calibration outputs (``docs/DECISIONS.md`` D44).

Recomputes the application-time token-only risk (``secondlook.live_risk``) for every stored
calibration-partition analysis and requires it to reproduce the frozen calibration run's
token-only raw logit, calibrated probability, answer state and dominant cluster share.

Reads only already computed, git-ignored calibration outputs, read-only:

- ``artifacts/evaluation/triviaqa_calibration_v1_analyses.duckdb`` (stored analyses),
- ``artifacts/evaluation/triviaqa_calibration_v1_evaluations.duckdb`` (ordinal → analysis ID),
- ``artifacts/calibration/triviaqa_calibration_v1_scores.jsonl`` (frozen z, probability, state),

plus the three tracked frozen artifacts. It fits nothing, selects nothing, writes nothing and
loads no model. Labels in those files are never read. Opening anything under
``data/processed``, ``data/raw`` or ``artifacts/final_test`` is refused, so the final-test
question file cannot be opened. Every input file is hashed before and after the check.

Prints aggregate counts only (no question, question ID or answer). Exit status 0 means parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ANALYSIS_DB = PurePosixPath("artifacts/evaluation/triviaqa_calibration_v1_analyses.duckdb")
EVALUATION_DB = PurePosixPath("artifacts/evaluation/triviaqa_calibration_v1_evaluations.duckdb")
SCORES = PurePosixPath("artifacts/calibration/triviaqa_calibration_v1_scores.jsonl")
FORBIDDEN = (
    PurePosixPath("data/processed"),
    PurePosixPath("data/raw"),
    PurePosixPath("artifacts/final_test"),
)
SCORE_KEYS = (
    "ordinal",
    "question_id",
    "analysis_status",
    "z",
    "final_probability",
    "risk_state",
    "dominant_cluster_share",
)
Z_RELATIVE_TOLERANCE = 1e-12
PROBABILITY_TOLERANCE = 1e-12


class ParityError(RuntimeError):
    pass


def install_open_guard(root: Path) -> None:
    """Refuse any Python-level open of a forbidden directory and any network call."""
    forbidden = [str((root / f).resolve()).lower() for f in FORBIDDEN]

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args and isinstance(args[0], str | bytes | Path):
            raw = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
            try:
                resolved = str(Path(raw).resolve()).lower()
            except OSError:
                return
            if any(
                resolved == f or resolved.startswith(f + "\\") or resolved.startswith(f + "/")
                for f in forbidden
            ):
                raise PermissionError("opening this path is refused by the parity check")
        elif event.startswith(("socket.", "urllib.", "http.client.")):
            raise PermissionError(f"network access refused by the parity check: {event}")

    sys.addaudithook(hook)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_scores(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for line in path.read_bytes().decode("utf-8").splitlines():
        full = json.loads(line)
        row = {key: full[key] for key in SCORE_KEYS}  # labels are never kept
        if row["ordinal"] in rows:
            raise ParityError("duplicate ordinal in the stored scores")
        rows[row["ordinal"]] = row
    return rows


def close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


def run(root: Path) -> dict[str, Any]:
    from secondlook import live_risk as lr
    from secondlook.final_test import CALIBRATION_RUN_ID
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore
    from secondlook.storage import AnalysisStore, StorageConfig

    inputs = {
        "analysis_db": root / ANALYSIS_DB,
        "evaluation_db": root / EVALUATION_DB,
        "scores": root / SCORES,
        "combiner": root / lr.COMBINER_FILE,
        "calibrator": root / lr.CALIBRATOR_FILE,
        "state_policy": root / lr.POLICY_FILE,
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise ParityError(f"missing input: {name}")
    before = {name: sha256_file(path) for name, path in inputs.items()}

    artifacts = lr.load_risk_artifacts(root)
    scores = read_scores(inputs["scores"])

    with PartitionEvaluationStore.open(inputs["evaluation_db"], read_only=True) as ledger:
        records = [
            (r.ordinal, r.question_id, r.analysis_id, r.analysis_status)
            for r in ledger.records(CALIBRATION_RUN_ID)
        ]
    if sorted(o for o, *_ in records) != sorted(scores):
        raise ParityError("the ledger and the stored scores cover different ordinals")

    states: Counter[tuple[str, str]] = Counter()
    statuses: Counter[str] = Counter()
    checks = Counter[str]()
    max_dz = max_dp = 0.0
    store = AnalysisStore.open(StorageConfig(database_path=inputs["analysis_db"], read_only=True))
    try:
        for ordinal, question_id, analysis_id, status in sorted(records):
            row = scores[ordinal]
            if row["question_id"] != question_id or row["analysis_status"] != status:
                raise ParityError("the ledger and the stored scores disagree on a record")
            stored = store.get(analysis_id)
            if stored is None:
                raise ParityError("a ledger record has no stored analysis")
            result: Mapping[str, Any] = stored.result
            statuses[result["status"]] += 1
            live = lr.score_analysis(artifacts, result)
            if live is None:
                live_state = "not_assessed"
                checks["z_match"] += row["z"] is None or row["z"].get(lr.METHOD) is None
            else:
                live_state = live.risk_state
                z = row["z"][lr.METHOD]
                p = row["final_probability"][lr.METHOD]
                dz, dp = abs(live.z - z), abs(live.probability - p)
                max_dz, max_dp = max(max_dz, dz), max(max_dp, dp)
                checks["z_exact"] += live.z == z
                checks["probability_exact"] += live.probability == p
                checks["z_match"] += close(live.z, z, Z_RELATIVE_TOLERANCE * max(1.0, abs(z)))
                checks["probability_match"] += close(live.probability, p, PROBABILITY_TOLERANCE)
                share = row["dominant_cluster_share"]
                checks["share_match"] += live.dominant_cluster_share == share
            states[(row["risk_state"], live_state)] += 1
            checks["state_match"] += live_state == row["risk_state"]
    finally:
        store.close()

    after = {name: sha256_file(path) for name, path in inputs.items()}
    n = len(records)
    complete = statuses.get("complete", 0)
    summary = {
        "records": n,
        "analysis_status": dict(sorted(statuses.items())),
        "state_match": checks["state_match"],
        "z_within_tolerance": checks["z_match"],
        "z_bit_identical": checks["z_exact"],
        "z_max_abs_difference": max_dz,
        "probability_within_tolerance": checks["probability_match"],
        "probability_bit_identical": checks["probability_exact"],
        "probability_max_abs_difference": max_dp,
        "dominant_cluster_share_match": checks["share_match"],
        "states_stored_vs_live": {f"{a} -> {b}": c for (a, b), c in sorted(states.items())},
        "inputs_unchanged": before == after,
        "artifact_identity": artifacts.identity(),
    }
    summary["parity"] = bool(
        n > 0
        and checks["state_match"] == n
        and checks["z_match"] == n
        and checks["probability_match"] == complete
        and checks["share_match"] == complete
        and math.isfinite(max_dz)
        and before == after
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    install_open_guard(root)
    summary = run(root)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("parity: " + ("OK" if summary["parity"] else "FAILED"))
    return 0 if summary["parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
