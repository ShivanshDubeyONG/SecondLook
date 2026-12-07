"""Calibration-partition Platt scaling and state thresholds, protocol ``triviaqa_calibration_v1``.

Commands:
    preflight   check the pinned analysis packages, the frozen protocol ID, the four D39
                combiner files, the tracked manifest's calibration entry and the completed
                calibration ledger; fits nothing
    run         cross-fitted Platt diagnostics for S1, semantic-only, token-only and
                combined, the paired bootstrap, the final calibrators and the token-only
                state thresholds; writes ignored per-record outputs under
                artifacts/calibration/, the four tracked calibrators under data/calibrators/
                and the tracked state policy under data/state_policies/
    report      render the aggregate-only docs/CALIBRATION_RESULTS.md from the stored
                summary and frozen artifacts (``--write-doc`` writes it); fits nothing
    verify      recompute everything in a fresh process and require byte-identical outputs

Only the completed calibration-partition evaluation ledger, the tracked partition manifest
and the four frozen combiner files are read. No partition JSONL file is opened, and
training, final test, reserve and source test cannot be selected: there is no option for
them. Existing different outputs are never replaced.

Calibrated probabilities describe how often answers like these were labelled incorrect on
the calibration partition. They are not a truth signal; consistent answers can be wrong.

``--help`` imports no scikit-learn, torch, transformers or DuckDB.
"""

from __future__ import annotations

import argparse
import hashlib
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
    from secondlook import calibration as cal_module

EVALUATION_DB = PurePosixPath("artifacts/evaluation/triviaqa_calibration_v1_evaluations.duckdb")
PARTITION_MANIFEST = PurePosixPath("data/manifests/triviaqa_partitions_v1.json")
COMBINER_DIR = PurePosixPath("data/combiners/triviaqa_combiner_selection_v1")
OUTPUT_DIR = PurePosixPath("artifacts/calibration")
STEM = "triviaqa_calibration_v1"
SUMMARY = OUTPUT_DIR / f"{STEM}_summary.json"
SCORES = OUTPUT_DIR / f"{STEM}_scores.jsonl"
CALIBRATOR_DIR = PurePosixPath("data/calibrators/triviaqa_calibration_v1")
POLICY_FILE = PurePosixPath("data/state_policies/triviaqa_state_policy_v1.json")
TRACKED_DOC = PurePosixPath("docs/CALIBRATION_RESULTS.md")

# Test seams. ``None`` means the frozen values: the manifest's calibration identity, the D39
# combiner hashes and the protocol's 2,000 bootstrap resamples.
EXPECTATION: Any = None
COMBINER_HASHES: Any = None
RESAMPLES: Any = None


class CalibrateError(Exception):
    """A preflight, run or verification check failed."""


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False), flush=True)


def _expectation() -> cal_module.CalibrationExpectation:
    from secondlook import calibration as cal

    return EXPECTATION if EXPECTATION is not None else cal.CALIBRATION_EXPECTATION


def _combiner_hashes() -> Mapping[str, tuple[str, str]]:
    from secondlook import calibration as cal

    return COMBINER_HASHES if COMBINER_HASHES is not None else cal.FROZEN_COMBINERS


def _resamples() -> int:
    from secondlook import calibration as cal

    return int(RESAMPLES) if RESAMPLES is not None else cal.BOOTSTRAP_RESAMPLES


def load_combiners(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    from secondlook import calibration as cal
    from secondlook import combiner as cb

    files = {m: (root / COMBINER_DIR / f"{m}.json").read_bytes() for m in cb.METHODS}
    artifacts = cal.check_combiners(files, _combiner_hashes())
    return artifacts, {m: hashlib.sha256(files[m]).hexdigest() for m in cb.METHODS}


def load_calibration_data(root: Path) -> cal_module.CalibrationData:
    """The tracked manifest's calibration entry and the completed ledger; nothing else."""
    from secondlook import calibration as cal
    from secondlook.partition_evaluation_storage import PartitionEvaluationStore

    expectation = _expectation()
    manifest = json.loads((root / PARTITION_MANIFEST).read_text("utf-8"))
    cal.check_calibration_manifest(manifest, expectation)
    ledger_path = root / EVALUATION_DB
    if not ledger_path.is_file():
        raise CalibrateError("the calibration evaluation ledger does not exist")
    with PartitionEvaluationStore.open(ledger_path, read_only=True) as ledger:
        runs = [
            r for r in ledger.run_ids() if (ledger.run_config(r) or {}).get("record_limit") is None
        ]
        if len(runs) != 1:
            raise CalibrateError(f"expected exactly one full calibration run, found {len(runs)}")
        run_id = runs[0]
        cal.check_calibration_run(ledger.run_config(run_id), ledger.run_status(run_id), expectation)
        evaluations = ledger.records(run_id)
    return cal.calibration_data(evaluations, run_id, expectation)


def render_outputs(result: cal_module.CalibrationResult) -> dict[PurePosixPath, bytes]:
    from secondlook import calibration as cal
    from secondlook import state_policy as sp
    from secondlook.datasets.triviaqa import canonical_json

    summary = json.dumps(
        result.summary(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    outputs = {
        SUMMARY: (summary + "\n").encode("utf-8"),
        SCORES: "".join(canonical_json(row) + "\n" for row in result.score_rows()).encode("utf-8"),
        POLICY_FILE: sp.policy_artifact_bytes(result.policy),
    }
    for method in cal.CALIBRATED_METHODS:
        outputs[CALIBRATOR_DIR / f"{method}.json"] = cal.calibrator_artifact_bytes(
            result.calibrators[method], frozen_combiners=_combiner_hashes()
        )
    return outputs


def check_no_protected_text(
    outputs: Mapping[PurePosixPath, bytes], question_ids: Sequence[str], root: Path
) -> None:
    """The summary, the tracked artifacts and the report hold aggregates and parameters only."""
    for path, data in outputs.items():
        if path == SCORES:
            continue  # ignored per-record file: question IDs are expected there
        text = data.decode("utf-8")
        if str(root) in text or str(root).replace("\\", "/") in text:
            raise CalibrateError(f"{path} contains a local path")
        if any(question_id in text for question_id in question_ids):
            raise CalibrateError(f"{path} contains a question ID")


def _compute(root: Path, progress: Callable[[str], None]) -> tuple[Any, dict[PurePosixPath, bytes]]:
    from secondlook import calibration as cal
    from secondlook import combiner as cb

    cb.check_package_versions()
    protocol = cal.check_protocol()
    combiners, file_hashes = load_combiners(root)
    data = load_calibration_data(root)
    result = cal.run_calibration(
        data, combiners, file_hashes, protocol=protocol, resamples=_resamples(), progress=progress
    )
    outputs = render_outputs(result)
    check_no_protected_text(outputs, [r.question_id for r in data.records], root)
    return result, outputs


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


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


# --- report -----------------------------------------------------------------------------------

_METHOD_LABELS = {
    "single_feature": "S1 (best single feature)",
    "semantic_only": "semantic-only",
    "token_only": "token-only (deployment)",
    "combined": "combined",
}


def _f(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _ci(pair: Sequence[float], digits: int = 4) -> str:
    return f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def _d(value: float) -> str:
    return f"{value:+.5f}"


def render_report(summary: Mapping[str, Any], policy: Mapping[str, Any]) -> str:
    """The tracked aggregate-only report. Uses only the summary and the state policy."""
    from secondlook import calibration as cal
    from secondlook import state_policy as sp

    methods = list(cal.CALIBRATED_METHODS)
    counts = summary["label_counts"]
    det = summary["determinate"]
    out: list[str] = []
    add = out.append
    add("# TriviaQA calibration (calibration partition)")
    add("")
    add(
        "Generated by `experiments/calibrate_triviaqa_combiners.py report --write-doc` from "
        "the stored\ncalibration summary and the frozen state policy. Aggregate statistics "
        "and parameters only:\nno question IDs, questions, aliases or answers."
    )
    add("")
    add("> **Read this first.**")
    add(
        "> - Calibration-development results under the frozen protocol `triviaqa_calibration_v1`\n"
        ">   (`CALIBRATION_PROTOCOL.md`). No final-test result exists; the final test follows\n"
        ">   the separately frozen `FINAL_TEST_PLAN.md` and may fail to reproduce these bounds."
    )
    add(
        "> - Every metric below uses **cross-fitted** probabilities (5 folds). The final\n"
        ">   calibrators were fitted on all determinate records and are not scored in-sample."
    )
    add(
        "> - SecondLook measures uncertainty, not truth. A state is a group-level statement\n"
        ">   under binomial sampling and exchangeability assumptions: calibration does not\n"
        ">   show that an individual lower-risk answer is correct or that a high-risk answer\n"
        ">   is wrong, and future performance is not guaranteed.\n"
        ">   Agreement between samples is not correctness."
    )
    add("")
    add("## Identity")
    add("")
    add(f"- Protocol `{summary['protocol_version']}`, ID `{summary['protocol_id']}`")
    add(f"- Calibration evaluation run ID `{summary['calibration_run_id']}`")
    add(f"- Eligible-data digest `{summary['eligible_data_digest']}`")
    add(f"- State policy `{policy['policy_version']}`, content hash `{policy['artifact_sha256']}`")
    add("")
    add("## Population")
    add("")
    add("| Records | Correct | Ambiguous | Incorrect | Can't tell | Determinate | Prevalence |")
    add("|---|---|---|---|---|---|---|")
    total = sum(int(v) for v in counts.values())
    add(
        f"| {total:,} | {counts['correct']:,} | {counts['ambiguous']:,} | "
        f"{counts['incorrect']:,} | {counts['cant_tell']:,} | {det['n']:,} | "
        f"{_f(det['prevalence_incorrect'])} |"
    )
    add("")
    by_stage = ", ".join(f"{k}: {v}" for k, v in summary["cant_tell_by_stage"].items()) or "none"
    by_reason = ", ".join(f"{k}: {v}" for k, v in summary["cant_tell_by_reason"].items()) or "none"
    truncated = (
        ", ".join(f"{k}: {v}" for k, v in summary["truncated_primary_by_label"].items()) or "none"
    )
    add(f"Can't tell by stage: {by_stage}. By reason: {by_reason}.")
    add(f"Truncated primary answers by label: {truncated}.")
    add("")
    add("## Platt calibrators")
    add("")
    add("P(incorrect) = sigmoid(slope * z + intercept), z the frozen combiner's raw logit.")
    add("")
    add(
        "| Method | Slope | Intercept | Iterations | Cross-fit slopes (min to max) | "
        "Cross-fit intercepts (min to max) |"
    )
    add("|---|---|---|---|---|---|")
    for m in methods:
        c = summary["methods"][m]["calibrator"]
        slopes = [f["slope"] for f in summary["methods"][m]["crossfit_calibrators"]]
        intercepts = [f["intercept"] for f in summary["methods"][m]["crossfit_calibrators"]]
        add(
            f"| {_METHOD_LABELS[m]} | {_f(c['slope'])} | {_f(c['intercept'])} | {c['n_iter']} | "
            f"{_f(min(slopes))} to {_f(max(slopes))} | "
            f"{_f(min(intercepts))} to {_f(max(intercepts))} |"
        )
    add("")
    add("## Cross-fitted metrics")
    add("")
    add("Point estimate and paired-bootstrap 95% percentile interval.")
    add("")
    add("| Method | AUROC | AUPRC | Brier | Log loss | ECE equal-mass | ECE equal-width |")
    add("|---|---|---|---|---|---|---|")
    for m in methods:
        values = summary["methods"][m]["crossfit"]["values"]
        ci = summary["methods"][m]["intervals"]["metrics"]
        add(
            f"| {_METHOD_LABELS[m]} | "
            + " | ".join(f"{_f(values[k])} {_ci(ci[k])}" for k in cal.METRIC_NAMES)
            + " |"
        )
    diagnostic = summary["diagnostic_uncalibrated"]
    add("")
    add(
        f"Diagnostic minimum selected-token probability (uncalibrated, score 1 - value): AUROC "
        f"{_f(diagnostic['auroc'])}, AUPRC {_f(diagnostic['auprc'])}."
    )
    add("")
    add("## Paired comparisons (descriptive)")
    add("")
    add("More complex minus simpler. They cannot change the deployment method (D39).")
    add("")
    add("| Comparison | " + " | ".join(f"delta {k}" for k in cal.METRIC_NAMES) + " |")
    add("|---|" + "---|" * len(cal.METRIC_NAMES))
    for pair, deltas in summary["point_differences"].items():
        ci = summary["comparisons"][pair]
        add(
            f"| `{pair}` | "
            + " | ".join(f"{_d(deltas[k])} {_ci(ci[k], 5)}" for k in cal.METRIC_NAMES)
            + " |"
        )
    add("")
    for scheme, title in (
        ("reliability_equal_mass", "equal-mass bins, primary"),
        ("reliability_equal_width", "equal-width bins, secondary"),
    ):
        add(f"## Reliability ({title})")
        for m in methods:
            add("")
            add(f"### {_METHOD_LABELS[m]}")
            add("")
            add("| Bin | n | Mean probability | Observed error | Wilson 95% |")
            add("|---|---|---|---|---|")
            for row in summary["methods"][m]["crossfit"][scheme]:
                if row["n"] == 0:
                    add(f"| {row['bin']} | 0 | n/a | n/a | n/a |")
                    continue
                add(
                    f"| {row['bin']} | {row['n']:,} | {_f(row['mean_probability'])} | "
                    f"{_f(row['observed_error'])} | {_ci(row['wilson_95'])} |"
                )
        add("")
    add("## Selective accuracy and risk")
    add("")
    add(
        "Records kept in order of increasing cross-fitted probability; risk interval from the "
        "paired bootstrap."
    )
    for m in methods:
        add("")
        add(f"### {_METHOD_LABELS[m]}")
        add("")
        add("| Coverage | Kept | Accuracy | Risk | Risk 95% |")
        add("|---|---|---|---|---|")
        entry = summary["methods"][m]
        for row, ci in zip(
            entry["crossfit"]["selective"], entry["intervals"]["selective_risk"], strict=True
        ):
            add(
                f"| {row['coverage']:.2f} | {row['kept']:,} | {_f(row['accuracy'])} | "
                f"{_f(row['risk'])} | {_ci(ci)} |"
            )
    add("")
    add("## Answer states (token-only)")
    add("")
    add(
        "Thresholds are on the token-only raw logit z; the calibrated probability at each "
        "threshold is\nshown for reading only. One-sided Clopper-Pearson bounds, alpha 0.025 each "
        "(Bonferroni joint 95%)."
    )
    add("")
    for name, target, unit in (
        (sp.CONSISTENT, "one-sided upper bound <= 0.25", "per mille"),
        (sp.HIGH_RISK, "one-sided lower bound >= 0.90", "percent"),
    ):
        family = policy[name]
        achieved = family["achieved"]
        if achieved is None:
            add(
                f"- `{name}`: **empty**; calibration target ({target}) **not met** "
                f"(stop: {family['stop_reason']}, tested {family['candidates_tested']})."
            )
        else:
            add(
                f"- `{name}`: threshold z {_f(family['threshold_z'], 6)} (calibrated probability "
                f"{_f(family['probability_at_threshold'])}); requested coverage "
                f"{achieved['requested']} {unit} (required size {achieved['required_size']:,}), "
                f"achieved group {achieved['size']:,} ({_f(achieved['coverage'])} of "
                f"determinate), {achieved['errors']:,} incorrect, observed error "
                f"{_f(achieved['observed_error'])}, bound {_f(achieved['bound'])}: calibration "
                f"target ({target}) **met** on the calibration partition; stop: "
                f"{family['stop_reason']} after {family['candidates_tested']} candidates."
            )
    add("")
    add(
        "`consistent` groups are guarded (z <= threshold and all five samples in one cluster); "
        "coverage\nis that of the guarded group. Ties are included; repeated groups are tested "
        "once."
    )
    for name, key, unit in (
        (sp.CONSISTENT, "consistent_trace", "Requested (per mille)"),
        (sp.HIGH_RISK, "high_risk_trace", "Requested (percent)"),
    ):
        add("")
        add(f"### Fixed-sequence trace: `{name}` (every tested candidate, in order)")
        add("")
        add(f"| # | {unit} | Required size | Threshold z | Size | Incorrect | Bound | Passed |")
        add("|---|---|---|---|---|---|---|---|")
        for i, row in enumerate(summary["state_policy"][key], start=1):
            add(
                f"| {i} | {row['requested']} | {row['required_size']:,} | "
                f"{_f(row['threshold'], 6)} | {row['size']:,} | {row['errors']:,} | "
                f"{_f(row['bound'])} | {'yes' if row['passed'] else '**no**'} |"
            )
    add("")
    add("### States")
    add("")
    add(
        "| State | UI label | Records | Determinate | Share | Ambiguous | Can't tell | "
        "Truncated | Observed error | Clopper-Pearson 95% |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|")
    for row in summary["state_policy"]["states"]:
        add(
            f"| `{row['risk_state']}` | {row['ui_label']} | {row['records']:,} | "
            f"{row['determinate']:,} | {_f(row['share_of_determinate'])} | {row['ambiguous']:,} | "
            f"{row['cant_tell']:,} | {row['truncated_primary']:,} | "
            f"{_f(row.get('observed_error'))} | "
            f"{_ci(row['clopper_pearson_95']) if 'clopper_pearson_95' in row else 'n/a'} |"
        )
    add("")
    add("## Limitations")
    add("")
    add(
        "- The bounds describe groups of calibration answers under binomial sampling and "
        "exchangeability\n  assumptions only. The final test may fail to reproduce them; no "
        "final-test result exists."
    )
    add(
        "- Labels are automatic (`exact_with_forward_containment_ambiguity_v1`); ambiguous "
        "answers are\n  excluded from fitting, thresholds and binary metrics."
    )
    add(
        "- Bootstrap intervals hold the cross-fitted probabilities fixed and do not include "
        "refitting\n  variability. Equal-mass ECE is biased upward in finite samples."
    )
    add("- Platt scaling has two parameters and cannot correct non-sigmoid miscalibration.")
    add(
        "- Token-level values are local uncertainty indicators, not calibrated correctness "
        "probabilities."
    )
    return "\n".join(out) + "\n"


def _report_inputs(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from secondlook import calibration as cal
    from secondlook import state_policy as sp

    summary = json.loads((root / SUMMARY).read_text("utf-8"))
    token_bytes = (root / CALIBRATOR_DIR / f"{cal.DEPLOYMENT_METHOD}.json").read_bytes()
    token = cal.load_calibrator_artifact(
        token_bytes,
        expected_protocol_id=cal.FROZEN_PROTOCOL_ID,
        frozen_combiners=_combiner_hashes(),
    )
    policy = sp.load_policy_artifact(
        (root / POLICY_FILE).read_bytes(),
        calibrator=token,
        calibrator_file_sha256=hashlib.sha256(token_bytes).hexdigest(),
        expected_protocol_id=cal.FROZEN_PROTOCOL_ID,
    )
    if summary["state_policy"]["artifact_sha256"] != policy["artifact_sha256"]:
        raise CalibrateError("the summary and the state policy disagree")
    return summary, policy


# --- commands ---------------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    from secondlook import calibration as cal
    from secondlook import combiner as cb

    root: Path = args.root.resolve()
    versions = cb.check_package_versions()
    protocol = cal.check_protocol()
    load_combiners(root)
    data = load_calibration_data(root)
    _print(
        {
            "protocol_id": protocol,
            "package_versions": versions,
            "calibration_run_id": data.run_id,
            "label_counts": data.label_counts(),
            "determinate": int(data.determinate.size),
            "eligible_data_digest": data.eligible_digest,
            "outputs_present": {
                str(path): (root / path).exists()
                for path in (
                    SUMMARY,
                    SCORES,
                    POLICY_FILE,
                    *(CALIBRATOR_DIR / f"{m}.json" for m in cal.CALIBRATED_METHODS),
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
        raise CalibrateError(f"refusing to replace different existing outputs: {conflicts}")
    for path, data in outputs.items():
        if not (root / path).exists():
            _atomic_write(root / path, data)
    _print(
        {
            "protocol_id": result.protocol_id,
            "consistent_threshold_z": result.policy["consistent"]["threshold_z"],
            "high_risk_threshold_z": result.policy["high_risk"]["threshold_z"],
            "outputs": sorted(str(path) for path in outputs),
        }
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from secondlook import calibration as cal
    from secondlook import state_policy as sp

    root: Path = args.root.resolve()
    result, outputs = _compute(root, _progress)
    checks: dict[str, bool] = {}
    for path, data in outputs.items():
        target = root / path
        checks[f"{path} regenerates identically"] = target.is_file() and target.read_bytes() == data
    try:
        _report_inputs(root)
        checks["calibrators and state policy load and link"] = True
    except (OSError, KeyError, cal.CalibrationError, sp.StatePolicyError):
        checks["calibrators and state policy load and link"] = False
    doc = root / TRACKED_DOC
    # rendered exactly as ``report`` renders it: from the stored (JSON) form of the summary
    stored_summary = json.loads(outputs[SUMMARY].decode("utf-8"))
    expected_doc = render_report(stored_summary, result.policy).encode("utf-8")
    # a checkout with core.autocrlf may turn LF into CRLF (Markdown is not in .gitattributes)
    checks[f"{TRACKED_DOC} regenerates identically"] = (
        doc.is_file() and doc.read_bytes().replace(b"\r\n", b"\n") == expected_doc
    )
    try:
        check_no_protected_text(
            {TRACKED_DOC: expected_doc}, [r.question_id for r in result.data.records], root
        )
        checks[f"{TRACKED_DOC} has no question ID or local path"] = True
    except CalibrateError:
        checks[f"{TRACKED_DOC} has no question ID or local path"] = False
    _print({"protocol_id": result.protocol_id, "checks": checks})
    return 0 if all(checks.values()) else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Render the aggregate report from the stored summary and policy; fits nothing."""
    from secondlook import calibration as cal

    root: Path = args.root.resolve()
    summary, policy = _report_inputs(root)
    if summary["protocol_id"] != cal.FROZEN_PROTOCOL_ID:
        raise CalibrateError("the stored summary is not from the frozen protocol")
    text = render_report(summary, policy)
    check_no_protected_text({TRACKED_DOC: text.encode("utf-8")}, (), root)
    if args.write_doc:
        _atomic_write(root / TRACKED_DOC, text.encode("utf-8"))
    _print({"report": str(TRACKED_DOC), "written": bool(args.write_doc)})
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate_triviaqa_combiners.py",
        description=(
            "Calibration-partition Platt scaling and state thresholds (triviaqa_calibration_v1). "
            "Reads only the completed calibration evaluation ledger, the tracked partition "
            "manifest and the four frozen combiners; training, final test, reserve and source "
            "test are never opened."
        ),
    )
    parser.add_argument("--root", type=Path, default=_REPOSITORY_ROOT, help="project root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="check packages, protocol, combiners and inputs; no fit")
    commands.add_parser("run", help="run the frozen calibration protocol on the ledger")
    report = commands.add_parser(
        "report", help="render the aggregate report from stored outputs; fits nothing"
    )
    report.add_argument("--write-doc", action="store_true", help=f"write the tracked {TRACKED_DOC}")
    commands.add_parser("verify", help="recompute and require byte-identical outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "preflight": cmd_preflight,
        "run": cmd_run,
        "report": cmd_report,
        "verify": cmd_verify,
    }
    install_network_guard([0])
    from secondlook import calibration as cal
    from secondlook import combiner as cb
    from secondlook import state_policy as sp
    from secondlook.partition_evaluation import PartitionEvaluationError

    try:
        return handlers[args.command](args)
    except (
        CalibrateError,
        cal.CalibrationError,
        sp.StatePolicyError,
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
