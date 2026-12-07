"""Training-only combiner selection, protocol ``triviaqa_combiner_selection_v1`` (D38).

Commands:
    preflight   check the pinned analysis packages, the frozen protocol ID, the tracked
                partition manifest's training entry and the completed training ledger;
                fits nothing
    run         nested cross-validated comparison of S1, semantic-only, token-only and
                combined; writes ignored per-record outputs under artifacts/combiner/ and
                the four tracked frozen-model artifacts under data/combiners/
    report      render the aggregate-only docs/COMBINER_SELECTION_RESULTS.md from the stored
                summary and frozen artifacts (``--write-doc`` writes it); fits nothing
    verify      recompute everything in a fresh process and require byte-identical outputs,
                including the tracked report

Only the completed training-partition evaluation ledger is read. No partition JSONL file is
opened, and calibration, final test, reserve and source test cannot be selected: there is no
option for them. No Platt scaling or state threshold is fitted. Out-of-fold probabilities
are uncalibrated development values, not calibrated correctness probabilities.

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
    from secondlook import combiner_selection as cs_module

EVALUATION_DB = PurePosixPath("artifacts/evaluation/triviaqa_training_v1_evaluations.duckdb")
PARTITION_MANIFEST = PurePosixPath("data/manifests/triviaqa_partitions_v1.json")
OUTPUT_DIR = PurePosixPath("artifacts/combiner")
STEM = "triviaqa_combiner_selection_v1"
SUMMARY = OUTPUT_DIR / f"{STEM}_summary.json"
OUT_OF_FOLD = OUTPUT_DIR / f"{STEM}_oof.jsonl"
ARTIFACT_DIR = PurePosixPath("data/combiners/triviaqa_combiner_selection_v1")
TRACKED_DOC = PurePosixPath("docs/COMBINER_SELECTION_RESULTS.md")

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


_METHOD_LABELS = {
    "single_feature": "S1 (best single feature)",
    "semantic_only": "semantic-only",
    "token_only": "token-only",
    "combined": "combined",
    "minimum_probability_diagnostic": "minimum selected-token probability (diagnostic only)",
}


def _f(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _d(value: float, digits: int = 5) -> str:
    return f"{value:+.{digits}f}"


def _names(features: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in features)


def _selection_reason(decision: Mapping[str, Any], methods: Sequence[str]) -> list[str]:
    """Plain-language restatement of the frozen rule, derived only from the six booleans."""
    improves = decision["improves"]
    lines = ["- `single_feature` (S1) is justified by definition."]
    for position, method in enumerate(methods):
        if position == 0:
            continue
        results = [
            (simpler, bool(improves[f"{method}>{simpler}"])) for simpler in methods[:position]
        ]
        failed = [simpler for simpler, ok in results if not ok]
        detail = "; ".join(f"over `{s}`: {'yes' if ok else 'no'}" for s, ok in results)
        verdict = (
            "**justified**"
            if not failed
            else "not justified (no useful improvement over "
            + ", ".join(f"`{s}`" for s in failed)
            + ")"
        )
        lines.append(f"- `{method}`: useful improvement {detail} → {verdict}.")
    lines.append(
        f"- Selected: the most complex justified method, **`{decision['selected_method']}`**."
    )
    return lines


def render_report(summary: Mapping[str, Any], artifacts: Mapping[str, Mapping[str, Any]]) -> str:
    """The tracked aggregate-only report. Uses only the summary and the frozen artifacts."""
    from secondlook import combiner as cb

    methods = list(cb.METHODS)
    everything = [*methods, cb.DIAGNOSTIC]
    decision = summary["decision"]
    eligible = summary["eligible"]
    counts = summary["label_counts"]
    out: list[str] = []
    add = out.append
    add("# TriviaQA combiner selection (training/development data)")
    add("")
    add(
        "Generated by `experiments/select_triviaqa_combiner.py report --write-doc` from the "
        "stored\nselection summary and the four frozen artifacts. Aggregate statistics and model "
        "parameters\nonly: no question IDs, questions, aliases or answers."
    )
    add("")
    add("> **Read this first.**")
    add(
        "> - This is **training-only model selection** under the frozen protocol\n"
        ">   `triviaqa_combiner_selection_v1` (`COMBINER_PROTOCOL.md`, D38, D39). It is **not**\n"
        ">   calibration and **not** final evaluation. The selection run opened no calibration,\n"
        ">   final-test, reserve or source-test record, and no evidence from those partitions\n"
        ">   exists yet."
    )
    add(
        "> - All probabilities and risks here are **uncalibrated development outputs** of\n"
        ">   out-of-fold models. No Platt scaling was fitted and **no state threshold was chosen**."
    )
    add(
        "> - Out-of-fold metrics estimate the selection *procedure* on training data; unbiased\n"
        ">   performance estimates come only from the final test."
    )
    add(
        "> - SecondLook measures uncertainty, not truth. A low risk score does not show that an\n"
        ">   answer is correct; consistent samples can be consistently wrong."
    )
    add("")
    add("## Identity")
    add("")
    add(f"- Protocol `{summary['protocol_version']}`, ID `{summary['protocol_id']}`")
    add(f"- Training evaluation run ID `{summary['training_run_id']}`")
    add(f"- Eligible-data digest `{summary['eligible_data_digest']}`")
    add(f"- Selection rule `{decision['rule']}`")
    versions = artifacts[methods[0]]["package_versions"]
    add("- Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(versions.items())))
    add("")
    add("## Population")
    add("")
    add("| Records | Correct | Ambiguous | Incorrect | Can't tell | Eligible (determinate) |")
    add("|---|---|---|---|---|---|")
    total = sum(int(v) for v in counts.values())
    add(
        f"| {total:,} | {counts['correct']:,} | {counts['ambiguous']:,} | "
        f"{counts['incorrect']:,} | {counts['cant_tell']:,} | {eligible['n']:,} |"
    )
    add("")
    add(
        "Incorrect is the positive class (correct = 0, incorrect = 1). Ambiguous and can't-tell\n"
        "records were excluded from fold assignment, scaling, fitting and every metric. Incorrect\n"
        f"prevalence among eligible records: **{_f(eligible['incorrect'] / eligible['n'])}**."
    )
    add("")
    add("| Outer fold | Correct | Incorrect |")
    add("|---|---|---|")
    for fold in summary["outer_fold_sizes"]:
        add(f"| {fold['fold']} | {fold['correct']:,} | {fold['incorrect']:,} |")
    add("")
    add("## Selection")
    add("")
    add(f"**Selected deployment candidate: `{decision['selected_method']}`.**")
    add("")
    add(
        "The rule was applied mechanically to the six frozen useful-improvement results below. "
        "A\nmethod is justified only if it usefully improves on every simpler method (complexity "
        "order\nS1 < semantic-only < token-only < combined); useful improvement means ΔAUROC ≥ "
        "0.005, the\npaired 95% bootstrap lower bound of ΔAUROC > 0 and Δlog loss ≤ 0, all "
        "computed on unrounded\nvalues."
    )
    add("")
    out.extend(_selection_reason(decision, methods))
    add("")
    add("Criteria of each comparison without a useful improvement:")
    add("")
    for c in summary["comparisons"]:
        if c["useful_improvement"]:
            continue
        criteria = {
            "ΔAUROC ≥ 0.005": c["delta_auroc"] >= 0.005,
            "95% CI lower bound of ΔAUROC > 0": c["delta_auroc_ci"][0] > 0.0,
            "Δlog loss ≤ 0": c["delta_log_loss"] <= 0.0,
        }
        failed = [name for name, ok in criteria.items() if not ok]
        met = [name for name, ok in criteria.items() if ok]
        add(
            f"- `{c['complex']}` over `{c['simple']}`: failed "
            + "; ".join(failed)
            + (f" (met: {'; '.join(met)})" if met else "")
            + f". ΔAUROC {_d(c['delta_auroc'])}, 95% CI "
            f"[{_d(c['delta_auroc_ci'][0])}, {_d(c['delta_auroc_ci'][1])}]; "
            f"Δlog loss {_d(c['delta_log_loss'])}."
        )
    add("")
    add(
        "The combined model adds useful value under the frozen rule: **"
        + ("yes" if decision["combined_adds_useful_value"] else "no")
        + "**."
    )
    add("")
    add(
        "All four methods are frozen for later, independent calibration-partition Platt scaling "
        "and\nfinal-test comparison; only the selected method is the deployment candidate."
    )
    add("")
    add("## Out-of-fold metrics")
    add("")
    add(
        "One out-of-fold risk per eligible record and method, from nested 5 x 5 cross-validation "
        "(C,\nand for S1 the input, chosen in the inner folds). AUROC is the primary metric."
    )
    add("")
    add(
        "| Method | Inputs | AUROC | Fold AUROC min to max | AUPRC | Prevalence "
        "| Log loss | Brier |"
    )
    add("|---|---|---|---|---|---|---|---|")
    for name in everything:
        m = summary["methods"][name]
        oof = m["out_of_fold"]
        fold_aurocs = [f["auroc"] for f in m["outer_folds"]]
        inputs = sorted({tuple(f["chosen_features"]) for f in m["outer_folds"]})
        shown = " / ".join(_names(t) for t in inputs) if name == cb.SINGLE else _names(inputs[0])
        add(
            f"| {_METHOD_LABELS[name]} | {shown} | {_f(oof['auroc'])} | "
            f"{_f(min(fold_aurocs))} to {_f(max(fold_aurocs))} | {_f(oof['auprc'])} | "
            f"{_f(oof['prevalence_incorrect'])} | {_f(oof['log_loss'])} | {_f(oof['brier'])} |"
        )
    add("")
    add(
        "The diagnostic baseline was evaluated with the same nested procedure but is never "
        "eligible\nfor S1, comparison, selection, freezing or deployment."
    )
    add("")
    add("### Selective accuracy (descriptive; no threshold chosen)")
    add("")
    coverages = [
        row["coverage"]
        for row in summary["methods"][methods[0]]["out_of_fold"]["selective_accuracy"]
    ]
    add("| Method | " + " | ".join(f"coverage {c:g}" for c in coverages) + " |")
    add("|---|" + "---|" * len(coverages))
    for name in everything:
        rows = summary["methods"][name]["out_of_fold"]["selective_accuracy"]
        add(
            f"| {_METHOD_LABELS[name]} | "
            + " | ".join(f"{_f(r['accuracy'])} (n={r['kept']:,})" for r in rows)
            + " |"
        )
    add("")
    add(
        "Accuracy of the ⌈coverage · n⌉ lowest-risk records (ties by ordinal), where accuracy is "
        "the\nshare labelled correct by the automatic policy."
    )
    add("")
    add("## Paired bootstrap comparisons")
    add("")
    add(
        "2,000 paired resamples of the eligible records (PCG64, seed from\n"
        "`secondlook-combiner-bootstrap-v1`); every method is evaluated on the same resample. "
        "Δ =\nmore complex - simpler. 95% percentile intervals. The bootstrap does not include "
        "refitting\nvariability; the fold AUROC range above shows that spread."
    )
    add("")
    add(
        "| Comparison | ΔAUROC | 95% CI | Δlog loss | 95% CI | ΔAUROC ≥ 0.005 | CI lower > 0 "
        "| Δlog loss ≤ 0 | Useful improvement |"
    )
    add("|---|---|---|---|---|---|---|---|---|")
    yes = {True: "yes", False: "no"}
    for c in summary["comparisons"]:
        low, high = c["delta_auroc_ci"]
        llow, lhigh = c["delta_log_loss_ci"]
        add(
            f"| `{c['complex']}` - `{c['simple']}` | {_d(c['delta_auroc'])} | "
            f"[{_d(low)}, {_d(high)}] | {_d(c['delta_log_loss'])} | [{_d(llow)}, {_d(lhigh)}] | "
            f"{yes[c['delta_auroc'] >= 0.005]} | {yes[low > 0.0]} | "
            f"{yes[c['delta_log_loss'] <= 0.0]} | **{yes[c['useful_improvement']]}** |"
        )
    add("")
    add("## Outer folds")
    add("")
    add(
        "Per outer fold: the inner-selected input(s) and C, the chosen candidate's mean inner "
        "log\nloss, the held-out fold AUROC, solver iterations and standardized coefficients "
        "(in input\norder)."
    )
    for name in everything:
        add("")
        add(f"### {_METHOD_LABELS[name]}")
        add("")
        add(
            "| Fold | Inputs | C | Inner log loss | AUROC | Iterations "
            "| Standardized coefficients |"
        )
        add("|---|---|---|---|---|---|---|")
        for f in summary["methods"][name]["outer_folds"]:
            coefficients = ", ".join(_f(v) for v in f["standardized_coefficients"])
            add(
                f"| {f['fold']} | {_names(f['chosen_features'])} | {f['chosen_c']:g} | "
                f"{_f(f['inner_mean_log_loss'])} | {_f(f['auroc'])} | {f['n_iter']} | "
                f"{coefficients} |"
            )
    add("")
    add("## Frozen models")
    add("")
    add(
        "Each method's C (and S1's input) was chosen by 5-fold cross-validation over the outer "
        "folds\non all eligible records; the scaler and model were then fitted on all "
        f"{eligible['n']:,} eligible\nrecords. Coefficients are on the standardized scale: "
        "risk = sigmoid(intercept + sum_i coef_i * (x_i - mean_i) / scale_i).\n"
        "The outputs are uncalibrated."
    )
    add("")
    add("| Method | Inputs (order) | C | Intercept | Coefficients | Scaler mean | Scaler scale |")
    add("|---|---|---|---|---|---|---|")
    for name in methods:
        a = artifacts[name]
        add(
            f"| {_METHOD_LABELS[name]} | {_names(a['feature_order'])} | {a['selected_c']:g} | "
            f"{_f(a['intercept'])} | {', '.join(_f(v) for v in a['coefficients'])} | "
            f"{', '.join(_f(v) for v in a['scaler']['mean'])} | "
            f"{', '.join(_f(v) for v in a['scaler']['scale'])} |"
        )
    add("")
    add("| Artifact | Content hash (`artifact_sha256`) | File SHA-256 |")
    add("|---|---|---|")
    for name in methods:
        file_hash = hashlib.sha256(cb.artifact_bytes(artifacts[name])).hexdigest()
        add(
            f"| `{ARTIFACT_DIR}/{name}.json` | `{artifacts[name]['artifact_sha256']}` | "
            f"`{file_hash}` |"
        )
    add("")
    add("## Limitations")
    add("")
    add(
        "- Training/development evidence only. The calibration and final-test partitions have "
        "received\n  no inference; calibration, state thresholds and final evaluation are still "
        "to come."
    )
    add(
        "- Residual optimism: single-feature AUROCs on all 8,000 training records were reported "
        "before\n  this run (D37), and the 500 pilot records informed the correctness policy "
        "(D35)."
    )
    add(
        "- Labels are automatic (`exact_with_forward_containment_ambiguity_v1`). Exact matching "
        "misses\n  valid paraphrases and alias gaps; excluding ambiguous answers changes the "
        "evaluated\n  population."
    )
    add(
        "- One model, one prompt, one sampling seed and one source split. The NLI clustering "
        "rule is a\n  provisional baseline (D24)."
    )
    add(
        "- The bootstrap intervals hold the fitted out-of-fold scores fixed and do not include "
        "refitting\n  variability."
    )
    add(
        "- Several inputs summarize overlapping information (token probabilities; cluster "
        "counts), so\n  individual coefficients, including their signs, are not interpretable as "
        "separate feature\n  effects; only the fitted risk is compared."
    )
    add(
        "- Token-level values are local uncertainty indicators, not calibrated correctness "
        "probabilities."
    )
    return "\n".join(out) + "\n"


def _report_inputs(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    from secondlook import combiner as cb
    from secondlook import combiner_selection as cs

    summary = json.loads((root / SUMMARY).read_text("utf-8"))
    artifacts = {
        method: cb.load_artifact(
            (root / ARTIFACT_DIR / f"{method}.json").read_bytes(),
            expected_protocol_id=cs.FROZEN_PROTOCOL_ID,
        )
        for method in cb.METHODS
    }
    for method in cb.METHODS:
        if (
            summary["final_models"][method]["artifact_sha256"]
            != artifacts[method]["artifact_sha256"]
        ):
            raise CombinerSelectionError(f"the summary and the {method} artifact disagree")
    return summary, artifacts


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
    doc = root / TRACKED_DOC
    expected_doc = render_report(result.summary(), result.artifacts).encode("utf-8")
    # a checkout with core.autocrlf may turn LF into CRLF
    checks[f"{TRACKED_DOC} regenerates identically"] = (
        doc.is_file() and doc.read_bytes().replace(b"\r\n", b"\n") == expected_doc
    )
    try:
        check_no_protected_text({TRACKED_DOC: expected_doc}, result.data.question_ids, root)
        checks[f"{TRACKED_DOC} has no question ID or local path"] = True
    except CombinerSelectionError:
        checks[f"{TRACKED_DOC} has no question ID or local path"] = False
    _print({"protocol_id": result.protocol_id, "checks": checks})
    return 0 if all(checks.values()) else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Render the aggregate report from the stored summary and artifacts; fits nothing."""
    from secondlook import combiner_selection as cs

    root: Path = args.root.resolve()
    summary, artifacts = _report_inputs(root)
    if summary["protocol_id"] != cs.FROZEN_PROTOCOL_ID:
        raise CombinerSelectionError("the stored summary is not from the frozen protocol")
    text = render_report(summary, artifacts)
    check_no_protected_text({TRACKED_DOC: text.encode("utf-8")}, (), root)
    if args.write_doc:
        _atomic_write(root / TRACKED_DOC, text.encode("utf-8"))
    _print(
        {
            "selected_method": summary["decision"]["selected_method"],
            "report": str(TRACKED_DOC),
            "written": bool(args.write_doc),
        }
    )
    return 0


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
