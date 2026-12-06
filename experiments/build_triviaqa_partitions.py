"""Build, verify or summarize the frozen TriviaQA v1 partitions (``docs/DECISIONS.md`` D36).

Thin command line over ``secondlook.datasets.partitions``. It reads only the pinned local
source-train and source-validation files named in the tracked source manifest and the
existing pilot; it never reads source test, opens a URL or loads a model. Paths resolve
against ``--root`` (default: this repository).

Commands:
    build       write the ignored training, calibration and final-test JSONL files and the
                tracked aggregate manifest (refuses to replace different outputs without
                --rebuild)
    verify      regenerate everything in memory and require identical stored outputs
    summarize   print the tracked manifest's counts and digests and check the stored
                files against it, without reading the source data

Output is aggregate JSON only: no question IDs, questions or aliases are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondlook.datasets import partitions as pt  # noqa: E402
from secondlook.datasets import triviaqa as tq  # noqa: E402

Output = Callable[[str], None]


def _print(out: Output, value: object) -> None:
    out(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_triviaqa_partitions.py",
        description=(
            "Build or verify the deterministic TriviaQA v1 training, calibration and final-test "
            "partitions. Local files only; no network, SQL input or models; source test is "
            "never read."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_REPOSITORY_ROOT,
        help="project root that manifest paths resolve against (default: this repository)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the partition JSONL files and manifest")
    build.add_argument(
        "--rebuild",
        action="store_true",
        help="replace existing outputs that differ (raw source files are never touched)",
    )
    commands.add_parser("verify", help="regenerate and compare with the stored outputs")
    commands.add_parser("summarize", help="manifest counts and stored-file checks only")
    return parser


def summarize(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / pt.DEFAULT_PARTITION_MANIFEST).read_text(encoding="utf-8"))
    files: dict[str, str] = {}
    for name in pt.WRITTEN_PARTITIONS:
        entry = manifest["partitions"][name]
        path = root / entry["local_output"]["relative_path"]
        if not path.is_file():
            files[name] = "missing"
            continue
        try:
            pt.check_jsonl(path.read_bytes(), name, entry)
            files[name] = "matches manifest"
        except pt.PartitionError as error:
            files[name] = f"mismatch: {error}"
    return {
        "experiment_contract_version": manifest["experiment_contract_version"],
        "partition_version": manifest["partition_config"]["partition_version"],
        "counts": manifest["counts"],
        "digests": {
            name: {
                "ordered_question_ids_sha256": entry["ordered_question_ids_sha256"],
                "membership_sha256": entry["membership_sha256"],
            }
            for name, entry in manifest["partitions"].items()
        },
        "stored_files": files,
        "inference_status": manifest["inference_status"],
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    out: Output = print,
    config: pt.PartitionConfig | None = None,
) -> int:
    """``config`` is for tests at synthetic scale; the command line always uses the v1 values."""
    args = _parser().parse_args(argv)
    root = args.root.resolve()
    try:
        if args.command == "build":
            outputs = pt.build_partitions(root, config)
            plan = pt.write_partition_outputs(outputs, rebuild=args.rebuild)
            manifest = outputs.manifest
            _print(
                out,
                {
                    "outputs": plan,
                    "counts": manifest["counts"],
                    "files": {
                        name: manifest["partitions"][name]["local_output"]
                        for name in pt.WRITTEN_PARTITIONS
                    },
                    "manifest": str(pt.DEFAULT_PARTITION_MANIFEST),
                },
            )
            return 0
        if args.command == "verify":
            _print(out, pt.verify_partitions(root, config))
            return 0
        summary = summarize(root)
        _print(out, summary)
        matched = all(v == "matches manifest" for v in summary["stored_files"].values())
        return 0 if matched else 1
    except (pt.PartitionError, tq.TriviaQAError, OSError, ValueError, KeyError) as error:
        out(f"error: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
