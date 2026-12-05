"""Validate the pinned TriviaQA source, and build or verify the 500-question pilot (D31).

Thin command line over ``secondlook.datasets.triviaqa``. It reads only the local
files named in the tracked source manifest, never opens a URL, accepts no SQL
and loads no model. Paths resolve against ``--root`` (default: this repository),
never against the current working directory.

Commands:
    validate-source   check size, SHA-256 and schema of train, validation and test;
                      load train and validation; confirm test has no aliases
    build             write the ignored pilot JSONL and the tracked pilot manifest
                      (refuses to replace different existing outputs without --rebuild)
    verify            regenerate the pilot in memory and require identical stored outputs

Output is aggregate JSON only: no question IDs, questions or aliases are printed.

Run from anywhere:
    .venv\\Scripts\\python.exe experiments\\build_triviaqa_pilot.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPOSITORY_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondlook.datasets import triviaqa as tq  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_triviaqa_pilot.py",
        description=(
            "Validate the pinned TriviaQA unfiltered.nocontext source and build or verify the "
            "deterministic 500-question pilot. Local files only; no network, SQL or models."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_REPOSITORY_ROOT,
        help="project root that manifest paths resolve against (default: this repository)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-source", help="check provenance and schema of all splits")
    build = commands.add_parser("build", help="write the pilot JSONL and tracked manifest")
    build.add_argument(
        "--rebuild",
        action="store_true",
        help="replace existing outputs that differ (raw source files are never touched)",
    )
    commands.add_parser("verify", help="regenerate the pilot and compare with stored outputs")
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.root.resolve()
    source_manifest = root / tq.DEFAULT_SOURCE_MANIFEST
    try:
        if args.command == "validate-source":
            summary: dict[str, dict[str, object]] = {}
            for split in ("train", "validation", "test"):
                source = tq.validate_source(source_manifest, root, split)
                summary[split] = {"provenance": "verified", "sha256": source.sha256}
            for split in ("train", "validation"):
                loaded = tq.load_triviaqa_split(source_manifest, root, split)
                report = loaded.report.to_dict()
                report.pop("source")
                summary[split] = {**summary[split], "role": tq.SPLIT_ROLES[split], **report}
            audit = tq.label_audit(source_manifest, root, "test")
            summary["test"] = {**summary["test"], "role": tq.SPLIT_ROLES["test"], **audit}
            if audit["rows_with_any_alias"] != 0:
                raise tq.TriviaQAError("the source test split unexpectedly has aliases")
            _print(summary)
            return 0
        if args.command == "build":
            outputs = tq.build_pilot(source_manifest, root)
            outcome = tq.write_pilot_outputs(outputs, rebuild=args.rebuild)
            _print(
                {
                    "outputs": outcome,
                    "jsonl": outputs.paths.jsonl_relative,
                    "manifest": str(PurePosixPath(tq.DEFAULT_PILOT_MANIFEST)),
                    "selected_count": outputs.build.selection.selected_count,
                    "ordered_question_ids_sha256": (
                        outputs.build.selection.ordered_question_ids_sha256
                    ),
                    "membership_sha256": outputs.build.selection.membership_sha256,
                }
            )
            return 0
        _print(tq.verify_pilot(source_manifest, root))
        return 0
    except tq.TriviaQAError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
