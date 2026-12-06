"""Tests for secondlook.datasets.partitions on synthetic Parquet fixtures.

Every question, ID and alias here is SYNTHETIC (see ``triviaqa_fixtures``). Nothing comes
from the real dataset and nothing here feeds reported results.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from secondlook.datasets import partitions as pt
from secondlook.datasets import triviaqa as tq
from triviaqa_fixtures import REV, local_path, make_project, row, write_parquet

REPOSITORY = Path(__file__).resolve().parents[1]
PILOT = tq.PilotSelectionConfig(requested_count=3)
TRAIN_ROWS = 30
VALIDATION_ROWS = 5


def train_rows(count: int = TRAIN_ROWS) -> list[Any]:
    return [
        row(f"trn_{i}", f"Synthetic train question {i}?", [f"Answer {i}"]) for i in range(count)
    ]


def validation_rows() -> list[Any]:
    return [
        row(f"val_{i}", f"Synthetic validation question {i}?", [f"Value {i}"])
        for i in range(VALIDATION_ROWS)
    ]


def config(**changes: Any) -> pt.PartitionConfig:
    values: dict[str, Any] = {
        "training_count": 8,
        "calibration_count": 6,
        "expected_revision": REV,
        "expected_final_test_count": VALIDATION_ROWS,
        "expected_reserve_count": TRAIN_ROWS - 14,
        "pilot": PILOT,
        "expected_pilot_ordered_sha256": None,
        "expected_pilot_membership_sha256": None,
    }
    return pt.PartitionConfig(**(values | changes))


def project(
    root: Path,
    train: list[Any] | None = None,
    validation: list[Any] | None = None,
    test: list[Any] | None = None,
) -> Path:
    manifest = make_project(
        root,
        train if train is not None else train_rows(),
        validation if validation is not None else validation_rows(),
        test if test is not None else [row("tst_0", "Hidden test question?", [])],
    )
    tq.write_pilot_outputs(tq.build_pilot(manifest, root, PILOT))
    return root


def root_manifest(root: Path) -> Path:
    return root / tq.DEFAULT_SOURCE_MANIFEST


def pilot_ids(root: Path) -> list[str]:
    data = (root / "data/processed/triviaqa" / REV / "pilot_v1.jsonl").read_text("utf-8")
    return [json.loads(line)["example"]["question_id"] for line in data.splitlines()]


def ids(outputs: pt.PartitionOutputs, name: str) -> list[str]:
    return [r.example.question_id for r in outputs.partitions.partition(name)]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return project(tmp_path / "root")


# --- construction ---------------------------------------------------------------------------------


def test_counts_pilot_first_and_partition_roles(root: Path) -> None:
    out = pt.build_partitions(root, config())
    counts = out.manifest["counts"]
    assert counts == {"training": 8, "calibration": 6, "reserve": 16, "final_test": 5}
    training = out.partitions.partition(pt.TRAINING)
    assert [r.example.question_id for r in training[:3]] == pilot_ids(root)
    assert [r.origin for r in training] == ["pilot"] * 3 + ["ranked"] * 5
    assert [r.pilot_rank for r in training[:3]] == [0, 1, 2]
    assert [r.partition_ordinal for r in training] == list(range(8))
    pilot = set(pilot_ids(root))
    for name in (pt.CALIBRATION, pt.FINAL_TEST):
        assert not pilot & set(ids(out, name))
    assert not pilot & set(out.partitions.reserve_question_ids)
    assert all(out.manifest["overlap_audit"]["checks"].values())


def test_ranking_is_the_declared_digest_order(root: Path) -> None:
    out = pt.build_partitions(root, config())
    pilot = set(pilot_ids(root))
    expected = sorted(
        (
            tq.ranking_digest(
                algorithm_version=pt.PARTITION_ALGORITHM,
                seed=pt.PARTITION_SEED,
                dataset_revision=REV,
                configuration="unfiltered.nocontext",
                source_split="train",
                question_id=f"trn_{i}",
            ),
            f"trn_{i}",
        )
        for i in range(TRAIN_ROWS)
        if f"trn_{i}" not in pilot
    )
    order = [qid for _, qid in expected]
    assert ids(out, pt.TRAINING)[3:] == order[:5]
    assert ids(out, pt.CALIBRATION) == order[5:11]
    assert list(out.partitions.reserve_question_ids) == order[11:]
    assert [r.ranking_digest for r in out.partitions.partition(pt.CALIBRATION)] == [
        d for d, _ in expected[5:11]
    ]


def test_disjoint_and_complete(root: Path) -> None:
    out = pt.build_partitions(root, config())
    sets = {name: set(ids(out, name)) for name in pt.WRITTEN_PARTITIONS}
    sets[pt.RESERVE] = set(out.partitions.reserve_question_ids)
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not sets[a] & sets[b], (a, b)
    assert sets[pt.TRAINING] | sets[pt.CALIBRATION] | sets[pt.RESERVE] == {
        f"trn_{i}" for i in range(TRAIN_ROWS)
    }
    assert ids(out, pt.FINAL_TEST) == [f"val_{i}" for i in range(VALIDATION_ROWS)]
    assert all(
        r.example.source_split == "validation" for r in out.partitions.partition("final_test")
    )
    audit = out.manifest["overlap_audit"]
    assert set(audit["cross_partition_question_id_overlap"].values()) == {0}
    assert set(audit["cross_partition_normalized_question_overlap"].values()) == {0}


def test_source_test_is_excluded_and_never_read(root: Path) -> None:
    out = pt.build_partitions(root, config())
    assert "tst_0" not in json.dumps(out.manifest)
    assert all("tst_0" not in ids(out, name) for name in pt.WRITTEN_PARTITIONS)
    assert out.manifest["source_test"]["included_records"] == 0
    # corrupt the test file after the source manifest was written: still never read
    (root / local_path("test")).write_bytes(b"not a parquet file")
    assert pt.build_partitions(root, config()).manifest_bytes == out.manifest_bytes


def test_stable_under_source_row_reordering(tmp_path: Path) -> None:
    first = pt.build_partitions(project(tmp_path / "a"), config())
    second = pt.build_partitions(project(tmp_path / "b", train=train_rows()[::-1]), config())
    assert dict(first.jsonl) == dict(second.jsonl)
    assert first.partitions.reserve_question_ids == second.partitions.reserve_question_ids


def test_seed_revision_and_configuration_change_the_ranking(root: Path) -> None:
    base = pt.build_partitions(root, config())
    other = pt.build_partitions(root, config(seed="another-synthetic-seed"))
    assert ids(base, pt.TRAINING)[:3] == ids(other, pt.TRAINING)[:3]  # pilot is fixed
    assert ids(base, pt.TRAINING)[3:] != ids(other, pt.TRAINING)[3:] or ids(
        base, pt.CALIBRATION
    ) != ids(other, pt.CALIBRATION)
    fields = {
        "algorithm_version": pt.PARTITION_ALGORITHM,
        "seed": pt.PARTITION_SEED,
        "dataset_revision": REV,
        "configuration": "unfiltered.nocontext",
        "source_split": "train",
    }
    order = sorted((tq.ranking_digest(**fields, question_id=f"q{i}"), f"q{i}") for i in range(40))
    for name, value in (("dataset_revision", "f" * 40), ("configuration", "other.config")):
        changed = sorted(
            (tq.ranking_digest(**(fields | {name: value}), question_id=f"q{i}"), f"q{i}")
            for i in range(40)
        )
        assert [q for _, q in changed] != [q for _, q in order], name


def test_question_and_alias_text_do_not_affect_ranking(tmp_path: Path) -> None:
    base = pt.build_partitions(project(tmp_path / "a"), config())
    edited = [
        row(f"trn_{i}", f"Completely different wording {i * 7}?", [f"Other {i}", "Extra"])
        for i in range(TRAIN_ROWS)
    ]
    other = pt.build_partitions(project(tmp_path / "b", train=edited), config())
    for name in (pt.TRAINING, pt.CALIBRATION, pt.RESERVE):
        assert (
            base.manifest["partitions"][name]["ordered_question_ids_sha256"]
            == other.manifest["partitions"][name]["ordered_question_ids_sha256"]
        )


def test_ordered_and_membership_digests(root: Path) -> None:
    out = pt.build_partitions(root, config())
    for name in pt.WRITTEN_PARTITIONS:
        entry = out.manifest["partitions"][name]
        names = ids(out, name)
        assert (
            entry["ordered_question_ids_sha256"]
            == hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()
        )
        assert entry["membership_sha256"] == tq.question_ids_sha256(sorted(names))
    reserve = out.manifest["partitions"]["reserve"]
    assert reserve["local_output"] is None and reserve["count"] == 16


def test_question_key_is_conservative() -> None:
    assert pt.question_key("  The  CAFÉ\tquestion? ") == "the café question?"
    fullwidth = "".join(chr(0xFF00 + ord(c) - 0x20) for c in "full")
    assert pt.question_key(fullwidth) == "full"  # NFKC folds fullwidth forms
    assert pt.question_key("Paris?") != pt.question_key("Paris")
    assert pt.question_key("The capital") != pt.question_key("capital")
    import inspect_triviaqa

    nbsp, sharp_s, fi_ligature = chr(0xA0), chr(0xDF), chr(0xFB01)
    for text in (f"  A b{nbsp}C ", f"Stra{sharp_s}e?", f"{fi_ligature}ne", "x" + chr(10) + "y"):
        assert pt.question_key(text) == inspect_triviaqa.normalize_question(text)


@pytest.mark.parametrize(
    ("validation_question", "kind"),
    [
        ("Synthetic train question 4?", "exact"),
        ("  SYNTHETIC   train question 4? ", "normalized"),
    ],
)
def test_cross_partition_question_overlap_is_rejected(
    tmp_path: Path, validation_question: str, kind: str
) -> None:
    validation = [*validation_rows()[:-1], row("val_x", validation_question, ["X"])]
    root = project(tmp_path / kind, validation=validation)
    with pytest.raises(pt.PartitionError, match="no_cross_partition_overlap"):
        pt.build_partitions(root, config())


def test_within_partition_duplicate_question_is_rejected(tmp_path: Path) -> None:
    validation = [
        *validation_rows()[:-1],
        row("val_dup", "synthetic validation question 0?", ["Y"]),
    ]
    with pytest.raises(pt.PartitionError, match="no_within_partition_duplicates"):
        pt.build_partitions(project(tmp_path / "dup", validation=validation), config())


def test_unicode_line_separators_in_text_round_trip(tmp_path: Path) -> None:
    # U+2028, U+0085 and U+001C stay unescaped in canonical JSON but are line breaks
    # for str.splitlines; the JSONL reader must split on "\n" only.
    separators = "".join(chr(c) for c in (0x2028, 0x85, 0x1C))
    validation = [
        *validation_rows()[:-1],
        row("val_sep", f"Synthetic{separators} separated question?", ["Sep"]),
    ]
    root = project(tmp_path / "sep", validation=validation)
    outputs = pt.build_partitions(root, config())
    pt.write_partition_outputs(outputs)
    assert pt.verify_partitions(root, config())["verified"] is True
    data = outputs.paths()["final_test"].read_bytes()
    assert len(pt.jsonl_lines(data)) == VALIDATION_ROWS
    assert len(data.decode("utf-8").splitlines()) > VALIDATION_ROWS
    with pytest.raises(pt.PartitionError, match="newline"):
        pt.jsonl_lines(data[:-1])


def test_alias_sanitation_is_recorded(tmp_path: Path) -> None:
    train = train_rows()
    train[0] = row("trn_0", "Synthetic train question 0?", ["", "Answer 0", "!!"])
    train.append(row("trn_bad", "Synthetic unusable question?", ["?!"]))
    out = pt.build_partitions(project(tmp_path / "alias", train=train), config())
    report = out.manifest["source_load_reports"]["train"]
    assert report["rejected_records_by_reason"]["no_usable_alias"] == 1
    assert "trn_bad" not in set(out.partitions.reserve_question_ids)
    totals = [out.manifest["partitions"][n]["alias_sanitation"] for n in pt.ALL_PARTITIONS]
    assert sum(t["dropped_alias_count"] for t in totals) == 2
    assert sum(t["records_with_dropped_aliases"] for t in totals) == 1
    source = tq.load_triviaqa_split(root_manifest(tmp_path / "alias"), tmp_path / "alias", "train")
    example = next(e for e in source.examples if e.question_id == "trn_0")
    assert example.usable_aliases == ("Answer 0",)
    assert sorted(d.reason for d in example.dropped_aliases) == [
        "blank_alias",
        "normalizes_to_empty",
    ]
    assert all(e.usable_aliases for e in source.examples)


def test_too_few_records_and_count_expectations(root: Path) -> None:
    with pytest.raises(pt.PartitionError, match="non-pilot records"):
        pt.build_partitions(root, config(training_count=20, calibration_count=20))
    with pytest.raises(pt.PartitionError, match="reserve_count_expected"):
        pt.build_partitions(root, config(expected_reserve_count=99))
    with pytest.raises(pt.PartitionError, match="final_test_count_expected"):
        pt.build_partitions(root, config(expected_final_test_count=6))
    with pytest.raises(pt.PartitionError, match="pinned revision"):
        pt.build_partitions(root, config(expected_revision="f" * 40))
    with pytest.raises(pt.PartitionError):
        config(training_count=3)


def test_pilot_must_match_its_manifest_and_expectations(root: Path) -> None:
    with pytest.raises(pt.PartitionError, match="expectation"):
        pt.build_partitions(root, config(expected_pilot_ordered_sha256="0" * 64))
    path = root / "data/processed/triviaqa" / REV / "pilot_v1.jsonl"
    path.write_bytes(path.read_bytes().replace(b"Synthetic", b"Synthetik", 1))
    with pytest.raises(pt.PartitionError, match="pilot JSONL"):
        pt.build_partitions(root, config())


# --- outputs --------------------------------------------------------------------------------------


def test_jsonl_is_canonical_and_deterministic(root: Path) -> None:
    first = pt.build_partitions(root, config())
    second = pt.build_partitions(root, config())
    assert first.jsonl == second.jsonl and first.manifest_bytes == second.manifest_bytes
    for _, data in first.jsonl:
        for line in data.decode("utf-8").splitlines():
            assert tq.canonical_json(json.loads(line)) == line
    record = json.loads(dict(first.jsonl)["training"].decode().splitlines()[0])
    assert record["example"]["original_aliases"] and record["example"]["question_source"]
    assert record["origin"] == "pilot" and record["ranking_digest"] is None


def test_write_verify_and_mismatch_rejection(root: Path) -> None:
    outputs = pt.build_partitions(root, config())
    assert set(pt.write_partition_outputs(outputs).values()) == {"written"}
    assert set(pt.write_partition_outputs(outputs).values()) == {"unchanged"}
    assert pt.verify_partitions(root, config())["verified"] is True
    path = outputs.paths()["training"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(pt.PartitionError, match="differs"):
        pt.write_partition_outputs(outputs)
    assert pt.write_partition_outputs(outputs, rebuild=True)["training"] == "rebuilt"
    manifest = outputs.paths()["manifest"]
    manifest.write_bytes(manifest.read_bytes().replace(b"\n", b"\r\n"))
    assert pt.write_partition_outputs(outputs)["manifest"] == "unchanged"  # CRLF tolerated
    pt.verify_partitions(root, config())


@pytest.mark.parametrize("change", ["content", "order", "count", "manifest"])
def test_verify_catches_changes(root: Path, change: str) -> None:
    outputs = pt.build_partitions(root, config())
    pt.write_partition_outputs(outputs)
    paths = outputs.paths()
    lines = paths["calibration"].read_bytes().splitlines(keepends=True)
    if change == "content":
        paths["calibration"].write_bytes(b"".join(lines).replace(b"Answer", b"Answor", 1))
    elif change == "order":
        paths["calibration"].write_bytes(b"".join([lines[1], lines[0], *lines[2:]]))
    elif change == "count":
        paths["calibration"].write_bytes(b"".join(lines[:-1]))
    else:
        paths["manifest"].write_bytes(paths["manifest"].read_bytes().replace(b'"seed"', b'"sead"'))
    with pytest.raises(pt.PartitionError):
        pt.verify_partitions(root, config())
    if change != "manifest":
        entry = outputs.manifest["partitions"]["calibration"]
        with pytest.raises(pt.PartitionError):
            pt.check_jsonl(paths["calibration"].read_bytes(), "calibration", entry)


def test_atomic_write_leaves_nothing_on_failure(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs = pt.build_partitions(root, config())

    def fail(*_: Any) -> None:
        raise OSError("simulated failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        pt.write_partition_outputs(outputs)
    directory = outputs.paths()["training"].parent
    assert not directory.exists() or not any(directory.iterdir())
    assert not outputs.paths()["manifest"].exists()


def test_manifest_contains_no_protected_content(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    outputs = pt.build_partitions(root, config())
    text = outputs.manifest_bytes.decode("utf-8")
    for i in range(TRAIN_ROWS):
        assert f'trn_{i}"' not in text and f"Synthetic train question {i}?" not in text
        assert f'"Answer {i}"' not in text
    for i in range(VALIDATION_ROWS):
        assert f"val_{i}" not in text and f"Value {i}" not in text
    assert "Synthetic Value" not in text and "Synthetic Entity" not in text
    assert str(tmp_path) not in text and str(tmp_path).replace("\\", "/") not in text
    assert os.sep + "Users" + os.sep not in text
    for name in pt.WRITTEN_PARTITIONS:
        assert outputs.manifest["partitions"][name]["local_output"]["relative_path"].startswith(
            "data/processed/"
        )


# --- frozen experiment configuration -------------------------------------------------------------


def test_frozen_experiment_config_matches_the_code() -> None:
    from secondlook import correctness, fingerprint, generation, nli, prompting
    from secondlook.analysis import AnalysisConfig
    from secondlook.clustering import CLUSTERING_ALGORITHM_VERSION, EQUIVALENCE_RULE_VERSION

    frozen = pt.frozen_experiment_config()
    analysis = AnalysisConfig()
    primary, samples, nli_config = analysis.primary, analysis.sampling, analysis.nli
    g = frozen["primary_generation"]
    assert (g["model_id"], g["revision"]) == (generation.QWEN_MODEL_NAME, generation.QWEN_REVISION)
    assert (g["dtype"], g["max_new_tokens"], g["num_alternatives"]) == (
        primary.dtype,
        primary.max_new_tokens,
        primary.num_alternatives,
    )
    assert g["prompt_version"] == primary.prompt.prompt_version == prompting.CONCISE_SHORT_ANSWER_V1
    s = frozen["sampling"]
    assert s == {
        "num_samples": samples.num_samples,
        "seed": samples.seed,
        "temperature": samples.temperature,
        "top_p": samples.top_p,
        "top_k": samples.top_k,
        "repetition_penalty": samples.repetition_penalty,
        "max_new_tokens": samples.max_new_tokens,
    }
    n = frozen["nli"]
    assert (n["model_id"], n["revision"], n["dtype"]) == (
        nli.NLI_MODEL_ID,
        nli.NLI_REVISION,
        nli_config.dtype,
    )
    assert n["equivalence_rule_version"] == EQUIVALENCE_RULE_VERSION
    assert n["clustering_algorithm_version"] == CLUSTERING_ALGORITHM_VERSION
    assert frozen["analysis_pipeline_version"] == fingerprint.ANALYSIS_PIPELINE_VERSION
    assert frozen["correctness"]["policy_version"] == correctness.POLICY_VERSION
    assert frozen["token_statistics"]["next_token_alternatives"] == primary.num_alternatives
    features = frozen["features"]
    assert "entity_surprisal" in features["deferred"]
    assert "entity_surprisal" not in features["candidate_inputs"]
    assert len(features["candidate_inputs"]) == 7 and features["final_subset_selected"] is False
    json.dumps(frozen, allow_nan=False)


def test_module_imports_no_model_or_network_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import secondlook.datasets.partitions\n"
            "for name in ('torch', 'transformers', 'duckdb', 'socket', 'secondlook.generation'):\n"
            "    assert name not in sys.modules, name\n",
        ],
        cwd=REPOSITORY / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_validation_split_parquet_is_required(tmp_path: Path) -> None:
    root = project(tmp_path / "root")
    write_parquet(root / local_path("validation"), validation_rows()[:2])
    with pytest.raises(tq.TriviaQAError):
        pt.build_partitions(root, config())
