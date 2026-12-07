"""Tests for secondlook.combiner_selection.

All records here are SYNTHETIC: invented question IDs ("synqid...") and random feature
values. No ledger, partition file, dataset text or real result is read.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.metrics import log_loss as sklearn_log_loss

from secondlook import combiner as cb
from secondlook import combiner_selection as cs
from secondlook.correctness import POLICY_VERSION, assess_answer_correctness
from secondlook.datasets.triviaqa import canonical_json, question_ids_sha256
from secondlook.evaluation import tie_aware_auroc
from secondlook.partition_evaluation import FIELDS, PartitionEvaluation, PartitionEvaluationError

SYNTHETIC_RUN = "5" * 64
FROZEN_PROTOCOL_ID = "b478f7a0608e83bb4aa404fd33fb79bd0a21659c6c458a7e4a49dde09e6231c4"
ANSWERS = {"correct": "Zorblax", "ambiguous": "Zorblax Prime", "incorrect": "Quorvane"}
ALIASES = ["Zorblax"]


# --- synthetic data -----------------------------------------------------------------------------


def synthetic_values(rng: np.random.Generator, target: int) -> dict[str, Any]:
    """SYNTHETIC feature values; the token inputs shift with the target."""
    share = float(rng.choice([0.2, 0.4, 0.6, 0.8, 1.0]))
    negative_p10 = float(0.4 + 0.6 * target + rng.random())
    return {
        "mean_nll": float(0.3 + 0.5 * target + rng.random()),
        "logprob_p10": -negative_p10,
        "negative_logprob_p10": negative_p10,
        "mean_token_entropy": float(0.5 + 0.3 * target + rng.random()),
        "answer_token_count": int(rng.integers(1, 9)),
        "minimum_selected_probability_diagnostic": float(rng.random()),
        "sample_semantic_entropy": float(rng.random()),
        "dominant_cluster_share": share,
        "semantic_disagreement": 1.0 - share,
        "cluster_count": int(rng.integers(1, 6)),
    }


def synthetic_targets(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(rng.random() < 0.6) for _ in range(n)]


def synthetic_data(n: int = 60, seed: int = 0) -> cs.TrainingData:
    rng = np.random.default_rng(seed + 1)
    records = []
    for i, target in enumerate(synthetic_targets(n, seed)):
        values = synthetic_values(rng, target)
        records.append(
            cs.EligibleRecord(
                i, f"synqid{i:04d}", target, tuple(float(values[k]) for k in cs.ALL_INPUTS)
            )
        )
    return cs.TrainingData.from_records(SYNTHETIC_RUN, records, {})


def synthetic_evaluation(
    run_id: str, ordinal: int, label: str, values: Mapping[str, Any] | None
) -> PartitionEvaluation:
    """A SYNTHETIC ledger record built with the real record type and correctness policy."""
    qid = f"synqid{ordinal:04d}"
    fields: dict[str, Any] = dict.fromkeys(FIELDS)
    fields |= {
        "primary_generation_seconds": 0.1,
        "sampling_seconds": 0.1,
        "nli_seconds": 0.1,
        "clustering_seconds": 0.0,
        "total_seconds": 0.3,
    }
    common: dict[str, Any] = {
        "evaluation_run_id": run_id,
        "partition": "training",
        "ordinal": ordinal,
        "question_id": qid,
        "analysis_id": f"{ordinal:064x}",
        "correctness_policy_version": POLICY_VERSION,
    }
    if label == "cant_tell":
        return PartitionEvaluation(
            **common,
            analysis_status="cant_tell",
            failed_stage="primary_generation",
            failure_reason_code="empty_primary_answer",
            correctness_label=None,
            binary_target=None,
            ambiguity_reason=None,
            assessment_json=None,
            fields=tuple((name, fields[name]) for name in FIELDS),
        )
    assert values is not None
    fields |= dict(values) | {
        "max_vocab_tail_probability_mass": 0.0,
        "primary_relationship": "in_largest_cluster",
        "primary_equivalent_sample_count": 5,
        "primary_matches_largest_cluster": True,
        "primary_is_truncated": False,
        "truncated_sample_count": 0,
    }
    assessment = assess_answer_correctness(ANSWERS[label], ALIASES)
    assert assessment.label == label
    return PartitionEvaluation(
        **common,
        analysis_status="complete",
        failed_stage=None,
        failure_reason_code=None,
        correctness_label=label,
        binary_target={"correct": 0, "incorrect": 1}.get(label),
        ambiguity_reason=assessment.ambiguity_reason,
        assessment_json=canonical_json(assessment.to_dict()),
        fields=tuple((name, fields[name]) for name in FIELDS),
    )


def synthetic_ledger(
    run_id: str = SYNTHETIC_RUN,
    determinate: int = 60,
    ambiguous: int = 3,
    cant_tell: int = 1,
    seed: int = 0,
) -> tuple[list[PartitionEvaluation], cs.TrainingExpectation]:
    rng = np.random.default_rng(seed + 1)
    labels = ["correct" if t == 0 else "incorrect" for t in synthetic_targets(determinate, seed)]
    for position in range(ambiguous):
        labels.insert(7 * position + 3, "ambiguous")
    for position in range(cant_tell):
        labels.insert(11 * position + 5, "cant_tell")
    evaluations = []
    for ordinal, label in enumerate(labels):
        target = 1 if label == "incorrect" else 0
        values = None if label == "cant_tell" else synthetic_values(rng, target)
        evaluations.append(synthetic_evaluation(run_id, ordinal, label, values))
    ids = [e.question_id for e in evaluations]
    counts = {name: labels.count(name) for name in ("correct", "ambiguous", "incorrect")}
    expectation = cs.TrainingExpectation(
        run_id=run_id,
        record_count=len(labels),
        ordered_question_ids_sha256=question_ids_sha256(ids),
        membership_sha256=question_ids_sha256(sorted(ids)),
        label_counts=counts | {"cant_tell": cant_tell},
    )
    return evaluations, expectation


def with_target(data: cs.TrainingData, index: int, target: int) -> cs.TrainingData:
    records = list(data.records)
    records[index] = cs.EligibleRecord(
        records[index].ordinal, records[index].question_id, target, records[index].values
    )
    return cs.TrainingData.from_records(data.run_id, records, data.label_counts)


# --- protocol -----------------------------------------------------------------------------------


def test_protocol_is_frozen() -> None:
    assert cs.protocol_id() == cs.FROZEN_PROTOCOL_ID == FROZEN_PROTOCOL_ID
    assert cs.check_protocol() == FROZEN_PROTOCOL_ID
    definition = cs.protocol_definition()
    assert definition["folds"] == {
        "algorithm": "sha256_label_stratified_folds_v1",
        "seed": "secondlook-combiner-selection-v1",
        "outer": 5,
        "inner": 5,
        "stratify_by": "binary_target",
    }
    assert definition["model"]["c_grid"] == [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    assert definition["bootstrap"]["resamples"] == 2000
    assert definition["decision"]["min_delta_auroc"] == 0.005
    assert definition["training_input"]["label_counts"] == {
        "correct": 2193,
        "ambiguous": 229,
        "incorrect": 5578,
        "cant_tell": 0,
    }
    assert definition["methods"]["complexity_order"] == list(cb.METHODS)


def test_protocol_change_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "MIN_AUROC_GAIN", 0.004)
    with pytest.raises(cs.SelectionError, match="frozen"):
        cs.check_protocol()


def test_pairs_cover_every_simpler_method() -> None:
    assert cs.PAIRS == (
        ("combined", "single_feature"),
        ("combined", "semantic_only"),
        ("combined", "token_only"),
        ("token_only", "single_feature"),
        ("token_only", "semantic_only"),
        ("semantic_only", "single_feature"),
    )


# --- partition refusal and training input ----------------------------------------------------


@pytest.mark.parametrize(
    "partition", ["calibration", "final_test", "reserve", "source_test", "test", "", None]
)
def test_non_training_partitions_are_refused(partition: Any) -> None:
    with pytest.raises(cs.SelectionError, match="may not be used"):
        cs.require_training_partition(partition)


@pytest.mark.parametrize("partition", ["reserve", "source_test"])
def test_refused_partition_ledger_records_cannot_exist(partition: str) -> None:
    record = synthetic_evaluation(
        SYNTHETIC_RUN, 0, "correct", synthetic_values(np.random.default_rng(0), 0)
    )
    data = record.to_dict() | {"partition": partition}
    with pytest.raises(PartitionEvaluationError, match="may not be evaluated"):
        PartitionEvaluation.from_dict(data)


def test_calibration_ledger_records_exist_but_are_never_selection_input() -> None:
    # Since D40 calibration records can exist (written only by run_triviaqa_calibration);
    # combiner selection still refuses them.
    record = synthetic_evaluation(
        SYNTHETIC_RUN, 0, "correct", synthetic_values(np.random.default_rng(0), 0)
    )
    calibration = PartitionEvaluation.from_dict(record.to_dict() | {"partition": "calibration"})
    assert calibration.partition == "calibration"
    with pytest.raises(cs.SelectionError, match="may not be used"):
        cs.require_training_partition(calibration.partition)


def test_final_test_ledger_records_are_never_selection_input() -> None:
    # Since D42 final-test records can exist (written only by run_triviaqa_final_test after
    # authorization); combiner selection still refuses them.
    record = synthetic_evaluation(
        SYNTHETIC_RUN, 0, "correct", synthetic_values(np.random.default_rng(0), 0)
    )
    final = PartitionEvaluation.from_dict(record.to_dict() | {"partition": "final_test"})
    with pytest.raises(cs.SelectionError, match="may not be used"):
        cs.require_training_partition(final.partition)


def run_config(expectation: cs.TrainingExpectation, **changes: Any) -> dict[str, Any]:
    partition = {
        "partition": "training",
        "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
        "membership_sha256": expectation.membership_sha256,
    }
    config = {
        "partition": partition | changes.pop("partition", {}),
        "record_limit": None,
        "correctness_policy_version": POLICY_VERSION,
    }
    return config | changes


def test_training_run_checks() -> None:
    _, expectation = synthetic_ledger()
    status = {"completed": True, "expected_count": expectation.record_count}
    cs.check_training_run(run_config(expectation), status, expectation)
    bad: list[tuple[Any, Any, str]] = [
        (None, status, "not in the ledger"),
        (run_config(expectation, partition={"partition": "calibration"}), status, "may not"),
        (run_config(expectation, partition={"partition": "final_test"}), status, "may not"),
        (run_config(expectation), {"completed": False, "expected_count": 64}, "not complete"),
        (run_config(expectation, record_limit=5), status, "smoke"),
        (run_config(expectation, correctness_policy_version="exact_v1"), status, "policy"),
        (
            run_config(expectation, partition={"ordered_question_ids_sha256": "0" * 64}),
            status,
            "partition identity",
        ),
    ]
    for config, state, match in bad:
        with pytest.raises(cs.SelectionError, match=match):
            cs.check_training_run(config, state, expectation)


def test_manifest_training_entry_only() -> None:
    _, expectation = synthetic_ledger()
    entry = {
        "count": expectation.record_count,
        "ordered_question_ids_sha256": expectation.ordered_question_ids_sha256,
        "membership_sha256": expectation.membership_sha256,
    }
    manifest = {
        "partition_config": {"partition_version": "triviaqa_partitions_v1"},
        "partitions": {"training": entry},
    }
    assert cs.training_manifest_entry(manifest, expectation) == entry
    swapped = {**manifest, "partitions": {"training": {**entry, "membership_sha256": "1" * 64}}}
    with pytest.raises(cs.SelectionError, match="training entry"):
        cs.training_manifest_entry(swapped, expectation)
    with pytest.raises(cs.SelectionError, match="triviaqa_partitions_v1"):
        cs.training_manifest_entry({**manifest, "partition_config": {}}, expectation)


def test_eligible_records_exclude_ambiguous_and_cant_tell() -> None:
    evaluations, expectation = synthetic_ledger()
    data = cs.eligible_training_data(evaluations, expectation)
    labels = {e.ordinal: e.correctness_label for e in evaluations}
    assert data.targets.size == 60
    assert all(labels[int(o)] in ("correct", "incorrect") for o in data.ordinals)
    assert dict(data.label_counts) == dict(expectation.label_counts)
    assert data.targets.tolist() == [
        1 if labels[int(o)] == "incorrect" else 0 for o in data.ordinals
    ]
    row = data.records[0]
    original = next(e for e in evaluations if e.ordinal == row.ordinal).field_map
    assert row.values == tuple(float(original[name]) for name in cs.ALL_INPUTS)
    assert cs.eligible_training_data(list(reversed(evaluations)), expectation).eligible_digest == (
        data.eligible_digest
    )


def _replace_field(evaluation: PartitionEvaluation, **values: Any) -> PartitionEvaluation:
    data = evaluation.to_dict()
    data["fields"] = data["fields"] | values
    return PartitionEvaluation.from_dict(data)


def test_eligible_data_integrity_failures() -> None:
    evaluations, expectation = synthetic_ledger()
    first = next(i for i, e in enumerate(evaluations) if e.binary_target is not None)

    def edit(**values: Any) -> Callable[[list[PartitionEvaluation]], list[PartitionEvaluation]]:
        return lambda e: [*e[:first], _replace_field(e[first], **values), *e[first + 1 :]]

    cases: list[tuple[Callable[[list[PartitionEvaluation]], Any], str]] = [
        (lambda e: e[:-1], "expected number"),
        (edit(mean_nll=None), "missing"),
        (edit(mean_nll=True), "missing or not a number"),
        (edit(semantic_disagreement=0.123), "semantic_disagreement"),
        (edit(negative_logprob_p10=9.0), "negative_logprob_p10"),
        (edit(answer_token_count=2.5), "integer"),
        (edit(answer_token_count=0), "at least 1"),
        (edit(cluster_count=6), "five-sample"),
    ]
    for change, match in cases:
        with pytest.raises(cs.SelectionError, match=match):
            cs.eligible_training_data(change(list(evaluations)), expectation)
    moved = PartitionEvaluation.from_dict(
        evaluations[first].to_dict() | {"evaluation_run_id": "6" * 64}
    )
    with pytest.raises(cs.SelectionError, match="different run"):
        cs.eligible_training_data(
            [*evaluations[:first], moved, *evaluations[first + 1 :]], expectation
        )
    wrong_counts = cs.TrainingExpectation(
        **(expectation.to_dict() | {"label_counts": {**expectation.label_counts, "ambiguous": 2}})
    )
    with pytest.raises(cs.SelectionError, match="label counts"):
        cs.eligible_training_data(evaluations, wrong_counts)
    wrong_ids = cs.TrainingExpectation(
        **(expectation.to_dict() | {"ordered_question_ids_sha256": "7" * 64})
    )
    with pytest.raises(cs.SelectionError, match="training partition"):
        cs.eligible_training_data(evaluations, wrong_ids)


# --- folds --------------------------------------------------------------------------------------


def test_eligible_values_must_be_finite_floats() -> None:
    good = synthetic_data(10).records[0]
    values: tuple[Any, ...]
    for values in ((float("nan"),) * 8, (1,) * 8, (1.0,) * 7):
        bad = cs.EligibleRecord(0, "synqid9999", 0, values)
        with pytest.raises(cs.SelectionError, match="finite floats"):
            cs.TrainingData.from_records(SYNTHETIC_RUN, [bad], {})
    with pytest.raises(cs.SelectionError, match="0 or 1"):
        cs.TrainingData.from_records(
            SYNTHETIC_RUN, [cs.EligibleRecord(0, "synqid9999", 2, good.values)], {}
        )
    with pytest.raises(cs.SelectionError, match="repeat"):
        cs.TrainingData.from_records(SYNTHETIC_RUN, [good, good], {})


def test_folds_are_deterministic_stratified_and_order_free() -> None:
    data = synthetic_data(83)
    folds = cs.outer_folds(data)
    assert np.array_equal(folds, cs.outer_folds(data))
    for label in (0, 1):
        sizes = np.bincount(folds[data.targets == label], minlength=5)
        assert sizes.max() - sizes.min() <= 1
    order = list(reversed(range(83)))
    shuffled = cs.assign_folds(
        [data.question_ids[i] for i in order],
        data.targets[order],
        run_id=data.run_id,
        k=5,
        level="outer",
    )
    assert np.array_equal(shuffled, folds[order])
    inner = cs.assign_folds(
        data.question_ids, data.targets, run_id=data.run_id, k=5, level="inner", outer_fold=0
    )
    other_run = cs.assign_folds(
        data.question_ids, data.targets, run_id="9" * 64, k=5, level="outer"
    )
    assert not np.array_equal(inner, folds) and not np.array_equal(other_run, folds)


def test_folds_depend_only_on_ids_and_targets() -> None:
    data = synthetic_data(60, seed=0)
    other = synthetic_data(60, seed=5)
    same_targets = cs.TrainingData.from_records(
        data.run_id,
        [
            cs.EligibleRecord(r.ordinal, r.question_id, r.target, o.values)
            for r, o in zip(data.records, other.records, strict=True)
        ],
        {},
    )
    assert np.array_equal(cs.outer_folds(data), cs.outer_folds(same_targets))


def test_fold_arguments_are_checked() -> None:
    with pytest.raises(cs.SelectionError, match="fewer than 5"):
        cs.assign_folds(
            ["a", "b", "c", "d", "e", "f"], [0, 0, 0, 0, 0, 1], run_id="r", k=5, level="outer"
        )
    with pytest.raises(cs.SelectionError, match="outer"):
        cs.assign_folds(["a"], [0], run_id="r", k=5, level="inner")
    with pytest.raises(cs.SelectionError, match="unique"):
        cs.assign_folds(["a", "a"], [0, 1], run_id="r", k=1, level="outer")


# --- inner selection and tie-breaking ------------------------------------------------------------


def score(features: tuple[str, ...], c: float, loss: float) -> cs.CandidateScore:
    return cs.CandidateScore(features, c, (loss,), loss)


def test_tie_breaking_prefers_smaller_c_then_earlier_input() -> None:
    nll, entropy = ("mean_nll",), ("mean_token_entropy",)
    assert cs.choose_candidate([score(nll, 1.0, 0.5), score(nll, 0.1, 0.5)]).c == 0.1
    assert cs.choose_candidate([score(nll, 1.0, 0.5), score(nll, 0.1, 0.5 + 5e-13)]).c == 0.1
    assert cs.choose_candidate([score(nll, 1.0, 0.5), score(nll, 0.1, 0.5 + 1e-9)]).c == 1.0
    tied = [score(entropy, 0.1, 0.4), score(nll, 0.1, 0.4)]
    assert cs.choose_candidate(tied).features == nll
    across = [score(nll, 1.0, 0.4), score(entropy, 0.01, 0.4)]
    assert cs.choose_candidate(across) == across[1]
    assert cs.choose_candidate(list(reversed(across))) == across[1]
    with pytest.raises(cs.SelectionError):
        cs.choose_candidate([])


class Recorder:
    """Wraps the real fit and remembers every matrix it was given."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any, tuple[str, ...], float]] = []

    def __call__(
        self, values: Any, targets: Any, features: Sequence[str], c: float
    ) -> cb.FittedCombiner:
        self.calls.append((np.array(values), np.array(targets), tuple(features), c))
        return cb.fit_combiner(values, targets, features, c)


def test_inner_selection_fits_only_inner_training_rows() -> None:
    data = synthetic_data(60)
    rows = np.arange(0, 60, 2)
    folds = np.arange(rows.size) % 3
    recorder = Recorder()
    cs.inner_select(data, rows, cb.METHOD_INPUTS[cb.TOKEN], folds, 3, recorder)
    assert len(recorder.calls) == 3 * len(cb.C_GRID)
    columns = data.columns(cb.TOKEN_INPUTS)
    for index, (values, _, _, _) in enumerate(recorder.calls):
        expected = data.matrix[np.ix_(rows[folds != index % 3], columns)]
        assert np.array_equal(values, expected)


# --- nested out-of-fold predictions ---------------------------------------------------------------


@pytest.fixture(scope="module")
def nested() -> tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]]:
    data = synthetic_data(60)
    outer = cs.outer_folds(data)
    return data, outer, {m: cs.nested_oof(data, m, outer) for m in (cb.COMBINED, cb.SINGLE)}


def test_every_record_gets_one_prediction_from_a_model_that_never_saw_it(
    nested: tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]],
) -> None:
    data, outer, results = nested
    everything = {int(o) for o in data.ordinals}
    for result in results.values():
        assert np.all(np.isfinite(result.risk))
        tested: list[int] = []
        for fold in result.folds:
            assert not fold.train_ordinals & set(fold.test_ordinals)
            assert fold.train_ordinals | set(fold.test_ordinals) == everything
            assert set(fold.test_ordinals) == {
                int(o) for o in data.ordinals[outer == fold.outer_fold]
            }
            tested.extend(fold.test_ordinals)
        assert sorted(tested) == sorted(everything)


def test_scaling_uses_only_each_outer_training_fold(
    nested: tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]],
) -> None:
    data, outer, results = nested
    columns = data.columns(cb.CANDIDATE_INPUTS)
    for fold in results[cb.COMBINED].folds:
        rows = outer != fold.outer_fold
        np.testing.assert_allclose(
            fold.parameters["mean"], data.matrix[np.ix_(rows, columns)].mean(axis=0), rtol=1e-12
        )
        np.testing.assert_allclose(
            fold.parameters["scale"], data.matrix[np.ix_(rows, columns)].std(axis=0), rtol=1e-12
        )


def test_held_out_rows_do_not_affect_their_fold_model(
    nested: tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]],
) -> None:
    data, outer, results = nested
    held_out = set(np.flatnonzero(outer == 0).tolist())
    changed = cs.TrainingData.from_records(
        data.run_id,
        [
            cs.EligibleRecord(r.ordinal, r.question_id, r.target, tuple(v * 1000 for v in r.values))
            if i in held_out
            else r
            for i, r in enumerate(data.records)
        ],
        {},
    )
    for method in (cb.COMBINED, cb.SINGLE):
        before = results[method].folds[0]
        after = cs.nested_oof(changed, method, outer).folds[0]
        assert after.parameters == before.parameters
        assert after.selection.chosen == before.selection.chosen


def test_a_records_own_label_never_changes_its_prediction(
    nested: tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]],
) -> None:
    data, outer, results = nested
    for index in (0, 42):
        flipped = with_target(data, index, 1 - int(data.targets[index]))
        for method in (cb.COMBINED, cb.SINGLE):
            again = cs.nested_oof(flipped, method, outer)
            assert again.risk[index] == results[method].risk[index]


def test_single_feature_baseline_never_uses_the_diagnostic(
    nested: tuple[cs.TrainingData, Any, dict[str, cs.MethodOOF]],
) -> None:
    _, _, results = nested
    for fold in results[cb.SINGLE].folds:
        assert len(fold.selection.scores) == len(cb.CANDIDATE_INPUTS) * len(cb.C_GRID)
        assert {s.features for s in fold.selection.scores} == {
            (name,) for name in cb.CANDIDATE_INPUTS
        }


# --- metrics ------------------------------------------------------------------------------------


def test_metrics_match_reference_implementations() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(200) < 0.6).astype(np.int64)
    risk = np.round(rng.random(200), 1)  # many ties
    assert math.isclose(cs.auroc(y, risk), roc_auc_score(y, risk), rel_tol=1e-12)
    reference = tie_aware_auroc(risk.tolist(), (y == 1).tolist())
    assert reference is not None and math.isclose(cs.auroc(y, risk), reference, rel_tol=1e-12)
    risk = rng.random(200)
    assert math.isclose(
        cs.log_loss(y, risk), sklearn_log_loss(y, risk, labels=[0, 1]), rel_tol=1e-12
    )
    assert math.isclose(
        cs.brier_score(y, risk), brier_score_loss(y, risk, pos_label=1), rel_tol=1e-12
    )
    assert 0.0 <= cs.average_precision(y, risk) <= 1.0
    with pytest.raises(cs.SelectionError, match="both classes"):
        cs.auroc(np.zeros(5, dtype=np.int64), np.arange(5.0))
    with pytest.raises(cs.SelectionError, match="finite"):
        cs.log_loss(y, np.full(200, np.nan))


def test_selective_accuracy_orders_by_risk_then_ordinal() -> None:
    y = np.array([1, 0, 0, 1, 0], dtype=np.int64)
    risk = np.array([0.1, 0.1, 0.5, 0.9, 0.2])
    ordinals = np.arange(5, dtype=np.int64)
    rows = cs.selective_accuracy(y, risk, ordinals, (0.2, 0.4, 1.0))
    assert rows == [
        {"coverage": 0.2, "kept": 1, "accuracy": 0.0},
        {"coverage": 0.4, "kept": 2, "accuracy": 0.5},
        {"coverage": 1.0, "kept": 5, "accuracy": 0.6},
    ]


# --- bootstrap, improvement rule and selection ---------------------------------------------------


def test_bootstrap_seed_is_fixed() -> None:
    assert cs.BOOTSTRAP_SEED_NAME == "secondlook-combiner-bootstrap-v1"
    assert cs.bootstrap_seed() == 8146148801177782764


def bootstrap_inputs() -> tuple[Any, dict[str, Any]]:
    rng = np.random.default_rng(11)
    y = (rng.random(300) < 0.6).astype(np.int64)
    noise = rng.random(300)
    return y, {
        cb.SINGLE: noise,
        cb.SEMANTIC: noise.copy(),
        cb.TOKEN: 0.7 * y + 0.6 * rng.random(300),
        cb.COMBINED: 0.9 * y + 0.4 * rng.random(300),
    }


def test_paired_bootstrap_is_deterministic_and_paired() -> None:
    y, risks = bootstrap_inputs()
    first = cs.paired_bootstrap(y, risks, cs.PAIRS, 200)
    assert first == cs.paired_bootstrap(y, risks, cs.PAIRS, 200)
    identical = first[(cb.SEMANTIC, cb.SINGLE)]
    assert identical.delta_auroc == 0.0 and identical.delta_auroc_ci == (0.0, 0.0)
    assert identical.improves is False
    better = first[(cb.TOKEN, cb.SINGLE)]
    assert better.delta_auroc > 0.2 and better.delta_auroc_ci[0] > 0 and better.improves
    assert better.delta_log_loss < 0
    assert set(first) == set(cs.PAIRS)


@pytest.mark.parametrize(
    ("delta", "lower", "loss", "expected"),
    [
        (0.005, 1e-9, 0.0, True),
        (0.02, 0.01, -0.1, True),
        (0.004999999, 0.01, -0.1, False),
        (0.01, 0.0, -0.1, False),
        (0.01, -0.001, -0.1, False),
        (0.01, 0.001, 1e-12, False),
    ],
)
def test_useful_improvement_rule(delta: float, lower: float, loss: float, expected: bool) -> None:
    assert cs.useful_improvement(delta, lower, loss) is expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1])
def test_useful_improvement_needs_finite_floats(bad: Any) -> None:
    with pytest.raises(cs.SelectionError):
        cs.useful_improvement(bad, 0.01, -0.1)


def all_improvement_maps() -> list[dict[tuple[str, str], bool]]:
    return [
        dict(zip(cs.PAIRS, flags, strict=True))
        for flags in itertools.product((False, True), repeat=len(cs.PAIRS))
    ]


def oracle(improves: Mapping[tuple[str, str], bool]) -> str:
    """Independent statement of the rule: scan from the most complex method downward."""
    for method in reversed(cb.METHODS):
        simpler = cb.METHODS[: cb.METHODS.index(method)]
        if all(improves[(method, s)] for s in simpler):
            return method
    raise AssertionError("S1 is always justified")


@pytest.mark.parametrize("improves", all_improvement_maps())
def test_selection_rule_for_every_combination(improves: dict[tuple[str, str], bool]) -> None:
    selected = cs.select_method(improves)
    assert selected == oracle(improves)
    assert cs.select_method(dict(reversed(list(improves.items())))) == selected
    position = cb.METHODS.index(selected)
    assert all(improves[(selected, s)] for s in cb.METHODS[:position])
    for more_complex in cb.METHODS[position + 1 :]:
        simpler = cb.METHODS[: cb.METHODS.index(more_complex)]
        assert not all(improves[(more_complex, s)] for s in simpler)
    combined_wins = all(improves[(cb.COMBINED, s)] for s in cb.METHODS[:3])
    assert (selected == cb.COMBINED) is combined_wins


def test_selection_rule_named_cases() -> None:
    none = dict.fromkeys(cs.PAIRS, False)
    assert cs.select_method(none) == cb.SINGLE
    assert cs.select_method(none | {(cb.SEMANTIC, cb.SINGLE): True}) == cb.SEMANTIC
    # token beats S1 but not semantic-only, and semantic-only does not beat S1: stay simple
    assert cs.select_method(none | {(cb.TOKEN, cb.SINGLE): True}) == cb.SINGLE
    token = none | {(cb.TOKEN, cb.SINGLE): True, (cb.TOKEN, cb.SEMANTIC): True}
    assert cs.select_method(token) == cb.TOKEN
    # combined beats S1 and semantic-only but not token-only: token-only
    partial = token | {(cb.COMBINED, cb.SINGLE): True, (cb.COMBINED, cb.SEMANTIC): True}
    assert cs.select_method(partial) == cb.TOKEN
    assert cs.select_method(partial | {(cb.COMBINED, cb.TOKEN): True}) == cb.COMBINED
    assert cs.select_method(dict.fromkeys(cs.PAIRS, True)) == cb.COMBINED


def test_selection_needs_every_pair_as_a_bool() -> None:
    with pytest.raises(cs.SelectionError):
        cs.select_method(dict(list(dict.fromkeys(cs.PAIRS, True).items())[:-1]))
    with pytest.raises(cs.SelectionError):
        not_bools: dict[tuple[str, str], Any] = dict.fromkeys(cs.PAIRS, 1)
        cs.select_method(not_bools)


# --- whole protocol on synthetic data -----------------------------------------------------------


@pytest.fixture(scope="module")
def selection() -> cs.SelectionResult:
    return cs.run_selection(synthetic_data(60), protocol=cs.protocol_id(), resamples=100)


def test_run_selection_outputs(selection: cs.SelectionResult) -> None:
    summary = selection.summary()
    text = json.dumps(summary)
    assert not any(qid in text for qid in selection.data.question_ids)
    assert summary["decision"]["selected_method"] == cs.select_method(
        {pair: c.improves for pair, c in selection.comparisons.items()}
    )
    assert summary["decision"]["combined_adds_useful_value"] is (
        summary["decision"]["selected_method"] == cb.COMBINED
    )
    assert set(summary["methods"]) == {*cb.METHODS, cb.DIAGNOSTIC}
    assert set(selection.artifacts) == set(cb.METHODS)
    for method, data in selection.artifacts.items():
        checked = cb.validate_artifact(data, expected_protocol_id=cs.protocol_id())
        assert checked["method"] == method
        assert checked["eligible_data_digest"] == selection.data.eligible_digest
        assert summary["final_models"][method]["artifact_sha256"] == checked["artifact_sha256"]
    rows = selection.oof_rows()
    assert len(rows) == 60 and all(set(r["risk"]) == set(summary["methods"]) for r in rows)
    sizes = summary["outer_fold_sizes"]
    assert sum(s["correct"] + s["incorrect"] for s in sizes) == 60


def test_run_selection_is_deterministic(selection: cs.SelectionResult) -> None:
    again = cs.run_selection(synthetic_data(60), protocol=cs.protocol_id(), resamples=100)
    assert again.summary() == selection.summary()
    assert again.oof_rows() == selection.oof_rows()
