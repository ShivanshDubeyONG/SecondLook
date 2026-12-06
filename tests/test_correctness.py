"""Tests for secondlook.correctness (policy exact_with_forward_containment_ambiguity_v1).

Every alias and answer here is SYNTHETIC and invented for these tests.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from secondlook import correctness as cp
from secondlook import matching_sensitivity as ms
from secondlook.matching import MatchingError, match_answer_aliases

REPOSITORY = Path(__file__).resolve().parents[1]


def assess(prediction: str, *aliases: str) -> cp.CorrectnessAssessment:
    return cp.assess_answer_correctness(prediction, list(aliases))


def test_exact_match_is_correct() -> None:
    a = assess("The Zorvin!", "quell", "zorvin")
    assert a.label == cp.CORRECT and a.ambiguity_reason is None and a.containment is None
    assert a.evidence == cp.CorrectnessEvidence("exact_match", 1, "zorvin", "zorvin", (0, 1))
    assert a.exact == match_answer_aliases("The Zorvin!", ["quell", "zorvin"])
    assert a.is_determinate and cp.binary_target(a.label) == 0


def test_exact_alias_has_priority_over_an_earlier_containment_alias() -> None:
    a = assess("zorvin quell", "zorvin", "Zorvin-Quell")
    assert a.label == cp.CORRECT and a.evidence.alias_index == 1
    assert a.evidence.alias_original == "Zorvin-Quell"


def test_forward_containment_is_ambiguous() -> None:
    a = assess("It was Captain Zorvin Quell indeed", "Zorvin Quell")
    assert a.label == cp.AMBIGUOUS
    assert a.ambiguity_reason == "forward_containment_without_exact_match"
    assert a.containment == cp.ForwardContainmentCheck(True, 0, (3, 5))
    assert a.evidence.kind == "forward_whole_token_containment"
    assert a.evidence.alias_normalized == "zorvin quell" and a.evidence.token_span == (3, 5)
    assert not a.is_determinate and cp.binary_target(a.label) is None


def test_reverse_only_containment_is_incorrect() -> None:
    a = assess("Quell", "Zorvin Quell Station")
    assert a.label == cp.INCORRECT and a.evidence.kind == "no_match"
    assert a.containment == cp.ForwardContainmentCheck(False, None, None)
    assert cp.binary_target(a.label) == 1


def test_symmetric_only_case_remains_incorrect() -> None:
    # symmetric (and guarded) containment would accept this; the policy must not
    aliases = ["Quell Zorvin Station"]
    assert ms.evaluate_rule(ms.SYMMETRIC, "Zorvin Station", aliases).matched
    assert ms.evaluate_rule(ms.GUARDED, "Zorvin Station", aliases).matched
    assert cp.assess_answer_correctness("Zorvin Station", aliases).label == cp.INCORRECT


def test_non_contiguous_tokens_are_incorrect() -> None:
    assert assess("zorvin big quell", "zorvin quell").label == cp.INCORRECT


def test_substring_inside_a_token_is_incorrect() -> None:
    assert assess("zorvinquell", "zorvin").label == cp.INCORRECT
    assert assess("superzorvin", "zorvin").label == cp.INCORRECT


@pytest.mark.parametrize("prediction", ["", "   ", "the", "An", "...", "!?"])
def test_empty_normalized_prediction_is_incorrect(prediction: str) -> None:
    a = assess(prediction, "zorvin", "the zorvin")
    assert a.label == cp.INCORRECT and a.exact.normalized_prediction == ""


def test_alias_order_first_forward_alias_is_reported() -> None:
    a = assess("quell zorvin tarn", "nope", "tarn", "quell")
    assert a.label == cp.AMBIGUOUS and a.evidence.alias_index == 1
    assert a.evidence.token_span == (2, 3)
    assert [x.original_text for x in a.exact.aliases] == ["nope", "tarn", "quell"]


def test_unicode_normalization_and_punctuation_follow_d29() -> None:
    fullwidth = "".join(chr(0xFF21 + ord(c) - ord("A")) for c in "ZORVIN")
    a = assess(fullwidth + "-Quell, the CAFÉ!", "Café")
    assert a.label == cp.AMBIGUOUS and a.exact.normalized_prediction == "zorvin quell café"
    assert assess("Straße Nord", "STRASSE").label == cp.AMBIGUOUS
    assert assess("Zorvin-Quell", "zorvin quell").label == cp.CORRECT
    assert assess("St. Zorvin's", "st zorvin s").label == cp.CORRECT
    assert assess("C#", "C").label == cp.CORRECT  # D29 collision is inherited unchanged
    a = assess("  The   Zorvin  ", "zorvin")
    assert a.to_dict()["prediction_original"] == "  The   Zorvin  "


@pytest.mark.parametrize("aliases", [["zorvin", "   "], ["the"], ["?!"], []])
def test_invalid_aliases_fail_like_production(aliases: list[str]) -> None:
    with pytest.raises(MatchingError):
        match_answer_aliases("zorvin", aliases)
    with pytest.raises(MatchingError):
        cp.assess_answer_correctness("zorvin", aliases)


def test_requires_a_materialized_list_or_tuple() -> None:
    assert cp.assess_answer_correctness("zorvin", ("zorvin",)).label == cp.CORRECT
    for bad in ("zorvin", {"zorvin"}, iter(["zorvin"]), {"zorvin": 1}):
        with pytest.raises(cp.CorrectnessError):
            cp.assess_answer_correctness("zorvin", bad)  # type: ignore[arg-type]
    with pytest.raises(MatchingError):
        cp.assess_answer_correctness(None, ["zorvin"])  # type: ignore[arg-type]


def test_serialization_is_deterministic_and_json_safe() -> None:
    first = assess("Captain Zorvin Quell", "x", "Zorvin Quell").to_dict()
    second = assess("Captain Zorvin Quell", "x", "Zorvin Quell").to_dict()
    assert first == second
    text = json.dumps(first, sort_keys=True, allow_nan=False)
    assert json.loads(text) == first
    assert list(first) == [
        "policy",
        "label",
        "ambiguity_reason",
        "prediction_original",
        "prediction_normalized",
        "exact",
        "containment",
        "evidence",
    ]
    assert first["policy"]["policy_version"] == "exact_with_forward_containment_ambiguity_v1"
    assert first["containment"]["token_span"] == [1, 3]
    assert first["exact"]["label"] == "incorrect"


def test_inconsistent_assessments_are_rejected() -> None:
    a = assess("Captain Zorvin Quell", "Zorvin Quell")
    for change in (
        {"label": cp.CORRECT},
        {"label": cp.INCORRECT},
        {"label": "maybe"},
        {"ambiguity_reason": None},
        {"containment": None},
        {"evidence": cp.CorrectnessEvidence("no_match", None, None, None, None)},
        {"exact": match_answer_aliases("Zorvin Quell", ["Zorvin Quell"])},
    ):
        with pytest.raises(cp.CorrectnessError):
            dataclasses.replace(a, **change)
    with pytest.raises(cp.CorrectnessError):
        cp.CorrectnessPolicyConfig(policy_version="other")
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.label = cp.CORRECT  # type: ignore[misc]


def test_binary_target_excludes_ambiguous() -> None:
    labels = [cp.CORRECT, cp.AMBIGUOUS, cp.INCORRECT, cp.AMBIGUOUS]
    targets = [cp.binary_target(label) for label in labels]
    assert targets == [0, None, 1, None]
    assert [t for t in targets if t is not None] == [0, 1]
    with pytest.raises(cp.CorrectnessError):
        cp.binary_target("unknown")


def test_forward_check_agrees_with_the_sensitivity_forward_rule() -> None:
    cases: list[tuple[str, list[str]]] = [
        ("zorvin quell", ["zorvin"]),
        ("zorvin", ["zorvin quell"]),
        ("a zorvin b quell", ["zorvin quell", "quell"]),
        ("the", ["zorvin"]),
        ("tarn tarn tarn", ["tarn tarn"]),
        ("zorvinquell", ["zorvin"]),
        ("Zorvin", ["zorvin"]),
    ]
    for prediction, aliases in cases:
        policy = cp.assess_answer_correctness(prediction, aliases)
        forward = ms.evaluate_rule(ms.FORWARD, prediction, aliases)
        assert (policy.label != cp.INCORRECT) == forward.matched, prediction
        if policy.label == cp.AMBIGUOUS:
            assert forward.alias_index == policy.evidence.alias_index
            assert forward.contained_span == policy.evidence.token_span


def test_contiguous_helper() -> None:
    assert cp.find_contiguous_tokens(["b", "c"], ["a", "b", "c"]) == 1
    assert cp.find_contiguous_tokens(["a", "b"], ["a", "b"]) is None  # equal length: exact
    assert cp.find_contiguous_tokens([], ["a"]) is None
    assert cp.find_contiguous_tokens(["a", "c"], ["a", "b", "c"]) is None


def test_production_matcher_is_unchanged_by_assessment() -> None:
    before: dict[str, Any] = match_answer_aliases("Captain Zorvin", ["zorvin"]).to_dict()
    assess("Captain Zorvin", "zorvin")
    assert match_answer_aliases("Captain Zorvin", ["zorvin"]).to_dict() == before


def test_module_imports_no_model_or_database_libraries() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import secondlook.correctness\n"
            "for name in ('torch', 'transformers', 'duckdb', 'socket'):\n"
            "    assert name not in sys.modules, name\n",
        ],
        cwd=REPOSITORY / "src",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
