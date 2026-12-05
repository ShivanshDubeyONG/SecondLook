"""Tests for secondlook.matching.

Every input here is a hand-written synthetic case. None comes from a dataset
or a model run, and none is evaluation evidence.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from secondlook.matching import (
    CORRECT,
    INCORRECT,
    MATCHING_RULE_VERSION,
    AliasMatchResult,
    AnswerNormalization,
    MatchingError,
    match_answer_aliases,
    normalize_answer,
)


def norm(text: str) -> str:
    return normalize_answer(text).normalized_text


def label(prediction: str, *aliases: str) -> str:
    return match_answer_aliases(prediction, list(aliases)).label


# --- rule version and normalization steps -------------------------------------------------


def test_rule_version_is_exact() -> None:
    assert MATCHING_RULE_VERSION == "nfkc_casefold_unicode_punctuation_articles_v1"
    assert normalize_answer("x").rule_version == MATCHING_RULE_VERSION


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Paris", "paris"),
        ("  Paris  ", "paris"),
        ("New \t\n  York", "new york"),
        ("The Mona Lisa", "mona lisa"),
        ("A Tale of Two Cities", "tale of two cities"),
        ("an apple", "apple"),
        ("Leonardo da Vinci.", "leonardo da vinci"),
        ("New-York", "new york"),
        ("Washington, D.C.", "washington d c"),
        ("O'Brien", "o brien"),
        ("O\u2019Brien", "o brien"),  # right single quotation mark (Pf)
        ("1939\u20131945", "1939 1945"),  # en dash (Pd)
        ("Paris\u2014France", "paris france"),  # em dash (Pd)
        ("\u00abBonjour\u00bb", "bonjour"),  # guillemets (Pi, Pf)
        (
            "\u300c\u6771\u4eac\u300d\u3002",
            "\u6771\u4eac",
        ),  # CJK brackets and full stop (Ps, Pe, Po)
        ("snake_case", "snake case"),  # connector punctuation (Pc)
        ("(Paris)", "paris"),
        ("100%", "100"),  # % is Po
        ("1,000", "1 000"),
        ("3.14", "3 14"),
    ],
)
def test_normalization_examples(text: str, expected: str) -> None:
    assert norm(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$100", "$100"),  # Sc
        ("C++", "c++"),  # Sm
        ("2+2=4", "2+2=4"),  # Sm
        ("90\u00b0", "90\u00b0"),  # degree sign, So
        ("^caret", "^caret"),  # Sk
        ("\u00bd", "1\u20442"),  # NFKC gives a FRACTION SLASH (Sm), which is kept
    ],
)
def test_symbols_are_preserved(text: str, expected: str) -> None:
    assert norm(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Caf\u00e9", "caf\u00e9"),
        ("Z\u00fcrich", "z\u00fcrich"),
        ("\u00c5ngstr\u00f6m", "\u00e5ngstr\u00f6m"),
        ("\u6771\u4eac", "\u6771\u4eac"),  # Tokyo
        ("\u041c\u043e\u0441\u043a\u0432\u0430", "\u043c\u043e\u0441\u043a\u0432\u0430"),  # Moscow
        ("\u0391\u03b8\u03ae\u03bd\u03b1", "\u03b1\u03b8\u03ae\u03bd\u03b1"),  # Athens
        ("1945", "1945"),
    ],
)
def test_letters_accents_and_digits_are_preserved(text: str, expected: str) -> None:
    assert norm(text) == expected


def test_nfkc_compatibility_characters() -> None:
    assert norm("\uff30\uff41\uff52\uff49\uff53") == "paris"  # fullwidth
    assert norm("\ufb01sh") == "fish"  # fi ligature
    assert norm("\u2460") == "1"  # circled digit one
    assert norm("Paris\u00a0France") == "paris france"  # no-break space
    assert norm("\u2122") == "tm"


def test_composed_and_decomposed_forms_are_equal() -> None:
    composed = "Caf\u00e9"
    decomposed = "Cafe\u0301"
    assert composed != decomposed
    assert norm(composed) == norm(decomposed) == "caf\u00e9"
    assert label(decomposed, composed) == CORRECT


def test_casefolding_is_full_not_lowercase() -> None:
    assert norm("STRASSE") == norm("Stra\u00dfe") == "strasse"


def test_only_whole_article_tokens_are_removed() -> None:
    assert norm("Theodore") == "theodore"
    assert norm("Anna") == "anna"
    assert norm("Atheist") == "atheist"
    assert norm("THE Beatles") == "beatles"
    assert norm("the the the cat") == "cat"
    assert norm("Paris, the city") == "paris city"


def test_normalization_keeps_original_text() -> None:
    text = "  The  Mona-Lisa! "
    result = normalize_answer(text)
    assert result.original_text == text
    assert result.normalized_text == "mona lisa"


def test_normalization_is_idempotent_on_examples() -> None:
    for text in ["The Mona Lisa", "New-York", "Caf\u00e9", "C++", "\u00bd", "O\u2019Brien"]:
        once = norm(text)
        assert norm(once) == once


# --- matching -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prediction", "aliases"),
    [
        ("Paris", ["Paris"]),
        ("paris", ["PARIS"]),
        ("  Paris \n", ["Paris"]),
        ("The Mona Lisa", ["Mona Lisa"]),
        ("Leonardo da Vinci.", ["Leonardo da Vinci"]),
        ("New-York", ["New York"]),
        ("O\u2019Brien", ["O'Brien"]),
        ("1939\u20131945", ["1939-1945"]),
        ("\uff30\uff41\uff52\uff49\uff53", ["Paris"]),
    ],
)
def test_correct_matches(prediction: str, aliases: list[str]) -> None:
    result = match_answer_aliases(prediction, aliases)
    assert result.is_correct is True
    assert result.label == CORRECT == "correct"
    assert result.matched_alias_index == 0


@pytest.mark.parametrize(
    ("prediction", "aliases"),
    [
        ("Paris", ["London"]),
        ("Paris, France", ["Paris"]),  # containment is not a match
        ("Paris", ["Paris, France"]),
        ("Armstrong", ["Neil Armstrong"]),  # partial name
        ("Neil Armstrong", ["Armstrong"]),
        ("1945", ["nineteen forty-five"]),  # number words are not converted
        ("five", ["5"]),
        ("Spain and Portugal", ["Spain, Portugal"]),  # "and" is not removed
        ("USA", ["United States"]),  # no synonyms or abbreviations
        ("U.S.", ["US"]),  # "u s" != "us"
        ("Munchen", ["M\u00fcnchen"]),  # no transliteration
        ("Leonardo", ["Leonardo da Vinci"]),
    ],
)
def test_incorrect_matches(prediction: str, aliases: list[str]) -> None:
    result = match_answer_aliases(prediction, aliases)
    assert result.is_correct is False
    assert result.label == INCORRECT == "incorrect"
    assert result.matched_alias_index is None
    assert result.matched_alias_original is None
    assert result.matched_alias_normalized is None


def test_partial_name_matches_only_when_supplied_as_alias() -> None:
    assert label("Armstrong", "Neil Armstrong") == INCORRECT
    assert label("Armstrong", "Neil Armstrong", "Armstrong") == CORRECT


def test_multiple_aliases_first_match_wins_and_order_is_kept() -> None:
    aliases = ["Big Apple", "New York City", "new york city!", "NYC"]
    result = match_answer_aliases("New York City", aliases)
    assert result.is_correct
    assert result.matched_alias_index == 1
    assert result.matched_alias_original == "New York City"
    assert result.matched_alias_normalized == "new york city"
    assert [a.original_text for a in result.aliases] == aliases
    assert result.normalized_aliases == ("big apple", "new york city", "new york city", "nyc")


def test_duplicate_normalized_aliases_remain_auditable() -> None:
    aliases = ["The Beatles", "Beatles", "beatles."]
    result = match_answer_aliases("BEATLES", aliases)
    assert result.matched_alias_index == 0
    assert result.matched_alias_original == "The Beatles"
    assert len(result.aliases) == 3
    assert result.normalized_aliases == ("beatles", "beatles", "beatles")


def test_aliases_may_be_tuple() -> None:
    assert match_answer_aliases("Paris", ("London", "Paris")).matched_alias_index == 1


# --- known limitations: distinct surface forms merge --------------------------------------


def test_known_collision_hash_punctuation() -> None:
    # "#" is Unicode punctuation (Po), so "C#" normalizes to "c" and matches "C".
    assert norm("C#") == "c"
    assert label("C#", "C") == CORRECT


def test_plus_is_a_symbol_so_cpp_does_not_collide_with_c() -> None:
    # "+" is a math symbol (Sm), not punctuation, so it is kept.
    assert norm("C++") == "c++"
    assert label("C++", "C") == INCORRECT


def test_known_limitation_vulgar_fraction_does_not_match_slash() -> None:
    # NFKC turns U+00BD (one half) into "1", FRACTION SLASH (Sm, kept), "2"; "/" is Po.
    assert norm("\u00bd") == "1\u20442"
    assert norm("1/2") == "1 2"
    assert label("\u00bd", "1/2") == INCORRECT


def test_known_collision_article_letter() -> None:
    # The letter "A" is a whole article token, so it is removed.
    assert norm("Vitamin A") == "vitamin"
    assert label("Vitamin A", "Vitamin") == CORRECT


def test_known_collision_percent_and_decimal() -> None:
    assert label("50%", "50") == CORRECT
    assert label("3.14", "3 14") == CORRECT


def test_known_limitation_article_only_alias_is_rejected() -> None:
    # A real title made only of articles cannot be used as an alias under this rule.
    with pytest.raises(MatchingError, match="normalizes to an empty string"):
        match_answer_aliases("The The", ["The The"])


# --- prediction edge cases ----------------------------------------------------------------


@pytest.mark.parametrize("prediction", ["", "   ", "\n\t", "the", "A", "...", "\u2014", "an, the!"])
def test_prediction_that_normalizes_to_empty_is_incorrect(prediction: str) -> None:
    result = match_answer_aliases(prediction, ["Paris"])
    assert result.label == INCORRECT
    assert result.normalized_prediction == ""
    assert result.prediction.original_text == prediction


# --- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1, 1.5, b"Paris", ["Paris"], True])
def test_non_string_prediction_rejected(value: Any) -> None:
    with pytest.raises(MatchingError, match="prediction must be a string"):
        match_answer_aliases(value, ["Paris"])


@pytest.mark.parametrize("value", [None, 1, b"Paris"])
def test_normalize_answer_rejects_non_string(value: Any) -> None:
    with pytest.raises(MatchingError, match="must be a string"):
        normalize_answer(value)


def _gen() -> Iterator[str]:
    yield "Paris"


@pytest.mark.parametrize(
    "aliases",
    [
        "Paris",
        b"Paris",
        bytearray(b"Paris"),
        None,
        1,
        {"Paris"},
        frozenset({"Paris"}),
        {"Paris": 1},
        iter(["Paris"]),
        _gen(),
        (a for a in ["Paris"]),
        map(str, ["Paris"]),
    ],
)
def test_unsupported_alias_collections_rejected(aliases: Any) -> None:
    with pytest.raises(MatchingError, match="aliases must be a list or tuple"):
        match_answer_aliases("Paris", aliases)


@pytest.mark.parametrize("aliases", [[], ()])
def test_empty_alias_collection_rejected(aliases: Any) -> None:
    with pytest.raises(MatchingError, match="at least one alias"):
        match_answer_aliases("Paris", aliases)


@pytest.mark.parametrize("bad", [None, 1, b"Paris", ["Paris"]])
def test_non_string_alias_rejected(bad: Any) -> None:
    with pytest.raises(MatchingError, match="alias 1 must be a string"):
        match_answer_aliases("Paris", ["Paris", bad])


@pytest.mark.parametrize("bad", ["", " ", "\n\t "])
def test_blank_alias_rejected(bad: str) -> None:
    with pytest.raises(MatchingError, match="alias 0 is empty or whitespace-only"):
        match_answer_aliases("Paris", [bad, "Paris"])


@pytest.mark.parametrize("bad", ["the", "A", "an the", "...", "!?", "\u2014", "(the)"])
def test_alias_normalizing_to_empty_rejected(bad: str) -> None:
    with pytest.raises(MatchingError, match="alias 1 normalizes to an empty string"):
        match_answer_aliases("Paris", ["Paris", bad])


@pytest.mark.parametrize("text", ["Par\ud800is", "\udfff"])
def test_lone_surrogates_rejected(text: str) -> None:
    with pytest.raises(MatchingError, match="lone surrogate"):
        normalize_answer(text)
    with pytest.raises(MatchingError, match="lone surrogate"):
        match_answer_aliases(text, ["Paris"])
    with pytest.raises(MatchingError, match="lone surrogate"):
        match_answer_aliases("Paris", ["Paris", text])


# --- result invariants --------------------------------------------------------------------


def test_normalization_record_must_be_consistent() -> None:
    with pytest.raises(MatchingError, match="does not match"):
        AnswerNormalization(MATCHING_RULE_VERSION, "Paris", "Paris")
    with pytest.raises(MatchingError, match="unknown matching rule version"):
        AnswerNormalization("other_v1", "Paris", "paris")


def test_records_are_immutable() -> None:
    result = match_answer_aliases("Paris", ["Paris"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.is_correct = False  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.prediction.normalized_text = "x"  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"is_correct": False},
        {"label": INCORRECT},
        {"label": "ambiguous"},
        {"matched_alias_index": 1},
        {"matched_alias_index": None},
        {"is_correct": 1},
        {"rule_version": "other_v1"},
        {"aliases": ()},
        {"aliases": [normalize_answer("Paris")]},
        {"aliases": (normalize_answer("the"),)},
        {"prediction": "Paris"},
    ],
)
def test_inconsistent_result_rejected(changes: dict[str, Any]) -> None:
    result = match_answer_aliases("Paris", ["Paris", "Paris"])
    with pytest.raises(MatchingError):
        dataclasses.replace(result, **changes)


def test_matched_index_as_bool_rejected() -> None:
    result = match_answer_aliases("Paris", ["London", "Paris"])
    with pytest.raises(MatchingError, match="inconsistent"):
        dataclasses.replace(result, matched_alias_index=True)


# --- serialization ------------------------------------------------------------------------


def test_to_dict_is_exact_deterministic_and_json_safe() -> None:
    aliases = ["The Mona Lisa", "La Gioconda", "mona lisa"]
    result = match_answer_aliases("  Mona-Lisa ", aliases)
    data = result.to_dict()
    assert data == {
        "rule_version": MATCHING_RULE_VERSION,
        "label": "correct",
        "is_correct": True,
        "prediction": {
            "rule_version": MATCHING_RULE_VERSION,
            "original_text": "  Mona-Lisa ",
            "normalized_text": "mona lisa",
        },
        "aliases": [
            {
                "rule_version": MATCHING_RULE_VERSION,
                "original_text": "The Mona Lisa",
                "normalized_text": "mona lisa",
            },
            {
                "rule_version": MATCHING_RULE_VERSION,
                "original_text": "La Gioconda",
                "normalized_text": "la gioconda",
            },
            {
                "rule_version": MATCHING_RULE_VERSION,
                "original_text": "mona lisa",
                "normalized_text": "mona lisa",
            },
        ],
        "matched_alias_index": 0,
        "matched_alias_original": "The Mona Lisa",
        "matched_alias_normalized": "mona lisa",
    }
    assert list(data) == [
        "rule_version",
        "label",
        "is_correct",
        "prediction",
        "aliases",
        "matched_alias_index",
        "matched_alias_original",
        "matched_alias_normalized",
    ]
    text = json.dumps(data, allow_nan=False, ensure_ascii=False)
    assert json.loads(text) == data
    again = match_answer_aliases("  Mona-Lisa ", list(aliases)).to_dict()
    assert json.dumps(again, ensure_ascii=False) == text


def test_to_dict_incorrect_has_null_matches_and_preserves_unicode() -> None:
    data = match_answer_aliases("Cafe\u0301 \u2014 x", ["Caf\u00e9"]).to_dict()
    assert data["label"] == "incorrect"
    assert data["is_correct"] is False
    assert data["matched_alias_index"] is None
    assert data["matched_alias_original"] is None
    assert data["matched_alias_normalized"] is None
    assert data["prediction"]["original_text"] == "Cafe\u0301 \u2014 x"
    assert data["prediction"]["normalized_text"] == "caf\u00e9 x"
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_inputs_are_not_mutated() -> None:
    aliases = ["The Mona Lisa", "Gioconda"]
    snapshot = list(aliases)
    match_answer_aliases("Mona Lisa", aliases)
    assert aliases == snapshot


# --- isolation ----------------------------------------------------------------------------


def test_import_does_not_load_heavy_modules() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "import secondlook.matching as m;"
        "assert m.match_answer_aliases('The Mona Lisa', ['Mona Lisa']).is_correct;"
        "heavy = {'torch', 'transformers', 'duckdb', 'tokenizers', 'huggingface_hub', 'numpy'};"
        "loaded = sorted(heavy & set(sys.modules));"
        "assert not loaded, loaded"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_module_source_has_no_io_or_cache_access() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "secondlook" / "matching.py").read_text(
        encoding="utf-8"
    )
    for forbidden in ("open(", "Path(", "import os", "HF_", "duckdb", "torch", "requests"):
        assert forbidden not in source, forbidden


def test_result_type() -> None:
    assert isinstance(match_answer_aliases("x", ["x"]), AliasMatchResult)
