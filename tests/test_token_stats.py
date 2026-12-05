"""Tests for secondlook.token_stats.

All logits and tokenizers here are SYNTHETIC test inputs. They exercise the
arithmetic only and must never feed reported results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import pytest
import torch

from secondlook.token_stats import (
    TokenAlternative,
    TokenStatistic,
    compute_token_statistic,
)


class FakeTokenizer:
    """Synthetic tokenizer: ID ``i`` decodes to ``"<i>"``; special IDs are configurable."""

    def __init__(self, size: int, special_ids: Sequence[int] = ()) -> None:
        self._size = size
        self._special = list(special_ids)

    @property
    def all_special_ids(self) -> list[int]:
        return list(self._special)

    def __len__(self) -> int:
        return self._size

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "".join(f"<{i}>" for i in token_ids)


def _assert_all_finite(stat: TokenStatistic) -> None:
    for value in (
        stat.selected_probability,
        stat.selected_log_probability,
        stat.surprisal,
        stat.entropy,
        stat.vocab_tail_probability_mass,
    ):
        assert math.isfinite(value)
    for alt in stat.top_alternatives:
        assert math.isfinite(alt.probability)
        assert math.isfinite(alt.log_probability)


# --- uniform distribution -------------------------------------------------


@pytest.mark.parametrize("vocab", [1, 2, 7, 1024, 151_936])
def test_uniform_logits_give_log_vocab_entropy(vocab: int) -> None:
    tok = FakeTokenizer(vocab)
    stat = compute_token_statistic(torch.zeros(vocab), 0, tok, 0)
    assert stat.selected_probability == pytest.approx(1.0 / vocab, rel=1e-5)
    assert stat.selected_log_probability == pytest.approx(-math.log(vocab), rel=1e-5, abs=1e-6)
    assert stat.surprisal == pytest.approx(math.log(vocab), rel=1e-5, abs=1e-6)
    assert stat.entropy == pytest.approx(math.log(vocab), rel=1e-5, abs=1e-6)
    assert stat.vocab_tail_probability_mass == 0.0
    assert stat.top_alternatives == ()


def test_uniform_with_tail_counts_tail_in_entropy_and_mass() -> None:
    # Model vocab 8, tokenizer 6: entropy is over all 8 IDs; tail holds 2/8.
    tok = FakeTokenizer(6)
    stat = compute_token_statistic(torch.full((8,), 3.5), 2, tok, 5)
    assert stat.entropy == pytest.approx(math.log(8), rel=1e-6)
    assert stat.selected_probability == pytest.approx(1 / 8, rel=1e-6)
    assert stat.vocab_tail_probability_mass == pytest.approx(2 / 8, rel=1e-6)
    # Ties break by ascending ID, selected excluded, tail excluded.
    assert [a.token_id for a in stat.top_alternatives] == [0, 1, 3, 4, 5]
    assert all(a.probability == pytest.approx(1 / 8, rel=1e-6) for a in stat.top_alternatives)


def test_known_nonuniform_entropy() -> None:
    probs = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64)
    expected = -float((probs * probs.log()).sum())
    stat = compute_token_statistic(probs.log(), 1, FakeTokenizer(4), 0)
    assert stat.entropy == pytest.approx(expected, rel=1e-6)
    assert stat.selected_probability == pytest.approx(0.25, rel=1e-6)
    assert stat.surprisal == pytest.approx(math.log(4), rel=1e-6)


# --- selected token is not the argmax --------------------------------------


def test_selected_token_not_argmax() -> None:
    logits = torch.tensor([1.0, 4.0, 2.0, 0.0, 3.0])
    expected = torch.softmax(logits.double(), dim=-1)
    stat = compute_token_statistic(logits, 2, FakeTokenizer(5), 3)
    assert stat.token_id == 2
    assert stat.token_text == "<2>"
    assert stat.selected_probability == pytest.approx(float(expected[2]), rel=1e-6)
    assert stat.selected_log_probability == pytest.approx(math.log(float(expected[2])), rel=1e-6)
    assert stat.surprisal == pytest.approx(-stat.selected_log_probability)
    # Top alternative is the argmax, with probability above the selected one.
    assert [a.token_id for a in stat.top_alternatives] == [1, 4, 0]
    assert stat.top_alternatives[0].probability > stat.selected_probability
    for alt in stat.top_alternatives:
        assert alt.probability == pytest.approx(float(expected[alt.token_id]), rel=1e-6)
        assert alt.log_probability == pytest.approx(math.log(alt.probability), rel=1e-6)


# --- numerical stability ----------------------------------------------------


@pytest.mark.parametrize("offset", [0.0, 1e4, -1e4, 1e6, -1e6])
def test_large_offset_is_shift_invariant(offset: float) -> None:
    # softmax is shift-invariant; a naive exp() would overflow at these offsets.
    # offset + {0, 1, 2} is exactly representable in float32 for these offsets.
    logits = torch.tensor([0.0, 1.0, 2.0]) + offset
    expected = torch.softmax(torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64), dim=-1)
    stat = compute_token_statistic(logits, 0, FakeTokenizer(3), 2)
    _assert_all_finite(stat)
    assert stat.selected_probability == pytest.approx(float(expected[0]), rel=1e-5)
    expected_entropy = -float((expected * expected.log()).sum())
    assert stat.entropy == pytest.approx(expected_entropy, rel=1e-5)


@pytest.mark.parametrize("value", [3e38, -3e38])
def test_near_float32_max_equal_logits(value: float) -> None:
    stat = compute_token_statistic(torch.full((4,), value), 1, FakeTokenizer(4), 3)
    _assert_all_finite(stat)
    assert stat.selected_probability == pytest.approx(0.25, rel=1e-6)
    assert stat.entropy == pytest.approx(math.log(4), rel=1e-6)


def test_extreme_gap_gives_finite_values() -> None:
    logits = torch.tensor([1e30, -1e30, 0.0, -3e38])
    stat = compute_token_statistic(logits, 1, FakeTokenizer(4), 3)
    _assert_all_finite(stat)
    assert stat.selected_probability == 0.0
    assert stat.surprisal == pytest.approx(2e30, rel=1e-6)
    assert stat.entropy == pytest.approx(0.0, abs=1e-6)
    assert stat.entropy >= 0.0
    assert [a.token_id for a in stat.top_alternatives] == [0, 2, 3]
    assert stat.top_alternatives[0].probability == pytest.approx(1.0)


def test_half_and_bfloat16_inputs_are_cast_to_float32() -> None:
    base = torch.tensor([2.0, 1.0, 0.5, -1.0])
    ref = compute_token_statistic(base, 1, FakeTokenizer(4), 2)
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        stat = compute_token_statistic(base.to(dtype), 1, FakeTokenizer(4), 2)
        assert stat.selected_probability == pytest.approx(ref.selected_probability, rel=1e-6)
        assert stat.entropy == pytest.approx(ref.entropy, rel=1e-6)


def test_input_tensor_is_not_modified() -> None:
    logits = torch.tensor([0.1, 0.9, 0.3])
    before = logits.clone()
    compute_token_statistic(logits, 0, FakeTokenizer(3), 2)
    assert torch.equal(logits, before)


# --- alternatives -----------------------------------------------------------


def test_alternative_ordering_and_exclusions() -> None:
    # IDs 0..5 in tokenizer; 6..7 are model-vocabulary tail with the largest logits.
    logits = torch.tensor([1.0, 5.0, 3.0, 3.0, 4.0, 2.0, 9.0, 8.0])
    full = torch.softmax(logits.double(), dim=-1)
    stat = compute_token_statistic(logits, 4, FakeTokenizer(6), 4)
    ids = [a.token_id for a in stat.top_alternatives]
    assert ids == [1, 2, 3, 5]  # 2 and 3 tie -> ascending ID; 4 selected; 6, 7 tail
    assert 4 not in ids
    assert all(i < 6 for i in ids)
    probs = [a.probability for a in stat.top_alternatives]
    assert probs == sorted(probs, reverse=True)
    # Not renormalized: probabilities are from the full-vocabulary distribution.
    for alt in stat.top_alternatives:
        assert alt.probability == pytest.approx(float(full[alt.token_id]), rel=1e-6)
    assert sum(probs) + stat.selected_probability + stat.vocab_tail_probability_mass < 1.0


def test_max_alternative_count_returns_all_other_tokenizer_ids() -> None:
    stat = compute_token_statistic(torch.arange(5.0), 0, FakeTokenizer(5), 4)
    assert [a.token_id for a in stat.top_alternatives] == [4, 3, 2, 1]


def test_alternatives_include_tokens_with_underflowed_probability() -> None:
    stat = compute_token_statistic(torch.tensor([0.0, -1e30, -2e30]), 0, FakeTokenizer(3), 2)
    assert [a.token_id for a in stat.top_alternatives] == [1, 2]
    assert all(a.probability == 0.0 for a in stat.top_alternatives)
    _assert_all_finite(stat)


# --- vocabulary tail --------------------------------------------------------


def test_tail_mass_reported_when_tail_dominates() -> None:
    # Tail IDs 3, 4 carry almost all mass: reported, never offered as alternatives.
    logits = torch.tensor([0.0, 0.0, 0.0, 20.0, 20.0])
    stat = compute_token_statistic(logits, 0, FakeTokenizer(3), 2)
    assert stat.vocab_tail_probability_mass == pytest.approx(1.0, abs=1e-6)
    assert all(a.token_id < 3 for a in stat.top_alternatives)
    assert stat.entropy == pytest.approx(math.log(2), rel=1e-4)


def test_selected_id_in_vocabulary_tail_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the tokenizer range"):
        compute_token_statistic(torch.zeros(8), 6, FakeTokenizer(6), 1)


def test_logits_shorter_than_tokenizer_are_rejected() -> None:
    with pytest.raises(ValueError, match="full model vocabulary"):
        compute_token_statistic(torch.zeros(4), 0, FakeTokenizer(6), 1)


# --- special tokens ---------------------------------------------------------


def test_special_token_flags() -> None:
    tok = FakeTokenizer(5, special_ids=[3, 4])
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    stat = compute_token_statistic(logits, 4, tok, 4)
    assert stat.is_special_token is True
    flags = {a.token_id: a.is_special_token for a in stat.top_alternatives}
    assert flags == {3: True, 2: False, 1: False, 0: False}

    plain = compute_token_statistic(logits, 0, tok, 0)
    assert plain.is_special_token is False


# --- invalid inputs ---------------------------------------------------------


@pytest.mark.parametrize(
    ("logits", "error"),
    [
        (torch.zeros(()), ValueError),
        (torch.zeros(1, 5), ValueError),
        (torch.zeros(0), ValueError),
        (torch.zeros(5, dtype=torch.int64), TypeError),
        (torch.zeros(5, dtype=torch.bool), TypeError),
        (torch.zeros(5, dtype=torch.complex64), TypeError),
        ([0.0] * 5, TypeError),
    ],
)
def test_invalid_logits_shape_or_type(logits: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        compute_token_statistic(logits, 0, FakeTokenizer(5), 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_logits_rejected(bad: float) -> None:
    logits = torch.zeros(5)
    logits[2] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_token_statistic(logits, 0, FakeTokenizer(5), 1)


def test_float16_overflowing_value_rejected() -> None:
    logits = torch.zeros(5, dtype=torch.float16)
    logits[1] = 1e6  # becomes +inf in float16
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_token_statistic(logits, 0, FakeTokenizer(5), 1)


@pytest.mark.parametrize("selected", [-1, 5, 10])
def test_selected_id_out_of_range(selected: int) -> None:
    with pytest.raises(ValueError, match="outside the tokenizer range"):
        compute_token_statistic(torch.zeros(5), selected, FakeTokenizer(5), 1)


@pytest.mark.parametrize("selected", [1.0, True, "1", None])
def test_selected_id_wrong_type(selected: object) -> None:
    with pytest.raises(TypeError):
        compute_token_statistic(torch.zeros(5), selected, FakeTokenizer(5), 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("count", [-1, 5, 100])
def test_alternative_count_out_of_range(count: int) -> None:
    with pytest.raises(ValueError, match="num_alternatives"):
        compute_token_statistic(torch.zeros(5), 0, FakeTokenizer(5), count)


@pytest.mark.parametrize("count", [2.0, True, None])
def test_alternative_count_wrong_type(count: object) -> None:
    with pytest.raises(TypeError):
        compute_token_statistic(torch.zeros(5), 0, FakeTokenizer(5), count)  # type: ignore[arg-type]


def test_empty_tokenizer_rejected() -> None:
    with pytest.raises(ValueError, match="at least one token"):
        compute_token_statistic(torch.zeros(3), 0, FakeTokenizer(0), 0)


# --- serialization ----------------------------------------------------------


EXPECTED_KEYS = [
    "token_id",
    "token_text",
    "selected_probability",
    "selected_log_probability",
    "surprisal",
    "entropy",
    "top_alternatives",
    "is_special_token",
    "vocab_tail_probability_mass",
]
EXPECTED_ALT_KEYS = ["token_id", "token_text", "probability", "log_probability", "is_special_token"]


def _example() -> TokenStatistic:
    logits = torch.tensor([0.3, 2.0, -1.0, 2.0, 0.0, 5.0])
    return compute_token_statistic(logits, 0, FakeTokenizer(5, special_ids=[4]), 3)


def test_to_dict_has_fixed_key_order_and_plain_types() -> None:
    data = _example().to_dict()
    assert list(data) == EXPECTED_KEYS
    assert isinstance(data["top_alternatives"], list)
    for alt in data["top_alternatives"]:
        assert isinstance(alt, dict)
        assert list(alt) == EXPECTED_ALT_KEYS
    assert type(data["token_id"]) is int
    assert type(data["selected_probability"]) is float
    assert type(data["is_special_token"]) is bool


def test_json_serialization_is_deterministic_and_round_trips() -> None:
    first = json.dumps(_example().to_dict(), allow_nan=False)
    second = json.dumps(_example().to_dict(), allow_nan=False)
    assert first == second
    restored = json.loads(first)
    rebuilt = TokenStatistic(
        **{
            **restored,
            "top_alternatives": tuple(TokenAlternative(**a) for a in restored["top_alternatives"]),
        }
    )
    assert rebuilt == _example()


def test_dataclasses_are_immutable() -> None:
    stat = _example()
    with pytest.raises(AttributeError):
        stat.entropy = 0.0  # type: ignore[misc]
