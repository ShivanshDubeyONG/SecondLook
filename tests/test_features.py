"""Tests for secondlook.features.

Token statistics here are SYNTHETIC, hand-chosen values used to check the
arithmetic. They are test-only and never feed reported results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import pytest

from secondlook.features import (
    BasicTokenFeatures,
    compute_basic_token_features,
    linear_percentile,
)
from secondlook.token_stats import TokenStatistic


def stat(log_p: float, entropy: float = 0.5, *, special: bool = False) -> TokenStatistic:
    return TokenStatistic(
        token_id=0,
        token_text="<s>" if special else "x",
        selected_probability=math.exp(log_p),
        selected_log_probability=log_p,
        surprisal=-log_p,
        entropy=entropy,
        top_alternatives=(),
        is_special_token=special,
        vocab_tail_probability_mass=0.0,
    )


def features(stats: Sequence[TokenStatistic], stopped_on_eos: bool = True) -> BasicTokenFeatures:
    return compute_basic_token_features(stats, stopped_on_eos=stopped_on_eos)


# --- exact hand-calculated values ---------------------------------------------


def test_hand_calculated_values_even_count() -> None:
    stats = [stat(-0.1, 0.2), stat(-0.5, 1.0), stat(-2.0, 2.5), stat(-0.3, 0.3)]
    f = features(stats)
    # mean_nll = (0.1 + 0.5 + 2.0 + 0.3) / 4
    assert f.mean_nll == pytest.approx(0.725, abs=1e-15)
    # sorted log p = [-2.0, -0.5, -0.3, -0.1]; position 0.1 * 3 = 0.3
    # -2.0 + 0.3 * (-0.5 - -2.0) = -1.55
    assert f.logprob_p10 == pytest.approx(-1.55, abs=1e-15)
    # (0.2 + 1.0 + 2.5 + 0.3) / 4
    assert f.mean_token_entropy == pytest.approx(1.0, abs=1e-15)
    assert f.answer_token_count == 4
    assert f.minimum_selected_probability_diagnostic == pytest.approx(math.exp(-2.0))
    assert f.is_truncated is False


def test_one_token_answer() -> None:
    f = features([stat(-0.7, 1.25)])
    assert f.mean_nll == pytest.approx(0.7)
    assert f.logprob_p10 == pytest.approx(-0.7)
    assert f.mean_token_entropy == pytest.approx(1.25)
    assert f.answer_token_count == 1
    assert f.minimum_selected_probability_diagnostic == pytest.approx(math.exp(-0.7))


# --- percentile convention -----------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([-3.0], -3.0),  # n=1: position 0
        ([-1.0, -3.0], -2.8),  # n=2: position 0.1 -> -3 + 0.1 * 2
        ([-1.0, -2.0, -3.0, -4.0, -5.0], -4.6),  # n=5 (odd): position 0.4
        ([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], -5.5),  # n=6 (even): position 0.5
        ([float(-i) for i in range(11)], -9.0),  # n=11: position 1.0, exact rank
        ([-2.0, -2.0, -2.0], -2.0),  # ties
    ],
)
def test_logprob_p10_linear_interpolation(values: list[float], expected: float) -> None:
    f = features([stat(v) for v in values])
    assert f.logprob_p10 == pytest.approx(expected, abs=1e-12)


def test_percentile_is_order_independent() -> None:
    assert linear_percentile([-0.1, -5.0, -0.3], 0.1) == linear_percentile([-5.0, -0.3, -0.1], 0.1)


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_percentile_endpoints_and_median(fraction: float) -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    expected = {0.0: 1.0, 0.5: 2.5, 1.0: 4.0}[fraction]
    assert linear_percentile(values, fraction) == expected


@pytest.mark.parametrize(("values", "fraction"), [([], 0.1), ([1.0], -0.1), ([1.0], 1.1)])
def test_percentile_rejects_invalid_arguments(values: list[float], fraction: float) -> None:
    with pytest.raises(ValueError):
        linear_percentile(values, fraction)


# --- special tokens, punctuation, truncation ------------------------------------


def test_special_tokens_are_excluded_everywhere() -> None:
    plain = [stat(-0.2, 0.4), stat(-0.6, 0.8)]
    with_specials = [stat(-9.0, 7.0, special=True), *plain, stat(-12.0, 9.0, special=True)]
    assert features(with_specials) == features(plain)
    assert features(with_specials).answer_token_count == 2


def test_punctuation_and_whitespace_tokens_are_counted() -> None:
    stats = [stat(-0.1), stat(-0.2), stat(-0.3)]
    texts = ["Canberra", ".", " "]
    stats = [
        TokenStatistic(**{**s.to_dict(), "token_text": t, "top_alternatives": ()})
        for s, t in zip(stats, texts, strict=True)
    ]
    assert features(stats).answer_token_count == 3


@pytest.mark.parametrize(("stopped_on_eos", "truncated"), [(True, False), (False, True)])
def test_is_truncated(stopped_on_eos: bool, truncated: bool) -> None:
    assert features([stat(-0.1)], stopped_on_eos=stopped_on_eos).is_truncated is truncated


# --- failures -----------------------------------------------------------------------


@pytest.mark.parametrize("stats", [[], [stat(-0.1, special=True)]])
def test_empty_answer_rejected(stats: list[TokenStatistic]) -> None:
    with pytest.raises(ValueError, match="no non-special tokens"):
        features(stats)


@pytest.mark.parametrize(
    "field", ["surprisal", "selected_log_probability", "selected_probability", "entropy"]
)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_input_rejected(field: str, bad: float) -> None:
    broken = TokenStatistic(**{**stat(-0.1).to_dict(), field: bad, "top_alternatives": ()})
    with pytest.raises(ValueError, match="not finite"):
        features([stat(-0.2), broken])


def test_non_finite_special_token_is_ignored() -> None:
    special = TokenStatistic(
        **{**stat(-0.1, special=True).to_dict(), "entropy": math.nan, "top_alternatives": ()}
    )
    assert features([stat(-0.2), special]).answer_token_count == 1


def test_overflowing_result_rejected() -> None:
    # Each input is finite, but their mean overflows float64.
    stats = [stat(-1.7e308), stat(-1.7e308)]
    with pytest.raises(ValueError, match="mean_nll is not finite"):
        features(stats)


# --- serialization --------------------------------------------------------------


def test_serialization_is_deterministic() -> None:
    stats = [stat(-0.1, 0.2), stat(-0.5, 1.0), stat(-2.0, 2.5)]
    first = json.dumps(features(stats).to_dict(), allow_nan=False)
    second = json.dumps(features(stats).to_dict(), allow_nan=False)
    assert first == second
    data = json.loads(first)
    assert list(data) == [
        "mean_nll",
        "logprob_p10",
        "mean_token_entropy",
        "answer_token_count",
        "minimum_selected_probability_diagnostic",
        "is_truncated",
    ]
    assert type(data["answer_token_count"]) is int
    assert type(data["is_truncated"]) is bool
    assert BasicTokenFeatures(**data) == features(stats)


def test_features_are_immutable() -> None:
    f = features([stat(-0.1)])
    with pytest.raises(AttributeError):
        f.mean_nll = 0.0  # type: ignore[misc]
