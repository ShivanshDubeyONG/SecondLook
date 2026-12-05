"""Answer-level token features for the primary answer (``EXPERIMENT_CONTRACT.md`` §5, D21).

Every special token is excluded; all other generated tokens count, including
punctuation and whitespace tokens. Character offsets are not used. Logarithms
are natural (nats), as in ``secondlook.token_stats``.

These features summarise the model's next-token distributions. They are
inputs to a fitted risk model, not correctness probabilities themselves.
``entity_surprisal`` is not implemented: its span method is still Open.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from secondlook.token_stats import TokenStatistic

if TYPE_CHECKING:  # annotation only; generation imports this module at runtime
    from secondlook.generation import GeneratedAnswer

__all__ = [
    "LOGPROB_PERCENTILE",
    "BasicTokenFeatures",
    "compute_basic_token_features",
    "extract_basic_token_features",
    "linear_percentile",
]

LOGPROB_PERCENTILE = 0.10


@dataclass(frozen=True, slots=True)
class BasicTokenFeatures:
    """Token features of one primary answer, over its non-special tokens.

    ``minimum_selected_probability_diagnostic`` is a baseline/diagnostic value
    only. It is not part of the main feature set and must not be fed to the
    risk model unless training/calibration evidence promotes it (§5).
    """

    mean_nll: float
    logprob_p10: float
    mean_token_entropy: float
    answer_token_count: int
    minimum_selected_probability_diagnostic: float
    is_truncated: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order (field declaration order)."""
        return asdict(self)


def linear_percentile(values: Sequence[float], fraction: float) -> float:
    """Percentile by linear interpolation between closest ranks.

    Sort ascending; position ``p = fraction * (n - 1)``; return
    ``x[floor(p)] + (p - floor(p)) * (x[ceil(p)] - x[floor(p)])``.
    """
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


def _finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite ({value!r})")
    return value


def _mean(name: str, values: Sequence[float]) -> float:
    try:
        total = math.fsum(values)  # exactly rounded sum, independent of order
    except OverflowError:
        total = math.inf
    return _finite(name, total / len(values))


def compute_basic_token_features(
    statistics: Sequence[TokenStatistic], *, stopped_on_eos: bool
) -> BasicTokenFeatures:
    """Compute features from per-token statistics in generation order.

    Raises:
        ValueError: if there are no non-special tokens, or an input or a
            result is not finite.
    """
    answer = [s for s in statistics if not s.is_special_token]
    if not answer:
        raise ValueError("answer has no non-special tokens; features are undefined")
    for i, s in enumerate(answer):
        for name in ("surprisal", "selected_log_probability", "selected_probability", "entropy"):
            _finite(f"token {i} {name}", getattr(s, name))

    n = len(answer)
    return BasicTokenFeatures(
        mean_nll=_mean("mean_nll", [s.surprisal for s in answer]),
        logprob_p10=_finite(
            "logprob_p10",
            linear_percentile([s.selected_log_probability for s in answer], LOGPROB_PERCENTILE),
        ),
        mean_token_entropy=_mean("mean_token_entropy", [s.entropy for s in answer]),
        answer_token_count=n,
        minimum_selected_probability_diagnostic=_finite(
            "minimum_selected_probability_diagnostic",
            min(s.selected_probability for s in answer),
        ),
        is_truncated=not stopped_on_eos,
    )


def extract_basic_token_features(answer: GeneratedAnswer) -> BasicTokenFeatures:
    """Compute features for a generated answer (offsets are not used)."""
    return compute_basic_token_features(
        [t.statistic for t in answer.tokens], stopped_on_eos=answer.stopped_on_eos
    )
