"""Per-step token uncertainty statistics computed from raw next-token logits.

Definition (``docs/PRODUCT_SPEC.md`` §4, ``docs/DECISIONS.md`` D13/D14/D18):

- Input: the raw (unprocessed) logits of one generation step over the full
  model vocabulary of size ``V``, cast to float32.
- ``log p = log_softmax(logits)`` over all ``V`` IDs, natural logarithm (nats).
- probability = ``exp(log p[selected])``; surprisal = ``-log p[selected]``.
- entropy = ``-sum_i p_i * log p_i`` over all ``V`` IDs.
- vocabulary-tail mass = ``sum_{i >= len(tokenizer)} p_i``: probability on
  model-vocabulary IDs that have no tokenizer entry.
- Next-token alternatives: the ``k`` most probable IDs below ``len(tokenizer)``
  other than the selected ID, ordered by probability descending then ID
  ascending. Their probabilities come from the same full-vocabulary
  distribution and are not renormalized.

These values describe the model's next-token distribution only. They are not
correctness probabilities for a token, phrase or sentence.

This module does not load models, compute character offsets or depend on any
web framework.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import torch

__all__ = [
    "TokenAlternative",
    "TokenStatistic",
    "TokenizerLike",
    "compute_token_statistic",
]


class TokenizerLike(Protocol):
    """The subset of a Hugging Face tokenizer this module needs."""

    @property
    def all_special_ids(self) -> list[int]: ...

    def __len__(self) -> int: ...

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class TokenAlternative:
    """One next-token alternative at a generation step."""

    token_id: int
    token_text: str
    probability: float
    log_probability: float
    is_special_token: bool


@dataclass(frozen=True, slots=True)
class TokenStatistic:
    """Uncertainty statistics for one selected token. All logarithms are natural (nats)."""

    token_id: int
    token_text: str
    selected_probability: float
    selected_log_probability: float
    surprisal: float
    entropy: float
    top_alternatives: tuple[TokenAlternative, ...]
    is_special_token: bool
    vocab_tail_probability_mass: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order (field declaration order)."""
        data = asdict(self)
        data["top_alternatives"] = [dict(alt) for alt in data["top_alternatives"]]
        return data


def _decode_one(tokenizer: TokenizerLike, token_id: int) -> str:
    # Explicit settings: keep special tokens, no clean-up of spaces.
    return tokenizer.decode(
        [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ArithmeticError(f"{name} is not finite ({value!r}); refusing to return it")
    return value


def compute_token_statistic(
    logits: torch.Tensor,
    selected_token_id: int,
    tokenizer: TokenizerLike,
    num_alternatives: int,
) -> TokenStatistic:
    """Compute uncertainty statistics for one generation step.

    Args:
        logits: raw one-dimensional logits over the full model vocabulary.
            Must not be the output of generation processors.
        selected_token_id: the token ID actually generated at this step.
        tokenizer: tokenizer for decoding and special-token lookup.
        num_alternatives: number of next-token alternatives to return.

    Raises:
        TypeError: if an argument has the wrong type.
        ValueError: if shapes, values or IDs are invalid.
        ArithmeticError: if a computed statistic is not finite.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if logits.dim() != 1:
        raise ValueError(f"logits must be one-dimensional, got shape {tuple(logits.shape)}")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be a real floating-point tensor, got {logits.dtype}")
    if not _is_int(selected_token_id):
        raise TypeError(f"selected_token_id must be int, got {type(selected_token_id).__name__}")
    if not _is_int(num_alternatives):
        raise TypeError(f"num_alternatives must be int, got {type(num_alternatives).__name__}")

    model_vocab = int(logits.shape[0])
    tokenizer_vocab = len(tokenizer)
    if tokenizer_vocab < 1:
        raise ValueError("tokenizer must contain at least one token")
    if model_vocab < tokenizer_vocab:
        raise ValueError(
            f"logits cover {model_vocab} IDs but the tokenizer has {tokenizer_vocab}; "
            "logits must cover the full model vocabulary"
        )
    if not 0 <= selected_token_id < tokenizer_vocab:
        raise ValueError(
            f"selected_token_id {selected_token_id} is outside the tokenizer range "
            f"[0, {tokenizer_vocab})"
        )
    max_alternatives = tokenizer_vocab - 1
    if not 0 <= num_alternatives <= max_alternatives:
        raise ValueError(
            f"num_alternatives must be in [0, {max_alternatives}], got {num_alternatives}"
        )

    x = logits.detach().to(torch.float32)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("logits contain NaN or infinite values")

    log_probs = torch.log_softmax(x, dim=-1)
    probs = log_probs.exp()

    log_p = _finite("selected_log_probability", float(log_probs[selected_token_id].item()))
    p = _finite("selected_probability", float(probs[selected_token_id].item()))
    # p * log p is 0 when p underflows to 0; rounding can push the sum a hair below 0.
    entropy = max(0.0, _finite("entropy", float(-(probs * log_probs).sum().item())))
    tail_mass = _finite("vocab_tail_probability_mass", float(probs[tokenizer_vocab:].sum().item()))

    special_ids = frozenset(int(i) for i in tokenizer.all_special_ids)

    alternatives: list[TokenAlternative] = []
    if num_alternatives > 0:
        candidate_log_probs = log_probs[:tokenizer_vocab].clone()
        candidate_log_probs[selected_token_id] = -math.inf
        # Stable sort keeps ascending ID order among equal probabilities.
        order = torch.sort(candidate_log_probs, descending=True, stable=True).indices
        for alt_id in order[:num_alternatives].tolist():
            alt_log_p = _finite("alternative log_probability", float(log_probs[alt_id].item()))
            alternatives.append(
                TokenAlternative(
                    token_id=alt_id,
                    token_text=_decode_one(tokenizer, alt_id),
                    probability=_finite("alternative probability", float(probs[alt_id].item())),
                    log_probability=alt_log_p,
                    is_special_token=alt_id in special_ids,
                )
            )

    return TokenStatistic(
        token_id=selected_token_id,
        token_text=_decode_one(tokenizer, selected_token_id),
        selected_probability=p,
        selected_log_probability=log_p,
        surprisal=-log_p,
        entropy=entropy,
        top_alternatives=tuple(alternatives),
        is_special_token=selected_token_id in special_ids,
        vocab_tail_probability_mass=tail_mass,
    )
