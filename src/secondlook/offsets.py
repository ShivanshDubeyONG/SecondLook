"""Character offsets of generated tokens in the displayed answer text.

Offsets come from the fast tokenizer's ``offset_mapping`` on a re-encoding of
the exact answer text. They are used only if re-encoding reproduces the
original token IDs and every span passes validation; otherwise no offsets are
returned (``docs/DECISIONS.md`` D20). Offsets are never estimated.

Byte-level BPE can split one multi-byte character (for example an emoji)
across several tokens. Those tokens all report that character's span, so
spans may overlap, but only on characters that take more than one UTF-8 byte.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

__all__ = [
    "OffsetResult",
    "OffsetTokenizer",
    "UnavailableReason",
    "compute_character_offsets",
    "decode_ids",
]

_REPLACEMENT_CHAR = "�"


class UnavailableReason:
    """Machine-readable reasons why character offsets are unavailable."""

    OFFSETS_UNSUPPORTED = "offsets_unsupported"
    REENCODED_IDS_MISMATCH = "reencoded_ids_mismatch"
    OFFSET_COUNT_MISMATCH = "offset_count_mismatch"
    INVALID_OFFSET_SPANS = "invalid_offset_spans"


class OffsetTokenizer(Protocol):
    """The subset of a Hugging Face fast tokenizer needed for offsets."""

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str: ...

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]: ...


def decode_ids(tokenizer: OffsetTokenizer, token_ids: Sequence[int]) -> str:
    """Decode with explicit settings: keep special tokens, no clean-up of spaces."""
    return tokenizer.decode(
        list(token_ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


@dataclass(frozen=True, slots=True)
class OffsetResult:
    """Answer text and one span (or ``None``) per generated token."""

    answer_text: str
    spans: tuple[tuple[int, int] | None, ...]
    available: bool
    unavailable_reason: str | None


def _validate_spans(
    tokenizer: OffsetTokenizer,
    text: str,
    token_ids: Sequence[int],
    spans: Sequence[tuple[int, int]],
) -> bool:
    """Spans are ordered, in bounds, gap-free and rebuild ``text`` exactly."""
    n = len(text)
    cursor = 0
    prev_start = 0
    pieces: list[str] = []
    for token_id, (start, end) in zip(token_ids, spans, strict=True):
        if not 0 <= start <= end <= n:
            return False
        if start < prev_start or start > cursor or end < cursor:
            return False
        # Overlap is allowed only on multi-byte characters (byte-level splits).
        if any(len(ch.encode("utf-8")) < 2 for ch in text[start:cursor]):
            return False
        piece = decode_ids(tokenizer, [token_id])
        if _REPLACEMENT_CHAR not in piece and text[start:end] != piece:
            return False
        pieces.append(text[cursor:end])
        cursor = end
        prev_start = start
    return cursor == n and "".join(pieces) == text


def compute_character_offsets(
    tokenizer: OffsetTokenizer,
    generated_ids: Sequence[int],
    special_ids: Collection[int],
) -> OffsetResult:
    """Decode the non-special generated IDs and map each one to its character span.

    Special tokens are excluded from the answer text and get ``None``. If
    offsets cannot be verified, every span is ``None`` and a reason is given.
    """
    answer_positions = [i for i, t in enumerate(generated_ids) if t not in special_ids]
    answer_ids = [int(generated_ids[i]) for i in answer_positions]
    answer_text = decode_ids(tokenizer, answer_ids)
    no_spans: tuple[None, ...] = (None,) * len(generated_ids)

    def unavailable(reason: str) -> OffsetResult:
        return OffsetResult(answer_text, no_spans, False, reason)

    try:
        encoded = tokenizer(answer_text, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:  # slow tokenizers cannot return offsets
        return unavailable(UnavailableReason.OFFSETS_UNSUPPORTED)
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        return unavailable(UnavailableReason.OFFSETS_UNSUPPORTED)
    if [int(i) for i in encoded["input_ids"]] != answer_ids:
        return unavailable(UnavailableReason.REENCODED_IDS_MISMATCH)
    if len(offsets) != len(answer_ids):
        return unavailable(UnavailableReason.OFFSET_COUNT_MISMATCH)

    try:
        answer_spans = [(int(s), int(e)) for s, e in offsets]
    except (TypeError, ValueError):
        return unavailable(UnavailableReason.INVALID_OFFSET_SPANS)
    if not _validate_spans(tokenizer, answer_text, answer_ids, answer_spans):
        return unavailable(UnavailableReason.INVALID_OFFSET_SPANS)

    spans: list[tuple[int, int] | None] = list(no_spans)
    for position, span in zip(answer_positions, answer_spans, strict=True):
        spans[position] = span
    return OffsetResult(answer_text, tuple(spans), True, None)
