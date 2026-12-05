"""Tests for secondlook.offsets with a SYNTHETIC byte-level tokenizer.

The fake mimics byte-level BPE: tokens are byte strings, decoding replaces
incomplete UTF-8 with U+FFFD, and offsets map each token's bytes to the
characters they belong to. It is test-only and never feeds reported results.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import pytest

from secondlook.offsets import OffsetResult, compute_character_offsets

KANGAROO = "\U0001f998".encode()  # 4 UTF-8 bytes
IM_END, END_OF_TEXT = 30, 31
SPECIALS = {IM_END: "<|im_end|>", END_OF_TEXT: "<|endoftext|>"}
VOCAB: dict[int, bytes] = {
    1: b"The",
    2: b" capital",
    3: b" of",
    4: b" Australia",
    5: b" is",
    6: b" Canberra",
    7: b".",
    8: b",",
    9: b"!",
    10: b" Caf",
    11: "é".encode(),
    12: b" ",
    13: "東京".encode(),
    14: "は".encode(),
    15: KANGAROO[:2],
    16: KANGAROO[2:3],
    17: KANGAROO[3:],
    18: b"Can",
    19: b"berra",
    20: b"",  # decodes to an empty piece
}

Encoding = tuple[list[int], list[tuple[int, int]]]


class ByteLevelFake:
    """Greedy longest-match byte tokenizer with HF-style character offsets."""

    def __init__(self, scripted: Mapping[str, Encoding] | None = None) -> None:
        self.scripted = dict(scripted or {})

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        raw = b"".join(SPECIALS[i].encode() if i in SPECIALS else VOCAB[i] for i in token_ids)
        return raw.decode("utf-8", errors="replace")

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        if text in self.scripted:
            scripted_ids, scripted_offsets = self.scripted[text]
            return {"input_ids": scripted_ids, "offset_mapping": scripted_offsets}
        data = text.encode()
        char_of_byte = [ci for ci, ch in enumerate(text) for _ in ch.encode()]
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        pos = 0
        candidates = sorted(((i, b) for i, b in VOCAB.items() if b), key=lambda x: -len(x[1]))
        while pos < len(data):
            token_id, piece = next((i, b) for i, b in candidates if data.startswith(b, pos))
            ids.append(token_id)
            offsets.append((char_of_byte[pos], char_of_byte[pos + len(piece) - 1] + 1))
            pos += len(piece)
        return {"input_ids": ids, "offset_mapping": offsets}


def offsets_for(ids: Sequence[int], tokenizer: Any = None) -> OffsetResult:
    return compute_character_offsets(tokenizer or ByteLevelFake(), ids, set(SPECIALS))


def assert_spans_valid(result: OffsetResult, ids: Sequence[int]) -> None:
    """Bounds, ordering and reconstruction for every non-special span."""
    tok = ByteLevelFake()
    n = len(result.answer_text)
    rebuilt = ""
    prev_start = 0
    for token_id, span in zip(ids, result.spans, strict=True):
        if token_id in SPECIALS:
            assert span is None
            continue
        assert span is not None
        start, end = span
        assert 0 <= start <= end <= n
        assert start >= prev_start
        assert start <= len(rebuilt) <= end
        piece = tok.decode(
            [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if "�" not in piece:
            assert result.answer_text[start:end] == piece
        rebuilt += result.answer_text[len(rebuilt) : end]
        prev_start = start
    assert rebuilt == result.answer_text


# --- valid offsets -----------------------------------------------------------


def test_ordinary_words_with_leading_space_tokens() -> None:
    ids = [1, 2, 3, 4, 5, 6, 7, IM_END]
    result = offsets_for(ids)
    assert result.available is True
    assert result.unavailable_reason is None
    assert result.answer_text == "The capital of Australia is Canberra."
    assert result.spans == ((0, 3), (3, 11), (11, 14), (14, 24), (24, 27), (27, 36), (36, 37), None)
    # Leading spaces belong to the token that carries them.
    assert result.answer_text[3:11] == " capital"
    assert_spans_valid(result, ids)


def test_punctuation_tokens() -> None:
    ids = [18, 19, 8, 9, 7]
    result = offsets_for(ids)
    assert result.answer_text == "Canberra,!."
    assert result.spans == ((0, 3), (3, 8), (8, 9), (9, 10), (10, 11))
    assert_spans_valid(result, ids)


def test_accented_latin_multibyte_character() -> None:
    ids = [10, 11, 7]
    result = offsets_for(ids)
    assert result.answer_text == " Café."
    assert result.spans == ((0, 4), (4, 5), (5, 6))
    assert_spans_valid(result, ids)


def test_cjk_multi_character_token() -> None:
    ids = [13, 14]
    result = offsets_for(ids)
    assert result.answer_text == "東京は"
    assert result.spans == ((0, 2), (2, 3))
    assert_spans_valid(result, ids)


def test_emoji_split_across_byte_tokens_shares_one_character_span() -> None:
    ids = [12, 15, 16, 17, IM_END]
    result = offsets_for(ids)
    assert result.available is True
    assert result.answer_text == " \U0001f998"
    # Each byte fragment maps to the whole emoji (character index 1).
    assert result.spans == ((0, 1), (1, 2), (1, 2), (1, 2), None)
    assert_spans_valid(result, ids)


def test_special_tokens_get_no_span_and_are_not_in_text() -> None:
    ids = [1, END_OF_TEXT, 7, IM_END]
    result = offsets_for(ids)
    assert result.answer_text == "The."
    assert result.spans == ((0, 3), None, (3, 4), None)
    assert "<|" not in result.answer_text


def test_only_special_tokens_gives_empty_text() -> None:
    result = offsets_for([IM_END])
    assert result.answer_text == ""
    assert result.available is True
    assert result.spans == (None,)


def test_empty_decoded_piece_with_zero_width_span_is_accepted() -> None:
    tok = ByteLevelFake(scripted={"The.": ([1, 20, 7], [(0, 3), (3, 3), (3, 4)])})
    result = offsets_for([1, 20, 7], tok)
    assert result.available is True
    assert result.spans == ((0, 3), (3, 3), (3, 4))


# --- fallback: offsets unavailable --------------------------------------------


def test_empty_piece_not_reproduced_by_reencoding_falls_back() -> None:
    result = offsets_for([1, 20, 7, IM_END])
    assert result.answer_text == "The."
    assert result.available is False
    assert result.unavailable_reason == "reencoded_ids_mismatch"
    assert result.spans == (None, None, None, None)


def test_non_canonical_generation_falls_back_without_fabricating() -> None:
    # " " + "Can" + "berra" re-encodes as the single token " Canberra".
    ids = [12, 18, 19, 7]
    result = offsets_for(ids)
    assert result.answer_text == " Canberra."
    assert result.available is False
    assert result.unavailable_reason == "reencoded_ids_mismatch"
    assert result.spans == (None,) * 4


@pytest.mark.parametrize(
    "offsets",
    [
        [(0, 3), (3, 5)],  # out of bounds
        [(0, 2), (3, 4)],  # gap
        [(0, 3), (2, 4)],  # overlap on ASCII characters
        [(1, 3), (3, 4)],  # does not start at 0
        [(0, 4), (3, 4)],  # wrong piece for token 1 and ASCII overlap
        [(0, 3), (3, 3)],  # does not cover the end of the text
        [(3, 0), (3, 4)],  # end before start
        [(-1, 3), (3, 4)],  # negative
        [("a", 3), (3, 4)],  # not integers
    ],
)
def test_invalid_spans_fall_back(offsets: list[tuple[Any, Any]]) -> None:
    tok = ByteLevelFake(scripted={"The.": ([1, 7], offsets)})
    result = offsets_for([1, 7], tok)
    assert result.available is False
    assert result.unavailable_reason == "invalid_offset_spans"
    assert result.spans == (None, None)
    assert result.answer_text == "The."


def test_offset_count_mismatch_falls_back() -> None:
    tok = ByteLevelFake(scripted={"The.": ([1, 7], [(0, 3)])})
    result = offsets_for([1, 7], tok)
    assert result.unavailable_reason == "offset_count_mismatch"


class _SlowTokenizer(ByteLevelFake):
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        raise NotImplementedError("return_offset_mapping is not available")


class _NoOffsetsTokenizer(ByteLevelFake):
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        return {"input_ids": [1, 7]}


@pytest.mark.parametrize("tokenizer", [_SlowTokenizer(), _NoOffsetsTokenizer()])
def test_tokenizer_without_offsets_falls_back(tokenizer: ByteLevelFake) -> None:
    result = offsets_for([1, 7], tokenizer)
    assert result.available is False
    assert result.unavailable_reason == "offsets_unsupported"
    assert result.answer_text == "The."


# --- serialization -----------------------------------------------------------


def test_offset_result_serializes_deterministically() -> None:
    ids = [12, 15, 16, 17, IM_END]
    first = json.dumps(asdict(offsets_for(ids)), ensure_ascii=False)
    second = json.dumps(asdict(offsets_for(ids)), ensure_ascii=False)
    assert first == second
    data = json.loads(first)
    assert data["spans"] == [[0, 1], [1, 2], [1, 2], [1, 2], None]
    assert data["available"] is True
