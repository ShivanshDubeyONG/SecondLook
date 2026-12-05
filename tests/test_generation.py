"""Tests for secondlook.generation using SYNTHETIC fake model/tokenizer objects.

Nothing here downloads or loads Qwen. Fake logits and token IDs exercise the
alignment and validation logic only and must never feed reported results.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch

from secondlook.features import extract_basic_token_features
from secondlook.generation import (
    GeneratedAnswer,
    GeneratedToken,
    GenerationError,
    ModelMetadata,
    PrimaryGenerationConfig,
    QwenGenerator,
)
from secondlook.prompting import PromptConfig

TOKENIZER_SIZE = 10
MODEL_VOCAB = 12  # IDs 10 and 11 are a model-vocabulary tail with no tokenizer entry
EOS = 9
SPECIAL_NON_EOS = 8
PROMPT_IDS = [8, 1, 2, 3, 8]
DEFAULT_SYSTEM = "You are a synthetic default assistant."  # stands in for Qwen's default
SYSTEM = (
    "You answer factual questions with only the shortest direct answer. "
    "Do not explain, justify, or restate the question."
)
RENDERED = f"[system]{SYSTEM}[user]Q?[assistant]"
FAKE_REVISION = "0" * 40  # synthetic commit SHA


class FakeChatTokenizer:
    """Synthetic tokenizer: ID i in 0..7 decodes to a letter; 8 and 9 are special."""

    _TEXT: ClassVar[dict[int, str]] = {
        **{i: "abcdefgh"[i] for i in range(8)},
        8: "<|special|>",
        9: "<|eos|>",
    }

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []
        self.conversations: list[list[dict[str, str]]] = []
        self.reencode_shift = False

    @property
    def all_special_ids(self) -> list[int]:
        return [SPECIAL_NON_EOS, EOS]

    def __len__(self) -> int:
        return TOKENIZER_SIZE

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "".join(self._TEXT[int(i)] for i in token_ids)

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.conversations.append([dict(m) for m in conversation])
        # Like Qwen's template: a default system prompt appears if none is given.
        if not conversation or conversation[0]["role"] != "system":
            conversation = [{"role": "system", "content": DEFAULT_SYSTEM}, *conversation]
        return "".join(f"[{m['role']}]{m['content']}" for m in conversation) + "[assistant]"

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        assert add_special_tokens is False
        if not return_offsets_mapping:  # prompt encoding
            self.calls.append((text, add_special_tokens))
            return {"input_ids": list(PROMPT_IDS)}
        # Answer re-encoding: one letter per token, offsets (i, i + 1).
        letters = {v: k for k, v in self._TEXT.items() if len(v) == 1}
        ids = [letters[ch] for ch in text]
        if self.reencode_shift:
            ids = [(i + 1) % 8 for i in ids]
        return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def logit_row(token_id: int, vocab: int = MODEL_VOCAB) -> torch.Tensor:
    """A (1, vocab) float32 row whose argmax is ``token_id``; values differ per position."""
    row = torch.linspace(-1.0, 1.0, vocab).unsqueeze(0)
    row[0, token_id] = 4.0
    return row


class FakeModel:
    """Synthetic causal LM: returns the prompt plus scripted IDs and one raw-logit row each."""

    def __init__(
        self,
        generated: Sequence[int],
        *,
        sequences: torch.Tensor | None = None,
        logits: Any = "auto",
    ) -> None:
        self._generated = list(generated)
        self._sequences = sequences
        self._logits = logits
        self.kwargs: dict[str, Any] = {}

    def generate(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        prompt = kwargs["input_ids"]
        seq = (
            self._sequences
            if self._sequences is not None
            else torch.cat([prompt, torch.tensor([self._generated])], dim=1)
        )
        logits = (
            tuple(logit_row(t) for t in self._generated) if self._logits == "auto" else self._logits
        )
        return SimpleNamespace(sequences=seq, logits=logits)


METADATA = ModelMetadata(
    model_name="fake/model",
    revision=FAKE_REVISION,
    device="cpu",
    dtype="bfloat16",
    model_vocab_size=MODEL_VOCAB,
    tokenizer_size=TOKENIZER_SIZE,
    eos_token_ids=(EOS,),
    pad_token_id=EOS,
    transformers_version="fake",
    torch_version="fake",
)
CONFIG = PrimaryGenerationConfig(
    model_name="fake/model", revision=FAKE_REVISION, device="cpu", max_new_tokens=6,
    num_alternatives=3,
)  # fmt: skip


def make_generator(model: FakeModel, **config_overrides: Any) -> QwenGenerator:
    config = PrimaryGenerationConfig(**{**_config_fields(CONFIG), **config_overrides})
    counter = itertools.count()
    return QwenGenerator(
        model, FakeChatTokenizer(), config, METADATA, timer=lambda: float(next(counter))
    )


def _config_fields(config: PrimaryGenerationConfig) -> dict[str, Any]:
    return {name: getattr(config, name) for name in config.__dataclass_fields__}


def result_statistics(result: GeneratedAnswer) -> list[Any]:
    return [t.statistic for t in result.tokens]


# --- prompt / generated separation -------------------------------------------


def test_prompt_and_generated_ids_are_separated() -> None:
    model = FakeModel([0, 1, 2, EOS])
    result = make_generator(model).generate("Q?")
    assert result.prompt_token_ids == tuple(PROMPT_IDS)
    assert result.generated_token_ids == (0, 1, 2, EOS)
    assert result.prompt_text == RENDERED
    assert len(result_statistics(result)) == 4
    # Prompt IDs (including prompt special tokens) never get statistics.
    assert [s.token_id for s in result_statistics(result)] == [0, 1, 2, EOS]


def test_prompt_is_tokenized_without_extra_special_tokens() -> None:
    gen = make_generator(FakeModel([0, EOS]))
    tok = gen._tokenizer
    assert isinstance(tok, FakeChatTokenizer)
    gen.generate("Q?")
    assert tok.calls == [(RENDERED, False)]


def test_exact_two_chat_messages_are_sent() -> None:
    gen = make_generator(FakeModel([0, EOS]))
    tok = gen._tokenizer
    assert isinstance(tok, FakeChatTokenizer)
    gen.generate("Q?")
    assert tok.conversations == [
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q?"}]
    ]


def test_default_template_system_prompt_is_never_used() -> None:
    result = make_generator(FakeModel([0, EOS])).generate("Q?")
    assert DEFAULT_SYSTEM not in result.prompt_text
    assert result.prompt_text.count("[system]") == 1


@pytest.mark.parametrize("question", ["  Who?  ", "Who painted\nthe Mona Lisa?", "Q: x?"])
def test_question_is_preserved_exactly(question: str) -> None:
    result = make_generator(FakeModel([0, EOS])).generate(question)
    assert result.question == question
    assert result.prompt.user_message == question
    assert result.prompt_text == f"[system]{SYSTEM}[user]{question}[assistant]"


def test_prompt_metadata_is_serialized() -> None:
    data = make_generator(FakeModel([0, EOS])).generate("Q?").to_dict()
    assert data["prompt"] == {
        "prompt_version": "concise_short_answer_v1",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Q?"},
        ],
    }
    assert data["config"]["prompt"] == {
        "prompt_version": "concise_short_answer_v1",
        "system_message": SYSTEM,
    }
    assert data["prompt_text"] == RENDERED


@pytest.mark.parametrize("question", [None, 3, b"Q?"])
def test_non_string_question_rejected(question: object) -> None:
    with pytest.raises(ValueError, match="question must be a string"):
        make_generator(FakeModel([0, EOS])).generate(question)  # type: ignore[arg-type]


def test_result_rejects_prompt_metadata_that_disagrees_with_encoding() -> None:
    result = make_generator(FakeModel([0, EOS])).generate("Q?")
    other = PromptConfig().build("A different question?")
    with pytest.raises(ValueError, match="does not match the frozen prompt"):
        dataclasses.replace(result, prompt=other)
    with pytest.raises(ValueError, match="does not contain the exact system message"):
        dataclasses.replace(result, prompt_text="[user]Q?[assistant]")


def test_template_that_drops_the_system_message_is_rejected() -> None:
    gen = make_generator(FakeModel([0, EOS]))
    tok = gen._tokenizer
    assert isinstance(tok, FakeChatTokenizer)
    tok.apply_chat_template = lambda conversation, **kw: "[user]Q?[assistant]"  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="system message"):
        gen.generate("Q?")


def test_primary_generation_is_deterministic() -> None:
    a = make_generator(FakeModel([0, 1, EOS])).generate("Q?").to_dict()
    b = make_generator(FakeModel([0, 1, EOS])).generate("Q?").to_dict()
    assert a == b


def test_generate_requests_greedy_raw_logits_only() -> None:
    model = FakeModel([0, EOS])
    make_generator(model).generate("Q?")
    cfg = model.kwargs["generation_config"]
    assert cfg.do_sample is False
    assert cfg.num_beams == 1
    assert cfg.max_new_tokens == 6
    assert cfg.repetition_penalty == 1.0
    assert cfg.output_logits is True
    assert cfg.output_scores is False
    assert cfg.return_dict_in_generate is True
    assert cfg.eos_token_id == [EOS]
    assert torch.equal(model.kwargs["input_ids"], torch.tensor([PROMPT_IDS]))
    assert torch.equal(model.kwargs["attention_mask"], torch.ones(1, len(PROMPT_IDS)).long())


# --- raw-logit / token alignment ---------------------------------------------


def test_each_token_uses_its_own_logit_row() -> None:
    generated = [3, 0, 5, EOS]
    rows = tuple(logit_row(t) for t in generated)
    # Make each step's distribution distinguishable.
    scaled = tuple(r * (i + 1) for i, r in enumerate(rows))
    result = make_generator(FakeModel(generated, logits=scaled)).generate("Q?")
    for stat, row, token_id in zip(result_statistics(result), scaled, generated, strict=True):
        expected = torch.softmax(row[0].double(), dim=-1)
        assert stat.token_id == token_id
        assert stat.selected_probability == pytest.approx(float(expected[token_id]), rel=1e-6)
        assert stat.vocab_tail_probability_mass == pytest.approx(
            float(expected[TOKENIZER_SIZE:].sum()), rel=1e-6
        )


def test_shifted_logits_are_rejected() -> None:
    generated = [3, 0, 5, EOS]
    shifted = tuple(logit_row(t) for t in [0, 5, EOS, 3])  # off by one step
    with pytest.raises(GenerationError, match="not the raw-logit argmax"):
        make_generator(FakeModel(generated, logits=shifted)).generate("Q?")


# --- EOS / special tokens ----------------------------------------------------


def test_eos_kept_in_statistics_and_excluded_from_answer_text() -> None:
    result = make_generator(FakeModel([0, 1, EOS])).generate("Q?")
    assert result.answer_text == "ab"
    assert result.stopped_on_eos is True
    eos_stat = result_statistics(result)[-1]
    assert eos_stat.token_id == EOS
    assert eos_stat.is_special_token is True
    assert eos_stat.token_text == "<|eos|>"
    assert [s.is_special_token for s in result_statistics(result)] == [False, False, True]


def test_non_eos_special_token_is_kept_in_statistics_only() -> None:
    result = make_generator(FakeModel([0, SPECIAL_NON_EOS, 1, EOS])).generate("Q?")
    assert result.answer_text == "ab"
    assert result_statistics(result)[1].is_special_token is True
    assert len(result_statistics(result)) == 4


def test_max_new_tokens_without_eos() -> None:
    result = make_generator(FakeModel([0, 1, 2, 3, 4, 5])).generate("Q?")
    assert result.stopped_on_eos is False
    assert result.answer_text == "abcdef"


def test_eos_before_last_position_is_rejected() -> None:
    with pytest.raises(GenerationError, match="is not last"):
        make_generator(FakeModel([0, EOS, EOS])).generate("Q?")


def test_alternatives_exclude_selected_and_tail_ids() -> None:
    result = make_generator(FakeModel([0, EOS])).generate("Q?")
    for stat in result_statistics(result):
        ids = [a.token_id for a in stat.top_alternatives]
        assert len(ids) == 3
        assert stat.token_id not in ids
        assert all(i < TOKENIZER_SIZE for i in ids)


# --- serialization -----------------------------------------------------------


def test_serialization_is_deterministic_and_json_safe() -> None:
    first = make_generator(FakeModel([0, 1, EOS])).generate("Q?")
    second = make_generator(FakeModel([0, 1, EOS])).generate("Q?")
    a = json.dumps(first.to_dict(), allow_nan=False)
    b = json.dumps(second.to_dict(), allow_nan=False)
    assert a == b
    data = json.loads(a)
    assert list(data) == [
        "question",
        "prompt",
        "prompt_text",
        "prompt_token_ids",
        "answer_text",
        "stopped_on_eos",
        "tokens",
        "character_offsets_available",
        "character_offsets_unavailable_reason",
        "basic_token_features",
        "config",
        "decoding_parameters",
        "model",
        "generation_seconds",
        "token_statistics_seconds",
    ]
    assert data["model"]["revision"] == FAKE_REVISION
    assert data["decoding_parameters"]["do_sample"] is False
    assert data["decoding_parameters"]["logits_for_statistics"] == "raw"
    # Injected timer ticks once per call: generation and statistics each take 1.0.
    assert data["generation_seconds"] == 1.0
    assert data["token_statistics_seconds"] == 1.0
    assert "cache_dir" not in data["config"]
    assert data["character_offsets_available"] is True
    assert data["character_offsets_unavailable_reason"] is None
    assert [list(t) for t in data["tokens"]] == [
        ["generation_index", "statistic", "char_start", "char_end"]
    ] * 3
    assert [(t["char_start"], t["char_end"]) for t in data["tokens"]] == [
        (0, 1),
        (1, 2),
        (None, None),
    ]
    # Statistics appear once, inside each token; no parallel statistics list.
    assert "token_statistics" not in data
    assert "generated_token_ids" not in data


# --- basic token features through the generator ------------------------------


def test_generator_attaches_basic_token_features() -> None:
    result = make_generator(FakeModel([0, SPECIAL_NON_EOS, 1, EOS])).generate("Q?")
    f = result.basic_token_features
    answer_stats = [s for s in result_statistics(result) if not s.is_special_token]
    assert f == extract_basic_token_features(result)
    assert f.answer_token_count == 2
    assert f.is_truncated is False
    assert f.mean_nll == pytest.approx(sum(s.surprisal for s in answer_stats) / 2)
    assert f.mean_token_entropy == pytest.approx(sum(s.entropy for s in answer_stats) / 2)
    assert f.minimum_selected_probability_diagnostic == pytest.approx(
        min(s.selected_probability for s in answer_stats)
    )
    data = result.to_dict()["basic_token_features"]
    assert data["answer_token_count"] == 2


def test_generator_truncated_answer_features() -> None:
    result = make_generator(FakeModel([0, 1, 2, 3, 4, 5])).generate("Q?")
    assert result.basic_token_features.is_truncated is True
    assert result.basic_token_features.answer_token_count == 6


def test_unavailable_offsets_do_not_change_features() -> None:
    with_offsets = make_generator(FakeModel([0, 1, EOS])).generate("Q?")
    gen = make_generator(FakeModel([0, 1, EOS]))
    tok = gen._tokenizer
    assert isinstance(tok, FakeChatTokenizer)
    tok.reencode_shift = True
    without_offsets = gen.generate("Q?")
    assert without_offsets.character_offsets_available is False
    assert with_offsets.character_offsets_available is True
    assert without_offsets.basic_token_features == with_offsets.basic_token_features


def test_answer_of_only_special_tokens_fails_closed() -> None:
    with pytest.raises(GenerationError, match="no non-special tokens"):
        make_generator(FakeModel([EOS])).generate("Q?")


def test_answer_rejects_features_that_do_not_match_tokens() -> None:
    result = make_generator(FakeModel([0, 1, EOS])).generate("Q?")
    stale = dataclasses.replace(result.basic_token_features, answer_token_count=99)
    with pytest.raises(ValueError, match="do not match"):
        dataclasses.replace(result, basic_token_features=stale)


# --- character offsets through the generator --------------------------------


def test_generator_attaches_offsets_and_skips_special_tokens() -> None:
    result = make_generator(FakeModel([0, SPECIAL_NON_EOS, 1, EOS])).generate("Q?")
    assert result.character_offsets_available is True
    spans = [(t.char_start, t.char_end) for t in result.tokens]
    assert spans == [(0, 1), (None, None), (1, 2), (None, None)]
    assert [t.generation_index for t in result.tokens] == [0, 1, 2, 3]
    assert result.generated_token_ids == (0, SPECIAL_NON_EOS, 1, EOS)
    for token in result.tokens:
        if token.char_start is not None and token.char_end is not None:
            text = result.answer_text[token.char_start : token.char_end]
            assert text == token.statistic.token_text


def test_generator_reencoding_mismatch_keeps_answer_without_offsets() -> None:
    gen = make_generator(FakeModel([0, 1, EOS]))
    tok = gen._tokenizer
    assert isinstance(tok, FakeChatTokenizer)
    tok.reencode_shift = True
    result = gen.generate("Q?")
    assert result.answer_text == "ab"
    assert len(result.tokens) == 3
    assert result.character_offsets_available is False
    assert result.character_offsets_unavailable_reason == "reencoded_ids_mismatch"
    assert all(t.char_start is None and t.char_end is None for t in result.tokens)


def test_generated_token_validation() -> None:
    stat = make_generator(FakeModel([0, EOS])).generate("Q?").tokens[0].statistic
    eos_stat = make_generator(FakeModel([0, EOS])).generate("Q?").tokens[1].statistic
    with pytest.raises(ValueError, match="both"):
        GeneratedToken(0, stat, 0, None)
    with pytest.raises(ValueError, match="invalid span"):
        GeneratedToken(0, stat, 2, 1)
    with pytest.raises(ValueError, match="generation_index"):
        GeneratedToken(-1, stat, None, None)
    with pytest.raises(ValueError, match="special tokens"):
        GeneratedToken(1, eos_stat, 0, 1)


def test_result_is_immutable() -> None:
    result = make_generator(FakeModel([0, EOS])).generate("Q?")
    assert isinstance(result, GeneratedAnswer)
    with pytest.raises(AttributeError):
        result.answer_text = "x"  # type: ignore[misc]


# --- mismatch and malformed output -------------------------------------------


def _with_prompt(generated: Sequence[int]) -> torch.Tensor:
    return torch.tensor([PROMPT_IDS + list(generated)])


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (FakeModel([0, EOS], logits=None), "no raw 'logits'"),
        (FakeModel([0, EOS], logits=(logit_row(0),)), "1 raw-logit steps for 2"),
        (FakeModel([0, EOS], logits=tuple(logit_row(t) for t in [0, 1, EOS])), "3 raw-logit"),
        (FakeModel([0, EOS], logits=(logit_row(0), logit_row(EOS, vocab=10))), "shape"),
        (FakeModel([0, EOS], logits=(logit_row(0)[0], logit_row(EOS)[0])), "shape"),
        (FakeModel([0], sequences=torch.tensor(PROMPT_IDS)), "2-D"),
        (FakeModel([0], sequences=_with_prompt([0]).repeat(2, 1)), "batch size 1"),
        (FakeModel([], sequences=_with_prompt([]), logits=()), "no tokens were generated"),
        (FakeModel([0, EOS], sequences=torch.tensor([[7, 1, 2, 3, 8, 0, EOS]])), "prompt tokens"),
        (FakeModel([0, 1, 2, 3, 4, 5, 6]), "more than max_new_tokens"),
        (FakeModel([0, EOS], logits=(logit_row(1), logit_row(EOS))), "argmax"),
    ],
)
def test_malformed_output_raises(model: FakeModel, message: str) -> None:
    with pytest.raises(GenerationError, match=message):
        make_generator(model).generate("Q?")


def test_non_finite_logits_fail_closed() -> None:
    # -inf keeps EOS as the argmax, so the failure comes from the statistics check.
    bad_row = logit_row(EOS)
    bad_row[0, 2] = -math.inf
    with pytest.raises(GenerationError, match="token statistics failed"):
        make_generator(FakeModel([0, EOS], logits=(logit_row(0), bad_row))).generate("Q?")


def test_missing_sequences_raise() -> None:
    class NoSequences(FakeModel):
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(logits=())

    with pytest.raises(GenerationError, match="sequences"):
        make_generator(NoSequences([0])).generate("Q?")


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_rejected(question: str) -> None:
    with pytest.raises(ValueError, match="question"):
        make_generator(FakeModel([0, EOS])).generate(question)


def test_metadata_must_match_tokenizer() -> None:
    bad = ModelMetadata(**{**_metadata_fields(), "tokenizer_size": 99})
    with pytest.raises(ValueError, match="tokenizer_size"):
        QwenGenerator(FakeModel([0]), FakeChatTokenizer(), CONFIG, bad)


def _metadata_fields() -> dict[str, Any]:
    return {name: getattr(METADATA, name) for name in METADATA.__dataclass_fields__}


# --- configuration -----------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"max_new_tokens": 0}, ValueError),
        ({"max_new_tokens": 1.5}, TypeError),
        ({"max_new_tokens": True}, TypeError),
        ({"num_alternatives": -1}, ValueError),
        ({"dtype": "float16"}, ValueError),
        ({"revision": ""}, ValueError),
        ({"revision": "main"}, ValueError),
        ({"revision": "989aa79"}, ValueError),
        ({"model_name": ""}, ValueError),
    ],
)
def test_invalid_config(overrides: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        PrimaryGenerationConfig(**overrides)


def test_default_config_pins_tested_qwen_revision() -> None:
    config = PrimaryGenerationConfig()
    assert config.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert config.device == "cuda:0"
    assert config.dtype == "bfloat16"
