"""Tests for secondlook.sampling with SYNTHETIC fake model/tokenizer objects.

Nothing here downloads or loads Qwen. Like Qwen, the fake has two EOS IDs and
its pad ID equals one of them. Fake outputs never feed reported results.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from secondlook.generation import (
    GenerationError,
    ModelMetadata,
    PrimaryGenerationConfig,
    QwenGenerator,
)
from secondlook.prompting import PromptConfig
from secondlook.sampling import SampleSet, SamplingConfig, generate_samples, isolated_rng

TOKENIZER_SIZE = 10
IM_END, END_OF_TEXT = 9, 8  # both EOS; END_OF_TEXT is also the pad ID
PAD = END_OF_TEXT
SPECIAL_IDS = [END_OF_TEXT, IM_END]
PROMPT_IDS = [END_OF_TEXT, 1, 2, 3]
FAKE_REVISION = "0" * 40  # synthetic commit SHA


class FakeTokenizer:
    _TEXT = "abcdefgh"

    def __init__(self) -> None:
        self.conversations: list[list[dict[str, str]]] = []

    @property
    def all_special_ids(self) -> list[int]:
        return list(SPECIAL_IDS)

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
        return "".join(self._TEXT[i] if i < 8 else f"<{i}>" for i in token_ids)

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        self.conversations.append([dict(m) for m in conversation])
        if not conversation or conversation[0]["role"] != "system":
            conversation = [{"role": "system", "content": "DEFAULT"}, *conversation]
        return "".join(f"[{m['role']}]{m['content']}" for m in conversation) + "[assistant]"

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]:
        assert add_special_tokens is False
        return {"input_ids": list(PROMPT_IDS)}


class FakeSamplingModel:
    """Draws random non-special tokens from the torch CPU RNG, or returns scripted rows."""

    def __init__(self, scripted: Sequence[Sequence[int]] | None = None, *, length: int = 4) -> None:
        self.scripted = scripted
        self.length = length
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        prompt = kwargs["input_ids"]
        if self.scripted is not None:
            generated = torch.tensor([list(r) for r in self.scripted], dtype=torch.long)
        else:
            generated = torch.randint(0, 8, (prompt.shape[0], self.length))
        rows = generated.shape[0]
        return SimpleNamespace(sequences=torch.cat([prompt[:1].repeat(rows, 1), generated], dim=1))


METADATA = ModelMetadata(
    model_name="fake/model",
    revision=FAKE_REVISION,
    device="cpu",
    dtype="bfloat16",
    model_vocab_size=12,
    tokenizer_size=TOKENIZER_SIZE,
    eos_token_ids=(END_OF_TEXT, IM_END),
    pad_token_id=PAD,
    transformers_version="fake",
    torch_version="fake",
)


def make_generator(model: FakeSamplingModel) -> QwenGenerator:
    config = PrimaryGenerationConfig(model_name="fake/model", revision=FAKE_REVISION, device="cpu")
    ticks = iter(range(1000))
    return QwenGenerator(model, FakeTokenizer(), config, METADATA, timer=lambda: float(next(ticks)))


CONFIG = SamplingConfig(max_new_tokens=5)


def sample(model: FakeSamplingModel, config: SamplingConfig = CONFIG) -> SampleSet:
    return generate_samples(make_generator(model), "Q?", config)


SCRIPTED = [
    [0, 1, IM_END, PAD, PAD],  # EOS then padding
    [2, END_OF_TEXT, PAD, PAD, PAD],  # pad-valued EOS
    [IM_END, PAD, PAD, PAD, PAD],  # empty answer
    [3, 4, 5, 6, 7],  # truncated
    [4, END_OF_TEXT, 5, IM_END, PAD],  # malformed: non-padding token after EOS
]


# --- one batched call, ordered outputs -------------------------------------------


def test_one_batched_call_with_explicit_parameters() -> None:
    model = FakeSamplingModel()
    sample(model)
    assert len(model.calls) == 1
    call = model.calls[0]
    assert torch.equal(call["input_ids"], torch.tensor([PROMPT_IDS] * 5))
    assert torch.equal(call["attention_mask"], torch.ones(5, len(PROMPT_IDS), dtype=torch.long))
    cfg = call["generation_config"]
    assert cfg.do_sample is True
    assert cfg.num_beams == 1
    assert cfg.num_return_sequences == 1
    assert cfg.max_new_tokens == 5
    assert cfg.temperature == 0.7
    assert cfg.top_p == 0.8
    assert cfg.top_k == 20
    assert cfg.repetition_penalty == 1.1
    assert cfg.eos_token_id == [END_OF_TEXT, IM_END]
    assert cfg.pad_token_id == PAD
    assert cfg.output_logits is False
    assert cfg.output_scores is False


def test_exactly_five_ordered_outputs_by_default() -> None:
    result = sample(FakeSamplingModel())
    assert SamplingConfig().num_samples == 5
    assert [s.sample_index for s in result.samples] == [0, 1, 2, 3, 4]


def test_row_order_is_preserved() -> None:
    rows = [[i, IM_END, PAD, PAD, PAD] for i in range(5)]
    result = sample(FakeSamplingModel(rows))
    assert [s.text for s in result.samples] == ["a", "b", "c", "d", "e"]


def test_prompt_tokens_are_separated_and_shared_with_primary_path() -> None:
    gen = make_generator(FakeSamplingModel())
    result = generate_samples(gen, "Q?", CONFIG)
    assert result.prompt_token_ids == tuple(PROMPT_IDS)
    encoded = gen.encode_prompt("Q?")
    assert result.prompt_text == encoded.prompt_text
    assert result.prompt == encoded.record
    assert result.prompt_text.startswith("[system]You answer factual questions")
    assert "DEFAULT" not in result.prompt_text
    for s in result.samples:
        assert len(s.token_ids) == 4
        assert all(t < 8 for t in s.token_ids)


# --- EOS trimming, padding, truncation ---------------------------------------------


def test_eos_trimming_padding_and_truncation() -> None:
    result = sample(FakeSamplingModel([*SCRIPTED[:4], [5, 6, IM_END, PAD, PAD]]))
    s0, s1, s2, s3, s4 = result.samples
    assert (s0.token_ids, s0.text, s0.stopped_on_eos) == ((0, 1, IM_END), "ab", True)
    assert (s1.token_ids, s1.text, s1.stopped_on_eos) == ((2, END_OF_TEXT), "c", True)
    assert (s2.token_ids, s2.text, s2.stopped_on_eos) == ((IM_END,), "", True)
    assert (s3.token_ids, s3.text, s3.stopped_on_eos) == ((3, 4, 5, 6, 7), "defgh", False)
    assert s3.is_truncated is True
    assert s0.is_truncated is False
    assert s4.text == "fg"


def test_tokens_after_eos_other_than_padding_are_rejected() -> None:
    rows = [[0, IM_END, PAD, PAD, PAD]] * 4 + [SCRIPTED[4]]
    with pytest.raises(GenerationError, match="non-padding tokens after EOS"):
        sample(FakeSamplingModel(rows))


# --- malformed batches --------------------------------------------------------------


@pytest.mark.parametrize("rows", [4, 6, 1])
def test_wrong_batch_size_rejected(rows: int) -> None:
    with pytest.raises(GenerationError, match="expected 5 sampled sequences"):
        sample(FakeSamplingModel([[0, IM_END, PAD, PAD, PAD]] * rows))


def test_prompt_mismatch_rejected() -> None:
    class BadPrompt(FakeSamplingModel):
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            out = super().generate(**kwargs)
            out.sequences[2, 0] = 7
            return out

    with pytest.raises(GenerationError, match="sample 2 does not start with the prompt"):
        sample(BadPrompt())


@pytest.mark.parametrize(
    ("sequences", "message"),
    [
        (None, "sequences"),
        (torch.tensor([*PROMPT_IDS, 0]), "2-D"),
        (torch.tensor([PROMPT_IDS] * 5), "no tokens were generated"),
        (torch.tensor([PROMPT_IDS + [0] * 6] * 5), "more than max_new_tokens"),
    ],
)
def test_malformed_sequences_rejected(sequences: torch.Tensor | None, message: str) -> None:
    class Malformed(FakeSamplingModel):
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(sequences=sequences)

    with pytest.raises(GenerationError, match=message):
        sample(Malformed())


def test_empty_question_rejected() -> None:
    with pytest.raises(ValueError, match="question"):
        generate_samples(make_generator(FakeSamplingModel()), " ", CONFIG)


# --- reproducibility and RNG isolation -----------------------------------------------


def test_same_seed_reproduces_token_ids() -> None:
    a = sample(FakeSamplingModel(), dataclasses.replace(CONFIG, seed=123))
    b = sample(FakeSamplingModel(), dataclasses.replace(CONFIG, seed=123))
    assert [s.token_ids for s in a.samples] == [s.token_ids for s in b.samples]


def test_different_seed_changes_fake_draws() -> None:
    a = sample(FakeSamplingModel(), dataclasses.replace(CONFIG, seed=1))
    b = sample(FakeSamplingModel(), dataclasses.replace(CONFIG, seed=2))
    assert [s.token_ids for s in a.samples] != [s.token_ids for s in b.samples]


def test_global_cpu_rng_state_is_restored() -> None:
    torch.manual_seed(999)
    before = torch.get_rng_state()
    sample(FakeSamplingModel(), dataclasses.replace(CONFIG, seed=5))
    assert torch.equal(torch.get_rng_state(), before)
    # The next global draw is the same as if sampling had never run.
    after_sampling = torch.rand(3)
    torch.manual_seed(999)
    assert torch.equal(torch.rand(3), after_sampling)


def test_rng_state_is_restored_when_generation_fails() -> None:
    torch.manual_seed(7)
    before = torch.get_rng_state()

    class Boom(FakeSamplingModel):
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            torch.rand(10)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        sample(Boom())
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_rng_state_is_restored() -> None:
    before = [torch.cuda.get_rng_state(d) for d in range(torch.cuda.device_count())]
    with isolated_rng(42):
        torch.rand(4, device="cuda:0")
    after = [torch.cuda.get_rng_state(d) for d in range(torch.cuda.device_count())]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


# --- serialization --------------------------------------------------------------------


def test_serialization_is_deterministic() -> None:
    a = json.dumps(sample(FakeSamplingModel([*SCRIPTED[:4], SCRIPTED[0]])).to_dict())
    b = json.dumps(sample(FakeSamplingModel([*SCRIPTED[:4], SCRIPTED[0]])).to_dict())
    assert a == b
    data = json.loads(a)
    assert list(data) == [
        "question",
        "prompt",
        "prompt_text",
        "prompt_token_ids",
        "samples",
        "config",
        "model",
        "generation_seconds",
    ]
    assert data["config"] == {
        "num_samples": 5,
        "seed": 0,
        "max_new_tokens": 5,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.1,
    }
    assert data["model"]["revision"] == FAKE_REVISION
    assert list(data["samples"][0]) == [
        "sample_index",
        "token_ids",
        "text",
        "stopped_on_eos",
        "is_truncated",
    ]
    assert data["samples"][3]["is_truncated"] is True
    assert data["generation_seconds"] == 1.0


def test_sample_set_rejects_misordered_samples() -> None:
    result = sample(FakeSamplingModel())
    with pytest.raises(ValueError, match="ordered"):
        dataclasses.replace(result, samples=tuple(reversed(result.samples)))


# --- configuration ----------------------------------------------------------------------


def test_defaults_are_pinned_qwen_generation_config_values() -> None:
    assert SamplingConfig() == SamplingConfig(
        num_samples=5,
        seed=0,
        max_new_tokens=32,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repetition_penalty=1.1,
    )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"num_samples": 0}, ValueError),
        ({"num_samples": 2.0}, TypeError),
        ({"seed": -1}, ValueError),
        ({"seed": 2**63}, ValueError),
        ({"seed": True}, TypeError),
        ({"max_new_tokens": 0}, ValueError),
        ({"temperature": 0.0}, ValueError),
        ({"temperature": float("nan")}, ValueError),
        ({"temperature": "0.7"}, TypeError),
        ({"top_p": 0.0}, ValueError),
        ({"top_p": 1.5}, ValueError),
        ({"top_k": 0}, ValueError),
        ({"top_k": 20.0}, TypeError),
        ({"repetition_penalty": 0.0}, ValueError),
        ({"repetition_penalty": float("inf")}, ValueError),
    ],
)
def test_invalid_sampling_config(overrides: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        SamplingConfig(**overrides)


# --- prompt contract --------------------------------------------------------------------


def test_sampling_sends_the_same_chat_messages_as_the_primary_path() -> None:
    gen = make_generator(FakeSamplingModel())
    tok = gen.tokenizer
    assert isinstance(tok, FakeTokenizer)
    primary_prompt = gen.encode_prompt("Who painted the Mona Lisa?")
    result = generate_samples(gen, "Who painted the Mona Lisa?", CONFIG)
    assert tok.conversations[0] == tok.conversations[1]
    assert tok.conversations[1] == [
        {
            "role": "system",
            "content": "You answer factual questions with only the shortest direct answer. "
            "Do not explain, justify, or restate the question.",
        },
        {"role": "user", "content": "Who painted the Mona Lisa?"},
    ]
    assert result.prompt == primary_prompt.record
    assert result.prompt_token_ids == primary_prompt.prompt_token_ids


def test_sample_set_serializes_prompt_metadata() -> None:
    data = sample(FakeSamplingModel()).to_dict()
    assert data["prompt"]["prompt_version"] == "concise_short_answer_v1"
    assert data["prompt"]["messages"][1] == {"role": "user", "content": "Q?"}
    assert data["prompt"]["messages"][0]["content"].startswith("You answer factual questions")


def test_sample_set_rejects_mismatched_prompt() -> None:
    result = sample(FakeSamplingModel())
    other = PromptConfig().build("Another question?")
    with pytest.raises(ValueError, match="does not match the frozen prompt"):
        dataclasses.replace(result, prompt=other)


@pytest.mark.parametrize("question", [None, 7])
def test_sampling_rejects_non_string_question(question: object) -> None:
    with pytest.raises(ValueError, match="question must be a string"):
        generate_samples(make_generator(FakeSamplingModel()), question, CONFIG)  # type: ignore[arg-type]
