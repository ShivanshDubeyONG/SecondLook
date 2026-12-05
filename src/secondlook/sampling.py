"""Controlled sampled-answer generation (``docs/DECISIONS.md`` D22).

Samples reuse the primary generator's loaded model, tokenizer and prompt path.
All samples come from one batched ``generate`` call run inside an isolated
random-number context seeded from the configuration, so the same configuration
and seed reproduce the same token IDs on the same hardware and software stack,
and the caller's global RNG state is restored afterwards.

No logits or token statistics are requested for samples. Out of scope here:
NLI, clustering, semantic entropy, caching.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import torch

from secondlook.generation import (
    GenerationError,
    ModelMetadata,
    QwenGenerator,
    sync_device,
)
from secondlook.offsets import decode_ids
from secondlook.prompting import PromptRecord, validate_prompt_record

__all__ = [
    "SampleSet",
    "SampledAnswer",
    "SamplingConfig",
    "generate_samples",
    "isolated_rng",
]

_MAX_SEED = 2**63 - 1


def _require_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    return value


def _require_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Explicit sampling settings. Defaults are the pinned Qwen revision's own
    ``generation_config.json`` sampling values, stated here rather than inherited
    (D22). ``max_new_tokens`` matches the primary answer default (D19).
    """

    num_samples: int = 5
    seed: int = 0
    max_new_tokens: int = 32
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.1

    def __post_init__(self) -> None:
        if _require_int("num_samples", self.num_samples) < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")
        if not 0 <= _require_int("seed", self.seed) <= _MAX_SEED:
            raise ValueError(f"seed must be in [0, 2**63 - 1], got {self.seed}")
        if _require_int("max_new_tokens", self.max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if _require_float("temperature", self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not 0.0 < _require_float("top_p", self.top_p) <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if _require_int("top_k", self.top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if _require_float("repetition_penalty", self.repetition_penalty) <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SampledAnswer:
    """One sampled answer.

    ``token_ids`` are the generated IDs up to and including the first EOS (or
    all of them if no EOS was produced). ``text`` excludes special tokens.
    """

    sample_index: int
    token_ids: tuple[int, ...]
    text: str
    stopped_on_eos: bool

    @property
    def is_truncated(self) -> bool:
        return not self.stopped_on_eos

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "token_ids": list(self.token_ids),
            "text": self.text,
            "stopped_on_eos": self.stopped_on_eos,
            "is_truncated": self.is_truncated,
        }


@dataclass(frozen=True, slots=True)
class SampleSet:
    """All sampled answers for one question, ordered by ``sample_index``.

    ``generation_seconds`` is wall-clock time for the batched call on this
    machine and varies between runs.
    """

    question: str
    prompt: PromptRecord
    prompt_text: str
    prompt_token_ids: tuple[int, ...]
    samples: tuple[SampledAnswer, ...]
    config: SamplingConfig
    model: ModelMetadata
    generation_seconds: float

    def __post_init__(self) -> None:
        validate_prompt_record(self.prompt, self.question, self.prompt_text)
        if [s.sample_index for s in self.samples] != list(range(self.config.num_samples)):
            raise ValueError("samples must be ordered with indices 0..num_samples-1")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "question": self.question,
            "prompt": self.prompt.to_dict(),
            "prompt_text": self.prompt_text,
            "prompt_token_ids": list(self.prompt_token_ids),
            "samples": [s.to_dict() for s in self.samples],
            "config": self.config.to_dict(),
            "model": {**asdict(self.model), "eos_token_ids": list(self.model.eos_token_ids)},
            "generation_seconds": self.generation_seconds,
        }


@contextmanager
def isolated_rng(seed: int) -> Iterator[None]:
    """Seed CPU and every CUDA device inside the block; restore all states afterwards."""
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)  # seeds the CPU generator and every CUDA device
        yield


def _sampling_generation_config(
    config: SamplingConfig, eos_token_ids: Sequence[int], pad_token_id: int
) -> Any:
    from transformers import GenerationConfig

    config_cls: Any = GenerationConfig
    return config_cls(
        do_sample=True,
        num_beams=1,
        num_return_sequences=1,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        repetition_penalty=config.repetition_penalty,
        eos_token_id=list(eos_token_ids),
        pad_token_id=pad_token_id,
        return_dict_in_generate=True,
        output_logits=False,
        output_scores=False,
    )


def _parse_batch(
    output: Any,
    prompt_ids: Sequence[int],
    config: SamplingConfig,
    eos_ids: frozenset[int],
    pad_id: int,
) -> list[tuple[list[int], bool]]:
    """Split each row into generated IDs (trimmed after the first EOS) and EOS status."""
    sequences = getattr(output, "sequences", None)
    if not isinstance(sequences, torch.Tensor) or sequences.dim() != 2:
        raise GenerationError("generate() output has no 2-D 'sequences' tensor")
    if sequences.shape[0] != config.num_samples:
        raise GenerationError(
            f"expected {config.num_samples} sampled sequences, got {sequences.shape[0]}"
        )
    n_prompt = len(prompt_ids)
    n_generated = sequences.shape[1] - n_prompt
    if n_generated < 1:
        raise GenerationError("no tokens were generated")
    if n_generated > config.max_new_tokens:
        raise GenerationError(
            f"{n_generated} tokens generated, more than max_new_tokens={config.max_new_tokens}"
        )

    rows: list[tuple[list[int], bool]] = []
    for index, row in enumerate(sequences.tolist()):
        ids = [int(i) for i in row]
        if ids[:n_prompt] != list(prompt_ids):
            raise GenerationError(f"sample {index} does not start with the prompt tokens")
        generated = ids[n_prompt:]
        eos_at = next((i for i, t in enumerate(generated) if t in eos_ids), None)
        if eos_at is None:
            rows.append((generated, False))
            continue
        # After the first EOS a finished row may contain only padding.
        if any(t != pad_id for t in generated[eos_at + 1 :]):
            raise GenerationError(f"sample {index} has non-padding tokens after EOS")
        rows.append((generated[: eos_at + 1], True))
    return rows


def generate_samples(generator: QwenGenerator, question: str, config: SamplingConfig) -> SampleSet:
    """Generate ``config.num_samples`` sampled answers in one batched call.

    Raises:
        ValueError: if the question is empty.
        GenerationError: if the batch output is malformed.
    """
    encoded_prompt = generator.encode_prompt(question)  # the same prompt as the primary answer
    prompt_ids = list(encoded_prompt.prompt_token_ids)
    metadata = generator.metadata
    device = generator.config.device
    eos_ids = frozenset(metadata.eos_token_ids)
    special_ids = frozenset(int(i) for i in generator.tokenizer.all_special_ids)

    input_ids = torch.tensor([prompt_ids] * config.num_samples, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    gen_config = _sampling_generation_config(config, metadata.eos_token_ids, metadata.pad_token_id)

    timer = generator.timer
    sync_device(device)
    t0 = timer()
    with isolated_rng(config.seed), torch.inference_mode():
        output = generator.model.generate(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=gen_config
        )
    sync_device(device)
    generation_seconds = timer() - t0

    rows = _parse_batch(output, prompt_ids, config, eos_ids, metadata.pad_token_id)
    del output
    samples = tuple(
        SampledAnswer(
            sample_index=index,
            token_ids=tuple(ids),
            text=decode_ids(generator.tokenizer, [t for t in ids if t not in special_ids]),
            stopped_on_eos=stopped,
        )
        for index, (ids, stopped) in enumerate(rows)
    )
    return SampleSet(
        question=question,
        prompt=encoded_prompt.record,
        prompt_text=encoded_prompt.prompt_text,
        prompt_token_ids=encoded_prompt.prompt_token_ids,
        samples=samples,
        config=config,
        model=metadata,
        generation_seconds=generation_seconds,
    )
