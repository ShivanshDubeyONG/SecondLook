"""Primary-answer generation with a local Qwen model and per-token statistics.

One deterministic greedy answer per question. Token statistics are computed
from the raw logits of each generation step (``docs/DECISIONS.md`` D13, D18)
and describe the model's next-token distribution only. They are not
correctness probabilities for a token, phrase or answer.

Character offsets come from ``secondlook.offsets`` and are omitted, never
estimated, when they cannot be verified.

Out of scope here: sampling, NLI, clustering, caching.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import torch

from secondlook.features import BasicTokenFeatures, compute_basic_token_features
from secondlook.offsets import OffsetTokenizer, compute_character_offsets
from secondlook.prompting import PromptConfig, PromptRecord, validate_prompt_record
from secondlook.token_stats import TokenizerLike, TokenStatistic, compute_token_statistic

__all__ = [
    "QWEN_MODEL_NAME",
    "QWEN_REVISION",
    "ChatTokenizer",
    "EmptyAnswerError",
    "EncodedPrompt",
    "GeneratedAnswer",
    "GeneratedToken",
    "GenerationError",
    "ModelMetadata",
    "PrimaryGenerationConfig",
    "QwenGenerator",
]

QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# Revision tested in the feasibility spikes (DECISIONS.md D12).
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

_SUPPORTED_DTYPES: Mapping[str, torch.dtype] = {"bfloat16": torch.bfloat16}
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


class GenerationError(RuntimeError):
    """Generation produced output that cannot be trusted; the caller must fail closed."""


class EmptyAnswerError(GenerationError):
    """The generated answer contains no non-special tokens."""


class ChatTokenizer(TokenizerLike, OffsetTokenizer, Protocol):
    """The subset of a Hugging Face chat tokenizer the generator needs."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str: ...

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class PrimaryGenerationConfig:
    """Configuration for one deterministic greedy primary answer.

    ``max_new_tokens`` and ``num_alternatives`` defaults are provisional (D19).
    ``prompt`` is the versioned chat prompt (D25), shared with sampling; the
    chat template's own default system prompt is never used.
    """

    model_name: str = QWEN_MODEL_NAME
    revision: str = QWEN_REVISION
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_new_tokens: int = 32
    num_alternatives: int = 5
    prompt: PromptConfig = field(default_factory=PromptConfig)

    def __post_init__(self) -> None:
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"dtype must be one of {sorted(_SUPPORTED_DTYPES)}, got {self.dtype!r}"
            )
        for name in ("max_new_tokens", "num_alternatives"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if not isinstance(self.prompt, PromptConfig):
            raise TypeError(f"prompt must be a PromptConfig, got {type(self.prompt).__name__}")
        if self.num_alternatives < 0:
            raise ValueError(f"num_alternatives must be >= 0, got {self.num_alternatives}")
        if not self.model_name:
            raise ValueError("model_name must be non-empty")
        if not _COMMIT_SHA.fullmatch(self.revision):
            raise ValueError(
                f"revision must be a full 40-character commit SHA, got {self.revision!r}"
            )

    def decoding_parameters(self) -> dict[str, Any]:
        """The decoding parameters passed to ``generate`` (besides special-token IDs)."""
        return {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": 1.0,
            "logits_for_statistics": "raw",
        }


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """What was actually loaded. No local filesystem paths are recorded."""

    model_name: str
    revision: str
    device: str
    dtype: str
    model_vocab_size: int
    tokenizer_size: int
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    transformers_version: str
    torch_version: str


@dataclass(frozen=True, slots=True)
class EncodedPrompt:
    """The versioned prompt for one question as rendered and tokenized."""

    record: PromptRecord
    prompt_text: str
    prompt_token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GeneratedToken:
    """One generated token: its position, statistics and character span.

    ``char_start``/``char_end`` index ``GeneratedAnswer.answer_text`` (end
    exclusive). Both are ``None`` for special tokens and whenever offsets are
    unavailable for the answer.
    """

    generation_index: int
    statistic: TokenStatistic
    char_start: int | None
    char_end: int | None

    def __post_init__(self) -> None:
        if self.generation_index < 0:
            raise ValueError("generation_index must be >= 0")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be None")
        if self.char_start is not None and self.char_end is not None:
            if not 0 <= self.char_start <= self.char_end:
                raise ValueError(f"invalid span ({self.char_start}, {self.char_end})")
            if self.statistic.is_special_token:
                raise ValueError("special tokens have no character span")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_index": self.generation_index,
            "statistic": self.statistic.to_dict(),
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    """One greedy primary answer with its generated tokens.

    ``answer_text`` is the decoded non-special generated tokens. ``tokens``
    holds every generated token in order, special tokens included, each with
    its statistics and character span. ``basic_token_features`` is computed
    from ``tokens`` (special tokens excluded, offsets unused). Timings are
    wall-clock seconds on this machine and vary between runs.
    """

    question: str
    prompt: PromptRecord
    prompt_text: str
    prompt_token_ids: tuple[int, ...]
    answer_text: str
    stopped_on_eos: bool
    tokens: tuple[GeneratedToken, ...]
    character_offsets_available: bool
    character_offsets_unavailable_reason: str | None
    basic_token_features: BasicTokenFeatures
    config: PrimaryGenerationConfig
    decoding_parameters: Mapping[str, Any] = field(hash=False)
    model: ModelMetadata
    generation_seconds: float
    token_statistics_seconds: float

    def __post_init__(self) -> None:
        validate_prompt_record(self.prompt, self.question, self.prompt_text)
        if self.prompt.prompt_version != self.config.prompt.prompt_version:
            raise ValueError("prompt version does not match the generation config")
        if [t.generation_index for t in self.tokens] != list(range(len(self.tokens))):
            raise ValueError("tokens must be in generation order with indices 0..n-1")
        if self.character_offsets_available != (self.character_offsets_unavailable_reason is None):
            raise ValueError("a reason is required exactly when offsets are unavailable")
        if not self.character_offsets_available and any(
            t.char_start is not None for t in self.tokens
        ):
            raise ValueError("offsets are unavailable but a token has a span")
        n = len(self.answer_text)
        if any(t.char_end is not None and t.char_end > n for t in self.tokens):
            raise ValueError("a token span exceeds the answer text")
        expected = compute_basic_token_features(
            [t.statistic for t in self.tokens], stopped_on_eos=self.stopped_on_eos
        )
        if self.basic_token_features != expected:
            raise ValueError("basic_token_features do not match tokens")

    @property
    def generated_token_ids(self) -> tuple[int, ...]:
        return tuple(t.statistic.token_id for t in self.tokens)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "question": self.question,
            "prompt": self.prompt.to_dict(),
            "prompt_text": self.prompt_text,
            "prompt_token_ids": list(self.prompt_token_ids),
            "answer_text": self.answer_text,
            "stopped_on_eos": self.stopped_on_eos,
            "tokens": [t.to_dict() for t in self.tokens],
            "character_offsets_available": self.character_offsets_available,
            "character_offsets_unavailable_reason": self.character_offsets_unavailable_reason,
            "basic_token_features": self.basic_token_features.to_dict(),
            "config": asdict(self.config),
            "decoding_parameters": dict(self.decoding_parameters),
            "model": {**asdict(self.model), "eos_token_ids": list(self.model.eos_token_ids)},
            "generation_seconds": self.generation_seconds,
            "token_statistics_seconds": self.token_statistics_seconds,
        }


def sync_device(device: str) -> None:
    """Wait for queued CUDA work so wall-clock timings are complete."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class QwenGenerator:
    """Generates one greedy primary answer and its token statistics.

    Use :meth:`load` for the real model. The constructor accepts any objects
    with the same interface so the logic can be tested without Qwen.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: ChatTokenizer,
        config: PrimaryGenerationConfig,
        metadata: ModelMetadata,
        *,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not metadata.eos_token_ids:
            raise ValueError("metadata.eos_token_ids must not be empty")
        if metadata.tokenizer_size != len(tokenizer):
            raise ValueError("metadata.tokenizer_size does not match the tokenizer")
        self._model = model
        self._tokenizer = tokenizer
        self._config = config
        self._metadata = metadata
        self._timer = timer
        self._eos_ids = frozenset(metadata.eos_token_ids)
        self._special_ids = frozenset(int(i) for i in tokenizer.all_special_ids)

    @property
    def config(self) -> PrimaryGenerationConfig:
        return self._config

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def model(self) -> Any:
        """The loaded model, shared with other generation paths (for example sampling)."""
        return self._model

    @property
    def tokenizer(self) -> ChatTokenizer:
        return self._tokenizer

    @property
    def timer(self) -> Callable[[], float]:
        return self._timer

    @classmethod
    def load(
        cls,
        config: PrimaryGenerationConfig,
        cache_dir: str | os.PathLike[str],
        *,
        local_files_only: bool = True,
    ) -> QwenGenerator:
        """Load the pinned model and tokenizer from ``cache_dir`` (a Hugging Face hub cache).

        Remote code and Hub kernels are disabled. With ``local_files_only``
        (the default) nothing is downloaded.
        """
        # Must be set before transformers reads it; Hub kernels are never used.
        os.environ["USE_HUB_KERNELS"] = "NO"
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        common: dict[str, Any] = {
            "revision": config.revision,
            "cache_dir": str(Path(cache_dir)),
            "local_files_only": local_files_only,
            "trust_remote_code": False,
        }
        tokenizer: Any = AutoTokenizer.from_pretrained(config.model_name, **common)
        model: Any = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=_SUPPORTED_DTYPES[config.dtype],
            device_map=config.device,
            use_kernels=False,
            **common,
        )
        model.eval()

        # The revision is a full commit SHA, so the cache resolves exactly that
        # snapshot. Transformers may also report the hash it loaded; if so, it must match.
        loaded_revision = getattr(model.config, "_commit_hash", None)
        if loaded_revision is not None and loaded_revision != config.revision:
            raise GenerationError(
                f"loaded revision {loaded_revision!r} does not match requested {config.revision!r}"
            )

        default_cfg = model.generation_config
        eos = default_cfg.eos_token_id
        eos_ids = tuple(sorted({int(e) for e in (eos if isinstance(eos, list) else [eos])}))
        pad = default_cfg.pad_token_id
        pad_id = int(pad if pad is not None else tokenizer.pad_token_id)
        # Replace the model's sampling defaults (temperature, top_p, top_k,
        # repetition_penalty) so they cannot be merged into greedy decoding.
        clean_config: Any = GenerationConfig
        model.generation_config = clean_config(
            bos_token_id=default_cfg.bos_token_id, eos_token_id=list(eos_ids), pad_token_id=pad_id
        )

        metadata = ModelMetadata(
            model_name=config.model_name,
            revision=config.revision,
            device=str(next(model.parameters()).device),
            dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
            model_vocab_size=int(model.config.vocab_size),
            tokenizer_size=len(tokenizer),
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
            transformers_version=transformers.__version__,
            torch_version=torch.__version__,
        )
        return cls(model, cast(ChatTokenizer, tokenizer), config, metadata)

    def _generate_kwargs(self) -> dict[str, Any]:
        from transformers import GenerationConfig

        params = self._config.decoding_parameters()
        config_cls: Any = GenerationConfig
        gen_cfg = config_cls(
            do_sample=params["do_sample"],
            num_beams=params["num_beams"],
            max_new_tokens=params["max_new_tokens"],
            repetition_penalty=params["repetition_penalty"],
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=list(self._metadata.eos_token_ids),
            pad_token_id=self._metadata.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
            output_scores=False,
        )
        return {"generation_config": gen_cfg}

    def encode_prompt(self, question: str) -> EncodedPrompt:
        """Build, render and tokenize the versioned chat prompt.

        Primary and sampled generation both use this method, so they share one
        prompt. The question is passed through unchanged.
        """
        record = self._config.prompt.build(question)
        prompt_text = self._tokenizer.apply_chat_template(
            record.chat_messages(), tokenize=False, add_generation_prompt=True
        )
        if not isinstance(prompt_text, str):
            raise GenerationError("chat template did not return a string")
        validate_prompt_record(record, question, prompt_text)
        # The chat template already contains the special tokens it needs.
        encoded = self._tokenizer(prompt_text, add_special_tokens=False)
        prompt_ids = tuple(int(i) for i in encoded["input_ids"])
        if not prompt_ids:
            raise GenerationError("prompt tokenized to zero tokens")
        return EncodedPrompt(record=record, prompt_text=prompt_text, prompt_token_ids=prompt_ids)

    def generate(self, question: str) -> GeneratedAnswer:
        """Generate one greedy answer. Raises :class:`GenerationError` on malformed output."""
        encoded_prompt = self.encode_prompt(question)
        prompt_ids = list(encoded_prompt.prompt_token_ids)
        device = self._config.device
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        sync_device(device)
        t0 = self._timer()
        with torch.inference_mode():
            output = self._model.generate(
                input_ids=input_ids, attention_mask=attention_mask, **self._generate_kwargs()
            )
        sync_device(device)
        generation_seconds = self._timer() - t0

        generated_ids, step_logits = self._split_output(output, prompt_ids)
        del output

        sync_device(device)
        t1 = self._timer()
        statistics = self._token_statistics(generated_ids, step_logits)
        sync_device(device)
        token_statistics_seconds = self._timer() - t1
        del step_logits  # raw full-vocabulary logits are not kept (ARCHITECTURE.md §6)

        offsets = compute_character_offsets(self._tokenizer, generated_ids, self._special_ids)
        tokens = tuple(
            GeneratedToken(
                generation_index=index,
                statistic=statistic,
                char_start=None if span is None else span[0],
                char_end=None if span is None else span[1],
            )
            for index, (statistic, span) in enumerate(zip(statistics, offsets.spans, strict=True))
        )
        stopped_on_eos = generated_ids[-1] in self._eos_ids
        if all(t.statistic.is_special_token for t in tokens):
            raise EmptyAnswerError("answer has no non-special tokens")
        try:
            features = compute_basic_token_features(statistics, stopped_on_eos=stopped_on_eos)
        except ValueError as exc:
            raise GenerationError(f"basic token features failed: {exc}") from exc
        return GeneratedAnswer(
            question=question,
            prompt=encoded_prompt.record,
            prompt_text=encoded_prompt.prompt_text,
            prompt_token_ids=encoded_prompt.prompt_token_ids,
            answer_text=offsets.answer_text,
            stopped_on_eos=stopped_on_eos,
            tokens=tokens,
            character_offsets_available=offsets.available,
            character_offsets_unavailable_reason=offsets.unavailable_reason,
            basic_token_features=features,
            config=self._config,
            decoding_parameters=self._config.decoding_parameters(),
            model=self._metadata,
            generation_seconds=generation_seconds,
            token_statistics_seconds=token_statistics_seconds,
        )

    def _split_output(
        self, output: Any, prompt_ids: Sequence[int]
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Separate generated IDs from the prompt and pair each with one raw-logit row."""
        sequences = getattr(output, "sequences", None)
        logits = getattr(output, "logits", None)
        if not isinstance(sequences, torch.Tensor) or sequences.dim() != 2:
            raise GenerationError("generate() output has no 2-D 'sequences' tensor")
        if sequences.shape[0] != 1:
            raise GenerationError(f"expected batch size 1, got {sequences.shape[0]}")
        if not isinstance(logits, (tuple, list)):
            raise GenerationError("generate() output has no raw 'logits' (output_logits=True)")

        n_prompt = len(prompt_ids)
        seq = [int(i) for i in sequences[0].tolist()]
        if len(seq) <= n_prompt:
            raise GenerationError("no tokens were generated")
        if seq[:n_prompt] != list(prompt_ids):
            raise GenerationError("output sequence does not start with the prompt tokens")
        generated = seq[n_prompt:]

        if len(generated) > self._config.max_new_tokens:
            raise GenerationError(
                f"{len(generated)} tokens generated, more than max_new_tokens="
                f"{self._config.max_new_tokens}"
            )
        if len(logits) != len(generated):
            raise GenerationError(
                f"{len(logits)} raw-logit steps for {len(generated)} generated tokens"
            )
        for pos, token_id in enumerate(generated[:-1]):
            if token_id in self._eos_ids:
                raise GenerationError(f"EOS token {token_id} at position {pos} is not last")

        rows: list[torch.Tensor] = []
        vocab = self._metadata.model_vocab_size
        for step, (token_id, step_logits) in enumerate(zip(generated, logits, strict=True)):
            if not isinstance(step_logits, torch.Tensor) or tuple(step_logits.shape) != (1, vocab):
                shape = getattr(step_logits, "shape", None)
                raise GenerationError(
                    f"raw logits at step {step} have shape {shape}, expected (1, {vocab})"
                )
            row = step_logits[0]
            # Greedy with no logits processors selects the raw-logit argmax. A
            # mismatch means misalignment or a processor altered the choice.
            argmax = int(torch.argmax(row).item())
            if argmax != token_id:
                raise GenerationError(
                    f"step {step}: generated token {token_id} is not the raw-logit argmax {argmax}"
                )
            rows.append(row)
        return generated, rows

    def _token_statistics(
        self, generated_ids: Sequence[int], rows: Sequence[torch.Tensor]
    ) -> tuple[TokenStatistic, ...]:
        try:
            return tuple(
                compute_token_statistic(
                    row, token_id, self._tokenizer, self._config.num_alternatives
                )
                for token_id, row in zip(generated_ids, rows, strict=True)
            )
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise GenerationError(f"token statistics failed: {exc}") from exc
