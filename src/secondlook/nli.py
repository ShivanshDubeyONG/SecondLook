"""Question-aware directed NLI scoring (``docs/DECISIONS.md`` D23).

Every ordered non-self pair of answers is scored with the pinned NLI
checkpoint. A→B and B→A are separate records with their full label
distributions and the exact input texts. No equivalence rule, threshold or
clustering is applied here; the argmax label is diagnostic output only.

Scientific boundary: the primary answer may be scored against the samples so a
UI can later relate it to their clusters. Cluster frequencies,
``dominant_cluster_share``, ``cluster_count`` and ``sample_semantic_entropy``
are computed from the stochastic samples only; the greedy primary answer must
not contribute to them (EXPERIMENT_CONTRACT.md §4).
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

__all__ = [
    "LABELS",
    "NLI_MODEL_ID",
    "NLI_REVISION",
    "AnswerKind",
    "DirectedPairScore",
    "DirectedScoringResult",
    "NLIAnswer",
    "NLIConfig",
    "NLIError",
    "NLIScorer",
    "expected_pair_order",
    "format_nli_text",
    "parse_label_mapping",
]

NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-small"
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
LABELS = ("contradiction", "entailment", "neutral")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_PROBABILITY_SUM_TOLERANCE = 1e-4


class NLIError(ValueError):
    """NLI input or output cannot be trusted; the caller must fail closed."""


class AnswerKind:
    PRIMARY = "primary"
    SAMPLE = "sample"


def format_nli_text(question: str, answer: str) -> str:
    """The production NLI input for one answer (D23)."""
    return f"Question: {question}\nAnswer: {answer}"


@dataclass(frozen=True, slots=True)
class NLIConfig:
    model_id: str = NLI_MODEL_ID
    revision: str = NLI_REVISION
    device: str = "cuda:0"
    dtype: str = "float32"
    max_length: int = 512
    batch_size: int = 32

    def __post_init__(self) -> None:
        if not self.model_id:
            raise NLIError("model_id must be non-empty")
        if not _COMMIT_SHA.fullmatch(self.revision):
            raise NLIError(
                f"revision must be a full 40-character commit SHA, got {self.revision!r}"
            )
        if self.dtype != "float32":
            raise NLIError(f"only float32 is supported, got {self.dtype!r}")
        for name in ("max_length", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise NLIError(f"{name} must be a positive int, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class NLIAnswer:
    """One answer to compare. ``sample_index`` is set for samples and ``None`` for primary."""

    answer_id: str
    answer_text: str
    answer_kind: str
    sample_index: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.answer_id, str) or not self.answer_id.strip():
            raise NLIError("answer_id must be a non-blank string")
        if not isinstance(self.answer_text, str):
            raise NLIError(f"answer {self.answer_id!r}: answer_text must be a string")
        if self.answer_kind == AnswerKind.PRIMARY:
            if self.sample_index is not None:
                raise NLIError(f"answer {self.answer_id!r}: primary must have sample_index None")
        elif self.answer_kind == AnswerKind.SAMPLE:
            index = self.sample_index
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise NLIError(
                    f"answer {self.answer_id!r}: sample needs a non-negative int sample_index"
                )
        else:
            raise NLIError(f"answer {self.answer_id!r}: invalid answer_kind {self.answer_kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DirectedPairScore:
    """NLI label distribution for premise = source answer, hypothesis = target answer."""

    source_answer_id: str
    target_answer_id: str
    premise: str
    hypothesis: str
    contradiction_probability: float
    entailment_probability: float
    neutral_probability: float
    argmax_label: str  # diagnostic only; not a clustering decision rule

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def expected_pair_order(answer_ids: Sequence[str]) -> list[tuple[str, str]]:
    """All ordered non-self pairs: source order first, then target order."""
    return [(s, t) for s in answer_ids for t in answer_ids if s != t]


@dataclass(frozen=True, slots=True)
class DirectedScoringResult:
    """All directed pair scores for one question.

    ``label_indices`` is the normalized mapping read from the checkpoint.
    ``scoring_seconds`` is wall-clock time on this machine.
    """

    question: str
    answers: tuple[NLIAnswer, ...]
    model_id: str
    revision: str
    label_indices: Mapping[str, int]
    pairs: tuple[DirectedPairScore, ...]
    config: NLIConfig
    scoring_seconds: float

    def __post_init__(self) -> None:
        ids = [a.answer_id for a in self.answers]
        got = [(p.source_answer_id, p.target_answer_id) for p in self.pairs]
        if any(s == t for s, t in got):
            raise NLIError("self-directed pair in result")
        if len(set(got)) != len(got):
            raise NLIError("duplicated directed pair in result")
        if got != expected_pair_order(ids):
            raise NLIError(
                f"expected {len(ids) * (len(ids) - 1)} pairs in source/target order, got {len(got)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dict with a fixed key order."""
        return {
            "question": self.question,
            "answers": [a.to_dict() for a in self.answers],
            "model_id": self.model_id,
            "revision": self.revision,
            "label_indices": {label: self.label_indices[label] for label in LABELS},
            "pairs": [p.to_dict() for p in self.pairs],
            "config": self.config.to_dict(),
            "scoring_seconds": self.scoring_seconds,
        }


def parse_label_mapping(id2label: Mapping[Any, Any] | None, num_labels: int) -> dict[str, int]:
    """Map each of contradiction/entailment/neutral to exactly one output index."""
    if not id2label:
        raise NLIError("checkpoint has no id2label mapping")
    normalized: dict[int, str] = {}
    for key, value in id2label.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise NLIError(f"non-integer label index {key!r}") from exc
        if not isinstance(value, str):
            raise NLIError(f"label for index {index} is not a string: {value!r}")
        normalized[index] = value.strip().lower()
    if sorted(normalized) != list(range(num_labels)) or num_labels != len(LABELS):
        raise NLIError(f"expected label indices 0..2 for 3 outputs, got {sorted(normalized)}")
    labels = list(normalized.values())
    if sorted(labels) != sorted(LABELS):
        raise NLIError(f"unrecognized or ambiguous checkpoint labels: {normalized}")
    return {label: index for index, label in normalized.items()}


def _check_device(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise NLIError(f"CUDA device {device!r} requested but CUDA is not available")


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class NLIScorer:
    """Loads the NLI tokenizer/model once and scores directed answer pairs."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: NLIConfig,
        label_indices: Mapping[str, int],
        *,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        _check_device(config.device)
        if sorted(label_indices) != sorted(LABELS) or sorted(label_indices.values()) != [0, 1, 2]:
            raise NLIError(f"invalid label_indices {dict(label_indices)}")
        self._model = model
        self._tokenizer = tokenizer
        self._config = config
        self._label_indices = dict(label_indices)
        self._index_to_label = {i: label for label, i in label_indices.items()}
        self._timer = timer

    @property
    def config(self) -> NLIConfig:
        return self._config

    @property
    def label_indices(self) -> Mapping[str, int]:
        return dict(self._label_indices)

    @classmethod
    def load(cls, config: NLIConfig, cache_dir: str | os.PathLike[str]) -> NLIScorer:
        """Load the pinned checkpoint from ``cache_dir`` only. Nothing is downloaded."""
        _check_device(config.device)
        os.environ["USE_HUB_KERNELS"] = "NO"  # before transformers reads it
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        common: dict[str, Any] = {
            "revision": config.revision,
            "cache_dir": str(Path(cache_dir)),
            "local_files_only": True,
            "trust_remote_code": False,
        }
        tokenizer: Any = AutoTokenizer.from_pretrained(config.model_id, **common)
        model: Any = AutoModelForSequenceClassification.from_pretrained(
            config.model_id,
            dtype=torch.float32,
            device_map=config.device,
            use_kernels=False,
            **common,
        )
        model.eval()
        loaded = getattr(model.config, "_commit_hash", None)
        if loaded is not None and loaded != config.revision:
            raise NLIError(f"loaded revision {loaded!r} does not match {config.revision!r}")
        label_indices = parse_label_mapping(model.config.id2label, int(model.config.num_labels))
        return cls(model, tokenizer, config, label_indices)

    def score_all_directed(
        self, question: str, answers: Sequence[NLIAnswer]
    ) -> DirectedScoringResult:
        """Score every ordered non-self pair, in source-then-target order."""
        answers = tuple(answers)
        _validate_inputs(question, answers)
        texts = {a.answer_id: format_nli_text(question, a.answer_text) for a in answers}
        order = expected_pair_order([a.answer_id for a in answers])

        _sync(self._config.device)
        t0 = self._timer()
        pairs: list[DirectedPairScore] = []
        size = self._config.batch_size
        for start in range(0, len(order), size):
            chunk = order[start : start + size]
            probs = self._score_batch([texts[s] for s, _ in chunk], [texts[t] for _, t in chunk])
            for (source, target), row in zip(chunk, probs, strict=True):
                pairs.append(self._pair(source, target, texts, row))
        _sync(self._config.device)
        elapsed = self._timer() - t0

        return DirectedScoringResult(
            question=question,
            answers=answers,
            model_id=self._config.model_id,
            revision=self._config.revision,
            label_indices=dict(self._label_indices),
            pairs=tuple(pairs),
            config=self._config,
            scoring_seconds=elapsed,
        )

    def _score_batch(self, premises: list[str], hypotheses: list[str]) -> list[list[float]]:
        n = len(premises)
        try:
            encoded = self._tokenizer(
                premises, hypotheses, padding=True, truncation=False, return_tensors="pt"
            )
            input_ids = encoded["input_ids"]
            if input_ids.shape[-1] > self._config.max_length:
                raise NLIError(
                    f"NLI input of {input_ids.shape[-1]} tokens exceeds "
                    f"max_length={self._config.max_length}; inputs are never truncated"
                )
            batch = {k: v.to(self._config.device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self._model(**batch).logits
        except NLIError:
            raise
        except Exception as exc:
            raise NLIError(
                f"NLI inference failed for a batch of {n} pairs "
                f"(model {self._config.model_id}@{self._config.revision[:12]}): "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (n, len(LABELS)):
            shape = getattr(logits, "shape", None)
            raise NLIError(f"NLI logits have shape {shape}, expected ({n}, {len(LABELS)})")
        logits32 = logits.detach().to(torch.float32)
        if not bool(torch.isfinite(logits32).all()):
            raise NLIError("NLI logits contain NaN or infinite values")
        probs = torch.softmax(logits32, dim=-1)
        if not bool(torch.isfinite(probs).all()):
            raise NLIError("NLI probabilities contain NaN or infinite values")
        sums = probs.sum(dim=-1)
        if bool((sums - 1.0).abs().gt(_PROBABILITY_SUM_TOLERANCE).any()):
            raise NLIError(f"NLI probabilities do not sum to 1: {sums.tolist()}")
        rows: list[list[float]] = probs.cpu().tolist()
        return rows

    def _pair(
        self, source: str, target: str, texts: Mapping[str, str], row: Sequence[float]
    ) -> DirectedPairScore:
        values = [float(v) for v in row]
        if not all(math.isfinite(v) for v in values):
            raise NLIError("non-finite probability")
        best = max(range(len(values)), key=lambda i: (values[i], -i))  # first index on ties
        idx = self._label_indices
        return DirectedPairScore(
            source_answer_id=source,
            target_answer_id=target,
            premise=texts[source],
            hypothesis=texts[target],
            contradiction_probability=values[idx["contradiction"]],
            entailment_probability=values[idx["entailment"]],
            neutral_probability=values[idx["neutral"]],
            argmax_label=self._index_to_label[best],
        )


def _validate_inputs(question: str, answers: Sequence[NLIAnswer]) -> None:
    if not isinstance(question, str) or not question.strip():
        raise NLIError("question must be a non-blank string")
    if len(answers) < 2:
        raise NLIError(f"at least two answers are required, got {len(answers)}")
    if not all(isinstance(a, NLIAnswer) for a in answers):
        raise NLIError("answers must be NLIAnswer records")
    ids = [a.answer_id for a in answers]
    if len(set(ids)) != len(ids):
        raise NLIError(f"duplicate answer IDs: {ids}")
    for a in answers:
        if not a.answer_text.strip():
            raise NLIError(
                f"answer {a.answer_id!r} is blank; empty answers are rejected, not discarded"
            )
    primaries = [a for a in answers if a.answer_kind == AnswerKind.PRIMARY]
    if len(primaries) > 1:
        raise NLIError("at most one primary answer is allowed")
    indices = [a.sample_index for a in answers if a.answer_kind == AnswerKind.SAMPLE]
    if len(set(indices)) != len(indices):
        raise NLIError(f"duplicate sample indices: {indices}")
