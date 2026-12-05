"""Tests for secondlook.nli with SYNTHETIC fake tokenizer/model objects.

Nothing here imports transformers, touches the model cache or needs a GPU.
Fake logits are test-only and never feed reported results.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from secondlook.nli import (
    LABELS,
    DirectedScoringResult,
    NLIAnswer,
    NLIConfig,
    NLIError,
    NLIScorer,
    expected_pair_order,
    format_nli_text,
    parse_label_mapping,
)

QUESTION = "What is the capital of Australia?"
CPU_CONFIG = NLIConfig(device="cpu", batch_size=4)


def semantic_logits(premise: str, hypothesis: str) -> dict[str, float]:
    """Deterministic, direction-sensitive synthetic logits by label name."""
    p_answer = premise.split("Answer: ", 1)[1]
    h_answer = hypothesis.split("Answer: ", 1)[1]
    return {
        "entailment": 4.0 if h_answer in p_answer else -1.0,
        # Multiples of 0.05; the neutral constant avoids exact or near ties.
        "contradiction": 0.1 * len(p_answer) - 0.05 * len(h_answer),
        "neutral": 0.123,
    }


class FakeTokenizer:
    """Encodes each (premise, hypothesis) pair as a registered pair ID."""

    def __init__(self, length_per_char: float = 0.0) -> None:
        self.pairs: list[tuple[str, str]] = []
        self.calls: list[dict[str, Any]] = []
        self.length_per_char = length_per_char

    def __call__(
        self,
        premises: list[str],
        hypotheses: list[str],
        *,
        padding: bool,
        truncation: bool,
        return_tensors: str,
    ) -> Mapping[str, torch.Tensor]:
        self.calls.append({"padding": padding, "truncation": truncation, "n": len(premises)})
        ids = []
        for pair in zip(premises, hypotheses, strict=True):
            self.pairs.append(pair)
            ids.append(len(self.pairs) - 1)
        longest = max(len(p) + len(h) for p, h in zip(premises, hypotheses, strict=True))
        width = 1 + int(self.length_per_char * longest)
        input_ids = torch.tensor(ids).unsqueeze(1).repeat(1, width)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


class FakeNLIModel:
    """Returns semantic logits laid out in the checkpoint's own label-index order."""

    def __init__(self, tokenizer: FakeTokenizer, label_indices: Mapping[str, int]) -> None:
        self.tokenizer = tokenizer
        self.label_indices = dict(label_indices)
        self.batch_sizes: list[int] = []

    def __call__(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        self.batch_sizes.append(int(input_ids.shape[0]))
        rows = []
        for pair_id in input_ids[:, 0].tolist():
            sem = semantic_logits(*self.tokenizer.pairs[pair_id])
            row = [0.0] * 3
            for label, index in self.label_indices.items():
                row[index] = sem[label]
            rows.append(row)
        return SimpleNamespace(logits=torch.tensor(rows))


DEFAULT_INDICES = {"contradiction": 0, "entailment": 1, "neutral": 2}


def make_scorer(
    label_indices: Mapping[str, int] = DEFAULT_INDICES,
    config: NLIConfig = CPU_CONFIG,
    model: Any = None,
    tokenizer: FakeTokenizer | None = None,
) -> NLIScorer:
    tok = tokenizer or FakeTokenizer()
    return NLIScorer(model or FakeNLIModel(tok, label_indices), tok, config, label_indices)


def primary(text: str = "Canberra") -> NLIAnswer:
    return NLIAnswer("primary", text, "primary", None)


def sample(i: int, text: str) -> NLIAnswer:
    return NLIAnswer(f"sample-{i}", text, "sample", i)


SIX = [
    primary("Canberra"),
    sample(0, "Canberra"),
    sample(1, "It is Canberra"),
    sample(2, "Sydney"),
    sample(3, "Canberra, ACT"),
    sample(4, "Melbourne"),
]


def softmax_by_label(premise: str, hypothesis: str) -> dict[str, float]:
    sem = semantic_logits(premise, hypothesis)
    z = sum(math.exp(v) for v in sem.values())
    return {k: math.exp(v) / z for k, v in sem.items()}


# --- pair counts, order, direction --------------------------------------------------


def test_two_answers_give_two_directed_pairs() -> None:
    result = make_scorer().score_all_directed(QUESTION, SIX[:2])
    assert [(p.source_answer_id, p.target_answer_id) for p in result.pairs] == [
        ("primary", "sample-0"),
        ("sample-0", "primary"),
    ]


def test_six_answers_give_thirty_pairs_in_exact_order() -> None:
    result = make_scorer().score_all_directed(QUESTION, SIX)
    got = [(p.source_answer_id, p.target_answer_id) for p in result.pairs]
    ids = [a.answer_id for a in SIX]
    assert len(got) == 30
    assert len(set(got)) == 30
    assert got == [(s, t) for s in ids for t in ids if s != t]
    assert got[:5] == [("primary", f"sample-{i}") for i in range(5)]
    assert got[5] == ("sample-0", "primary")
    assert all(s != t for s, t in got)


def test_both_directions_are_kept_and_differ() -> None:
    result = make_scorer().score_all_directed(QUESTION, SIX)
    by_pair = {(p.source_answer_id, p.target_answer_id): p for p in result.pairs}
    forward = by_pair[("sample-1", "sample-0")]  # "It is Canberra" -> "Canberra"
    backward = by_pair[("sample-0", "sample-1")]
    assert forward.entailment_probability > 0.9
    assert backward.entailment_probability < 0.2
    assert forward.premise == backward.hypothesis


def test_exact_formatted_premise_and_hypothesis() -> None:
    result = make_scorer().score_all_directed(QUESTION, SIX[:2])
    pair = result.pairs[0]
    assert pair.premise == "Question: What is the capital of Australia?\nAnswer: Canberra"
    assert pair.hypothesis == format_nli_text(QUESTION, "Canberra")
    assert format_nli_text("Q", "A") == "Question: Q\nAnswer: A"


def test_caller_order_is_preserved() -> None:
    shuffled = [SIX[3], SIX[0], SIX[5]]
    result = make_scorer().score_all_directed(QUESTION, shuffled)
    assert [a.answer_id for a in result.answers] == ["sample-2", "primary", "sample-4"]
    assert result.pairs[0].source_answer_id == "sample-2"


def test_tokenizer_never_truncates() -> None:
    tok = FakeTokenizer()
    make_scorer(tokenizer=tok).score_all_directed(QUESTION, SIX)
    assert all(c["truncation"] is False and c["padding"] is True for c in tok.calls)


# --- label mapping and probabilities --------------------------------------------------


@pytest.mark.parametrize(
    "indices",
    [
        {"contradiction": 0, "entailment": 1, "neutral": 2},
        {"entailment": 0, "neutral": 1, "contradiction": 2},
        {"neutral": 0, "contradiction": 1, "entailment": 2},
    ],
)
def test_probabilities_follow_checkpoint_label_order(indices: dict[str, int]) -> None:
    result = make_scorer(indices).score_all_directed(QUESTION, SIX)
    assert dict(result.label_indices) == indices
    for pair in result.pairs:
        expected = softmax_by_label(pair.premise, pair.hypothesis)
        assert pair.entailment_probability == pytest.approx(expected["entailment"], rel=1e-5)
        assert pair.contradiction_probability == pytest.approx(expected["contradiction"], rel=1e-5)
        assert pair.neutral_probability == pytest.approx(expected["neutral"], rel=1e-5)
        assert pair.argmax_label == max(expected, key=expected.__getitem__)
        total = (
            pair.entailment_probability + pair.contradiction_probability + pair.neutral_probability
        )
        assert total == pytest.approx(1.0, abs=1e-5)


def test_batched_and_unbatched_agree() -> None:
    one = make_scorer(config=dataclasses.replace(CPU_CONFIG, batch_size=1))
    many = make_scorer(config=dataclasses.replace(CPU_CONFIG, batch_size=64))
    seven = make_scorer(config=dataclasses.replace(CPU_CONFIG, batch_size=7))
    a = one.score_all_directed(QUESTION, SIX).pairs
    b = many.score_all_directed(QUESTION, SIX).pairs
    c = seven.score_all_directed(QUESTION, SIX).pairs
    assert a == b == c


def test_batches_are_chunked_in_order() -> None:
    tok = FakeTokenizer()
    model = FakeNLIModel(tok, DEFAULT_INDICES)
    config = dataclasses.replace(CPU_CONFIG, batch_size=8)
    make_scorer(config=config, model=model, tokenizer=tok).score_all_directed(QUESTION, SIX)
    assert model.batch_sizes == [8, 8, 8, 6]


@pytest.mark.parametrize(
    ("id2label", "num_labels"),
    [
        ({0: "Contradiction", 1: " ENTAILMENT ", 2: "neutral"}, 3),
        ({"2": "contradiction", "0": "entailment", "1": "neutral"}, 3),
    ],
)
def test_label_mapping_normalizes_case_and_keys(id2label: dict[Any, str], num_labels: int) -> None:
    mapping = parse_label_mapping(id2label, num_labels)
    assert sorted(mapping) == sorted(LABELS)
    assert sorted(mapping.values()) == [0, 1, 2]


@pytest.mark.parametrize(
    ("id2label", "num_labels"),
    [
        (None, 3),
        ({}, 3),
        ({0: "entailment", 1: "entailment", 2: "neutral"}, 3),  # ambiguous
        ({0: "contradiction", 1: "entailment", 2: "other"}, 3),  # unexpected label
        ({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, 3),  # generic names
        ({0: "contradiction", 1: "entailment"}, 2),  # missing label
        ({0: "contradiction", 1: "entailment", 3: "neutral"}, 3),  # gap in indices
        ({0: "contradiction", 1: "entailment", 2: "neutral"}, 4),  # head size mismatch
        ({"x": "contradiction", 1: "entailment", 2: "neutral"}, 3),  # non-integer key
        ({0: "contradiction", 1: "entailment", 2: 5}, 3),  # non-string label
    ],
)
def test_unrecognized_label_mapping_rejected(id2label: Any, num_labels: int) -> None:
    with pytest.raises(NLIError):
        parse_label_mapping(id2label, num_labels)


def test_scorer_rejects_invalid_label_indices() -> None:
    with pytest.raises(NLIError, match="label_indices"):
        make_scorer({"contradiction": 0, "entailment": 0, "neutral": 2})


# --- serialization ---------------------------------------------------------------------


def test_json_serialization_is_deterministic() -> None:
    first = make_scorer().score_all_directed(QUESTION, SIX)
    second = make_scorer().score_all_directed(QUESTION, SIX)
    a = json.dumps({**first.to_dict(), "scoring_seconds": 0}, allow_nan=False)
    b = json.dumps({**second.to_dict(), "scoring_seconds": 0}, allow_nan=False)
    assert a == b
    data = json.loads(a)
    assert list(data) == [
        "question",
        "answers",
        "model_id",
        "revision",
        "label_indices",
        "pairs",
        "config",
        "scoring_seconds",
    ]
    assert data["model_id"] == "cross-encoder/nli-deberta-v3-small"
    assert data["revision"] == "fa2804872c3b4bd748f38c0185cc85775361e735"
    assert data["label_indices"] == {"contradiction": 0, "entailment": 1, "neutral": 2}
    assert data["answers"][0] == {
        "answer_id": "primary",
        "answer_text": "Canberra",
        "answer_kind": "primary",
        "sample_index": None,
    }
    assert list(data["pairs"][0]) == [
        "source_answer_id",
        "target_answer_id",
        "premise",
        "hypothesis",
        "contradiction_probability",
        "entailment_probability",
        "neutral_probability",
        "argmax_label",
    ]
    assert len(data["pairs"]) == 30


# --- input validation --------------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_rejected(question: str) -> None:
    with pytest.raises(NLIError, match="question"):
        make_scorer().score_all_directed(question, SIX)


@pytest.mark.parametrize("answers", [[], [SIX[0]]])
def test_fewer_than_two_answers_rejected(answers: list[NLIAnswer]) -> None:
    with pytest.raises(NLIError, match="at least two answers"):
        make_scorer().score_all_directed(QUESTION, answers)


def test_duplicate_answer_ids_rejected() -> None:
    with pytest.raises(NLIError, match="duplicate answer IDs"):
        make_scorer().score_all_directed(
            QUESTION, [sample(0, "A"), NLIAnswer("sample-0", "B", "sample", 1)]
        )


@pytest.mark.parametrize("text", ["", "  ", "\n"])
def test_blank_answer_text_rejected_not_discarded(text: str) -> None:
    with pytest.raises(NLIError, match="'sample-2' is blank"):
        make_scorer().score_all_directed(QUESTION, [*SIX[:3], sample(2, text)])


def test_second_primary_rejected() -> None:
    with pytest.raises(NLIError, match="one primary"):
        make_scorer().score_all_directed(
            QUESTION, [primary(), NLIAnswer("primary-2", "X", "primary", None)]
        )


def test_duplicate_sample_index_rejected() -> None:
    with pytest.raises(NLIError, match="duplicate sample indices"):
        make_scorer().score_all_directed(
            QUESTION, [sample(0, "A"), NLIAnswer("other", "B", "sample", 0)]
        )


def test_non_record_answers_rejected() -> None:
    with pytest.raises(NLIError, match="NLIAnswer"):
        make_scorer().score_all_directed(QUESTION, [SIX[0], "Canberra"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("kind", "index", "message"),
    [
        ("primary", 0, "sample_index None"),
        ("sample", None, "sample_index"),
        ("sample", -1, "sample_index"),
        ("sample", True, "sample_index"),
        ("sample", 1.0, "sample_index"),
        ("greedy", None, "invalid answer_kind"),
        ("Sample", 0, "invalid answer_kind"),
    ],
)
def test_invalid_answer_kind_or_index(kind: str, index: Any, message: str) -> None:
    with pytest.raises(NLIError, match=message):
        NLIAnswer("a", "text", kind, index)


@pytest.mark.parametrize("answer_id", ["", "  "])
def test_blank_answer_id_rejected(answer_id: str) -> None:
    with pytest.raises(NLIError, match="answer_id"):
        NLIAnswer(answer_id, "text", "primary", None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"revision": "main"},
        {"max_length": 0},
        {"batch_size": 0},
        {"batch_size": True},
        {"dtype": "bfloat16"},
        {"model_id": ""},
    ],
)
def test_invalid_config_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(NLIError):
        NLIConfig(**overrides)


def test_overlong_input_rejected_instead_of_truncated() -> None:
    tok = FakeTokenizer(length_per_char=1.0)
    config = dataclasses.replace(CPU_CONFIG, max_length=50)
    with pytest.raises(NLIError, match="exceeds max_length=50"):
        make_scorer(config=config, tokenizer=tok).score_all_directed(QUESTION, SIX)


# --- result validation: missing / duplicated / self pairs -------------------------------


def _result() -> DirectedScoringResult:
    return make_scorer().score_all_directed(QUESTION, SIX[:3])


def test_missing_pair_rejected() -> None:
    result = _result()
    with pytest.raises(NLIError, match="expected 6 pairs"):
        dataclasses.replace(result, pairs=result.pairs[:-1])


def test_duplicated_pair_rejected() -> None:
    result = _result()
    with pytest.raises(NLIError, match="duplicated"):
        dataclasses.replace(result, pairs=(*result.pairs[:-1], result.pairs[0]))


def test_self_pair_rejected() -> None:
    result = _result()
    self_pair = dataclasses.replace(result.pairs[0], target_answer_id="primary")
    with pytest.raises(NLIError, match="self-directed"):
        dataclasses.replace(result, pairs=(self_pair, *result.pairs[1:]))


def test_reordered_pairs_rejected() -> None:
    result = _result()
    with pytest.raises(NLIError, match="order"):
        dataclasses.replace(result, pairs=tuple(reversed(result.pairs)))


def test_expected_pair_order() -> None:
    assert expected_pair_order(["a", "b", "c"]) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "a"),
        ("b", "c"),
        ("c", "a"),
        ("c", "b"),
    ]


# --- model output failures ---------------------------------------------------------------


class ScriptedModel:
    def __init__(self, logits: Any) -> None:
        self.logits = logits

    def __call__(self, **kwargs: Any) -> Any:
        n = kwargs["input_ids"].shape[0]
        value = self.logits(n) if callable(self.logits) else self.logits
        return SimpleNamespace(logits=value)


@pytest.mark.parametrize(
    ("logits", "message"),
    [
        (lambda n: torch.zeros(n, 2), "shape"),
        (lambda n: torch.zeros(n, 3, 1), "shape"),
        (lambda n: torch.zeros(n - 1, 3), "shape"),
        (lambda n: [[0.0, 0.0, 0.0]] * n, "shape"),
        (lambda n: torch.full((n, 3), math.nan), "NaN or infinite"),
        (lambda n: torch.tensor([[math.inf, 0.0, 0.0]] * n), "NaN or infinite"),
    ],
)
def test_bad_model_output_rejected(logits: Any, message: str) -> None:
    with pytest.raises(NLIError, match=message):
        make_scorer(model=ScriptedModel(logits)).score_all_directed(QUESTION, SIX[:2])


def test_non_finite_probabilities_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "softmax", lambda x, dim: torch.full_like(x, math.nan))
    with pytest.raises(NLIError, match="probabilities contain NaN"):
        make_scorer().score_all_directed(QUESTION, SIX[:2])


def test_probabilities_not_summing_to_one_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "softmax", lambda x, dim: torch.full_like(x, 0.5))
    with pytest.raises(NLIError, match="do not sum to 1"):
        make_scorer().score_all_directed(QUESTION, SIX[:2])


def test_model_failure_is_wrapped_with_context() -> None:
    def boom(**kwargs: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(NLIError, match=r"batch of 2 pairs.*RuntimeError: CUDA out of memory") as e:
        make_scorer(model=boom).score_all_directed(QUESTION, SIX[:2])
    assert isinstance(e.value.__cause__, RuntimeError)
    assert "cross-encoder/nli-deberta-v3-small@fa2804872c3b" in str(e.value)


def test_tokenizer_failure_is_wrapped() -> None:
    class BadTokenizer(FakeTokenizer):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise ValueError("bad input")

    with pytest.raises(NLIError, match="ValueError: bad input"):
        make_scorer(tokenizer=BadTokenizer()).score_all_directed(QUESTION, SIX[:2])


# --- device ------------------------------------------------------------------------------


def test_unavailable_cuda_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(NLIError, match="CUDA is not available"):
        make_scorer(config=NLIConfig(device="cuda:0"))
    with pytest.raises(NLIError, match="CUDA is not available"):
        NLIScorer.load(NLIConfig(device="cuda:0"), cache_dir=Path("does-not-exist"))


def test_scoring_does_not_import_transformers() -> None:
    code = (
        "import sys; sys.path.insert(0, 'src'); sys.path.insert(0, 'tests');"
        "import test_nli as t;"
        "t.make_scorer().score_all_directed(t.QUESTION, t.SIX);"
        "assert 'transformers' not in sys.modules, 'transformers was imported'"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
