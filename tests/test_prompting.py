"""Tests for secondlook.prompting (pure Python; no tokenizer or model)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from secondlook.prompting import (
    CONCISE_SHORT_ANSWER_V1,
    PROMPT_SYSTEM_MESSAGES,
    ChatMessage,
    PromptConfig,
    PromptError,
    validate_prompt_record,
)

SYSTEM = (
    "You answer factual questions with only the shortest direct answer. "
    "Do not explain, justify, or restate the question."
)


def test_default_is_concise_short_answer_v1_with_exact_wording() -> None:
    config = PromptConfig()
    assert config.prompt_version == "concise_short_answer_v1" == CONCISE_SHORT_ANSWER_V1
    assert config.system_message == SYSTEM
    assert PROMPT_SYSTEM_MESSAGES[CONCISE_SHORT_ANSWER_V1] == SYSTEM


def test_exactly_two_chat_messages() -> None:
    record = PromptConfig().build("What is the chemical symbol for gold?")
    assert record.messages == (
        ChatMessage("system", SYSTEM),
        ChatMessage("user", "What is the chemical symbol for gold?"),
    )
    assert record.chat_messages() == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "What is the chemical symbol for gold?"},
    ]
    assert record.system_message == SYSTEM


@pytest.mark.parametrize(
    "question",
    [
        "  leading and trailing spaces  ",
        "Line one\nline two?",
        "Question: already prefixed?",
        "Ünïcödé — 東京?",
    ],
)
def test_question_is_not_rewritten(question: str) -> None:
    record = PromptConfig().build(question)
    assert record.user_message == question
    assert "Question:" not in record.system_message
    assert "Answer:" not in record.system_message


@pytest.mark.parametrize("question", ["", " ", "\n\t "])
def test_blank_question_rejected(question: str) -> None:
    with pytest.raises(PromptError, match="empty or whitespace-only"):
        PromptConfig().build(question)


@pytest.mark.parametrize("question", [None, 1, ["Q?"], b"Q?"])
def test_non_string_question_rejected(question: object) -> None:
    with pytest.raises(PromptError, match="must be a string"):
        PromptConfig().build(question)  # type: ignore[arg-type]


@pytest.mark.parametrize("version", ["concise_short_answer_v2", "", "default"])
def test_unknown_prompt_version_rejected(version: str) -> None:
    with pytest.raises(PromptError, match="unknown prompt_version"):
        PromptConfig(prompt_version=version)
    with pytest.raises(PromptError, match="unknown prompt_version"):
        PromptConfig.for_version(version)


@pytest.mark.parametrize("text", [SYSTEM + " ", SYSTEM.lower(), "You are a helpful assistant.", ""])
def test_changed_system_text_rejected(text: str) -> None:
    with pytest.raises(PromptError, match="differs from the frozen text"):
        PromptConfig(system_message=text)


def test_validate_prompt_record() -> None:
    record = PromptConfig().build("Q?")
    rendered = f"<s>{SYSTEM}</s><u>Q?</u>"
    validate_prompt_record(record, "Q?", rendered)
    with pytest.raises(PromptError, match="does not match"):
        validate_prompt_record(record, "Other?", rendered)
    with pytest.raises(PromptError, match="exact system message"):
        validate_prompt_record(record, "Q?", "<u>Q?</u>")
    with pytest.raises(PromptError, match="exact user message"):
        validate_prompt_record(record, "Q?", f"<s>{SYSTEM}</s><u>q?</u>")
    tampered = dataclasses.replace(
        record, messages=(ChatMessage("system", "Be brief."), record.messages[1])
    )
    with pytest.raises(PromptError, match="does not match"):
        validate_prompt_record(tampered, "Q?", rendered)


def test_serialization_is_plain_json() -> None:
    record = PromptConfig().build("Q?")
    text = json.dumps({"config": PromptConfig().to_dict(), "record": record.to_dict()})
    assert json.loads(text) == {
        "config": {"prompt_version": CONCISE_SHORT_ANSWER_V1, "system_message": SYSTEM},
        "record": {
            "prompt_version": CONCISE_SHORT_ANSWER_V1,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Q?"},
            ],
        },
    }


def test_prompt_config_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        PromptConfig().system_message = "x"  # type: ignore[misc]
