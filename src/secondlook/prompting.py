"""Versioned chat prompt for primary and sampled answers (``docs/DECISIONS.md`` D25).

``concise_short_answer_v1`` sends exactly two chat messages: a fixed system
message asking for only the shortest direct answer, and the user's question
exactly as supplied. The same prompt is used for the primary answer and every
sample. It controls the form of the response only; it does not make answers
more likely to be correct.

The system message is always explicit, so a chat template's own default system
prompt is never used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CONCISE_SHORT_ANSWER_V1",
    "PROMPT_SYSTEM_MESSAGES",
    "ChatMessage",
    "PromptConfig",
    "PromptError",
    "PromptRecord",
    "validate_prompt_record",
]

CONCISE_SHORT_ANSWER_V1 = "concise_short_answer_v1"

# Registry of frozen prompt versions. Changing a message means a new version.
PROMPT_SYSTEM_MESSAGES: Mapping[str, str] = {
    CONCISE_SHORT_ANSWER_V1: (
        "You answer factual questions with only the shortest direct answer. "
        "Do not explain, justify, or restate the question."
    ),
}


class PromptError(ValueError):
    """The prompt configuration, question or prompt record is invalid."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class PromptRecord:
    """The exact prompt used for one question: version and both chat messages."""

    prompt_version: str
    messages: tuple[ChatMessage, ChatMessage]

    @property
    def system_message(self) -> str:
        return self.messages[0].content

    @property
    def user_message(self) -> str:
        return self.messages[1].content

    def chat_messages(self) -> list[dict[str, str]]:
        """Messages in the form passed to ``apply_chat_template``."""
        return [m.to_dict() for m in self.messages]

    def to_dict(self) -> dict[str, Any]:
        return {"prompt_version": self.prompt_version, "messages": self.chat_messages()}


def _validate_question(question: object) -> str:
    if not isinstance(question, str):
        raise PromptError(f"question must be a string, got {type(question).__name__}")
    if not question.strip():
        raise PromptError("question must not be empty or whitespace-only")
    return question


@dataclass(frozen=True, slots=True)
class PromptConfig:
    """A recognized prompt version and its exact, unmodified system message."""

    prompt_version: str = CONCISE_SHORT_ANSWER_V1
    system_message: str = PROMPT_SYSTEM_MESSAGES[CONCISE_SHORT_ANSWER_V1]

    def __post_init__(self) -> None:
        expected = PROMPT_SYSTEM_MESSAGES.get(self.prompt_version)
        if expected is None:
            raise PromptError(
                f"unknown prompt_version {self.prompt_version!r}; "
                f"known: {sorted(PROMPT_SYSTEM_MESSAGES)}"
            )
        if self.system_message != expected:
            raise PromptError(
                f"system_message differs from the frozen text of {self.prompt_version!r}; "
                "a changed prompt needs a new version"
            )

    @classmethod
    def for_version(cls, prompt_version: str) -> PromptConfig:
        if prompt_version not in PROMPT_SYSTEM_MESSAGES:
            raise PromptError(f"unknown prompt_version {prompt_version!r}")
        return cls(prompt_version, PROMPT_SYSTEM_MESSAGES[prompt_version])

    def build(self, question: str) -> PromptRecord:
        """The two chat messages for ``question``; the question is never rewritten."""
        question = _validate_question(question)
        return PromptRecord(
            prompt_version=self.prompt_version,
            messages=(
                ChatMessage("system", self.system_message),
                ChatMessage("user", question),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"prompt_version": self.prompt_version, "system_message": self.system_message}


def validate_prompt_record(record: PromptRecord, question: str, prompt_text: str) -> None:
    """Check a stored record against the frozen prompt and the rendered text actually encoded."""
    if not isinstance(record, PromptRecord):
        raise PromptError("prompt must be a PromptRecord")
    expected = PromptConfig.for_version(record.prompt_version).build(question)
    if record != expected:
        raise PromptError("prompt record does not match the frozen prompt for this question")
    for message in record.messages:
        if message.content not in prompt_text:
            raise PromptError(f"rendered prompt does not contain the exact {message.role} message")
