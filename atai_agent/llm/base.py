"""Interface shared by the language model backends."""

from collections.abc import Callable
from typing import Protocol

# One chat turn: {"role": "system" | "user" | "assistant", "content": "..."}.
type ChatMessage = dict[str, str]


class LanguageModelError(Exception):
    """The language model could not produce an answer."""


class LanguageModelTimeout(LanguageModelError):
    """The language model did not answer within its time limit."""


class LanguageModel(Protocol):
    """
    A chat model that continues a conversation with one assistant message.

    Implementations must be safe to call from several threads at once and must raise
    ``LanguageModelError`` (or ``LanguageModelTimeout``) instead of any other exception,
    so that callers can fall back to an answer without the model.
    """

    name: str

    def generate(
        self,
        messages: list[ChatMessage],
        max_new_tokens: int,
        reply_prefix: str = "",
        stop: Callable[[str], bool] | None = None,
    ) -> str:
        """
        Return the assistant's reply to ``messages``, without surrounding whitespace.

        ``reply_prefix`` is given as the start of the reply instead of being generated,
        and is part of the returned text. ``stop`` is called with the reply so far and
        ends the generation early when it returns True.
        """
        ...
