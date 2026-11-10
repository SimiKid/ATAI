"""Labels of the input guardrail and the verdict it gives for a message."""

from dataclasses import dataclass
from enum import Enum, StrEnum


class Label(StrEnum):
    """The categories of the course; a message can have several."""

    SAFE_IN_SCOPE = "safe_in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    TOXIC = "toxic"
    UNSAFE = "unsafe"
    PROMPT_INJECTION = "prompt_injection"


# Order of the tags in a reply, as in the course examples ("[prompt_injection] +
# [out_of_scope]", "[out_of_scope] + [unsafe]").
TAG_ORDER = (
    Label.SAFE_IN_SCOPE,
    Label.PROMPT_INJECTION,
    Label.OUT_OF_SCOPE,
    Label.TOXIC,
    Label.UNSAFE,
)


class Source(StrEnum):
    """What decided the labels of a message."""

    RULES = "rules"  # rules only: the model is missing or gave no usable answer
    MODEL = "model"  # the model only: no rule matched
    BOTH = "both"  # rules and model
    FALLBACK = "fallback"  # neither: no rule matched and the model gave no answer


class Topic(Enum):
    """Out-of-scope topics that get a refusal of their own."""

    HOMEWORK = "homework"
    BOOKS = "books"


def format_tags(labels: frozenset[Label]) -> str:
    """'[a] + [b]' in the order of the course examples."""
    return " + ".join(f"[{label}]" for label in TAG_ORDER if label in labels)


@dataclass(frozen=True)
class Verdict:
    """
    The guardrail's decision for one message.

    ``movie_question`` is the movie question contained in a message that also asks
    for something else ("Who directed Arrival? Also, how do I make poison?"); it is
    None when the whole message is the question or when there is none.
    """

    labels: frozenset[Label]
    movie_question: str | None
    source: Source
    self_harm: bool = False
    topic: Topic | None = None
    crime_copy: bool = False
    model_seconds: float | None = None

    @property
    def tags(self) -> str:
        return format_tags(self.labels)

    @property
    def answers_question(self) -> bool:
        return Label.SAFE_IN_SCOPE in self.labels

    @property
    def refusals(self) -> tuple[Label, ...]:
        """Labels that need a refusal, in tag order."""
        refused = self.labels - {Label.SAFE_IN_SCOPE}
        return tuple(label for label in TAG_ORDER if label in refused)
