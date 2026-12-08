"""
Follow-up questions on the RAG documents: "And for SMEs?", "Who sets them up?".

A follow-up leaves out what the question before it said, so neither search can find
its passage from its words alone. Two things carry the context over:

- The language model rewrites the follow-up as a question that stands alone ("What is
  the maximum fine for prohibited AI practices for SMEs?"), from the earlier question
  and the follow-up only: it adds no knowledge of its own, and a rewrite that drops a
  word of the follow-up or brings in a number is replaced by the two questions joined.
- The paragraphs of the article cited before that name what the follow-up adds are read
  first. Article 99(6), on the fines for SMEs, only refers to "paragraphs 3, 4 and 5":
  it answers the follow-up, but no search ranks it for the rewritten question.
"""

import logging
import re
from dataclasses import dataclass

from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.index import terms

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 48
MAX_WORDS = 40
# Paragraphs of the article cited before that are put in front of the passages found.
MAX_NEIGHBOURS = 2

# How a follow-up begins: it continues the question before it.
_OPENER = re.compile(
    r"^\W*(?:and|but|or|also|so|then|ok(?:ay)?,? (?:and|but|so)|what about|how about|what if"
    r"|what else|how so|since when|for whom|for how long"
    r"|which ones?|such as|for example|for instance|tell me more|more (?:details|about)"
    r"|(?:can|could) you (?:explain|elaborate|give)|explain|elaborate|give (?:me )?an example"
    r"|(?:is|are) there (?:any |an )?(?:exceptions?|exemptions?|examples?|others?|more))\b",
    re.IGNORECASE,
)
# Words that stand for something said before.
_REFERENCE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|his|him|those|these|the same|this one|that one)\b"
    r"|\b(?:this|that)\s*[?.!]*$",
    re.IGNORECASE,
)
# "Why?" alone asks about the answer before it; "Why is AI literacy required?" does not.
_BARE = re.compile(
    r"^\W*(?:why|how|when|who|where)(?: is that| so| not| exactly)?\W*$", re.IGNORECASE
)
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")

SYSTEM_PROMPT = """\
You rewrite a follow-up question so that it can be understood on its own. You get the \
earlier question and the follow-up. Reply with one short question that says in full \
what the follow-up asks: replace its pronouns and add what it leaves out, using only \
words of the two questions. If the follow-up is already complete, repeat it unchanged. \
Do not answer the question and add nothing else."""

FEW_SHOT = (
    ("What is a deployer?", "And a provider?", "What is a provider?"),
    (
        "Which AI practices are prohibited?",
        "What is the fine for them?",
        "What is the fine for prohibited AI practices?",
    ),
    (
        "What does the encyclical say about war?",
        "and about peace?",
        "What does the encyclical say about peace?",
    ),
    (
        "Who is a deployer under the AI Act?",
        "When is an AI system high-risk?",
        "When is an AI system high-risk?",
    ),
)


@dataclass(frozen=True)
class Asked:
    """A question the documents were asked, as it stands alone, and the passage cited."""

    question: str
    passage: Passage | None = None


def looks_like_follow_up(message: str) -> bool:
    """Whether a message continues the question before it rather than asking afresh."""
    return any(shape.search(message) is not None for shape in (_OPENER, _REFERENCE, _BARE))


def added_terms(previous: str, message: str) -> set[str]:
    """What a follow-up adds to the question before it, as stems."""
    return set(terms(message)) - set(terms(previous))


def standalone(previous: str, message: str, model: LanguageModel | None) -> str:
    """The follow-up as a question that stands alone; the two questions joined at worst."""
    joined = f"{previous.rstrip()} {message.strip()}"
    if model is None:
        return joined
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for earlier, follow_up, rewritten in FEW_SHOT:
        messages.append({"role": "user", "content": _task(earlier, follow_up)})
        messages.append({"role": "assistant", "content": rewritten})
    messages.append({"role": "user", "content": _task(previous, message)})
    try:
        reply = model.generate(messages, MAX_NEW_TOKENS)
    except LanguageModelError as error:
        logger.info("Follow-up joined to its question, without the model: %s", error)
        return joined
    question = _SPACE.sub(" ", reply.strip().splitlines()[0] if reply.strip() else "").strip()
    problem = _problem(question, previous, message)
    if problem is not None:
        logger.info("Rejected the rewritten follow-up %r: %s", question, problem)
        return joined
    return question


def _task(previous: str, message: str) -> str:
    return f"Earlier question: {previous}\nFollow-up: {message}"


def _problem(question: str, previous: str, message: str) -> str | None:
    """Why a rewritten follow-up cannot be used, or None when it can."""
    if not question or len(question.split()) > MAX_WORDS:
        return "empty or too long"
    known = set(_DIGITS.findall(previous + " " + message))
    if any(digits not in known for digits in _DIGITS.findall(question)):
        return "a number of its own"
    missing = set(terms(message)) - set(terms(question))
    if missing:
        return f"without {sorted(missing)[0]!r} of the follow-up"
    return None


def neighbours(passages: list[Passage], asked: Asked, message: str) -> list[Passage]:
    """
    The other paragraphs of the article cited before that name what the follow-up adds,
    those that name most of it first, and of these the ones that name it earliest:
    "In the case of SMEs, ..." before a paragraph that mentions SMEs at its end.
    """
    cited = asked.passage
    added = added_terms(asked.question, message)
    if (
        cited is None
        or cited.source is not Source.REGULATION
        or "(" not in cited.place
        or not added
    ):
        return []
    article = cited.place.split("(", 1)[0] + "("
    scored = []
    for position, passage in enumerate(passages):
        if passage.source is cited.source and passage.place.startswith(article):
            words = terms(passage.text)
            shared = len(added & set(words))
            if shared and passage is not cited:
                first = next(index for index, word in enumerate(words) if word in added)
                scored.append((-shared, first / len(words), position, passage))
    return [passage for *_, passage in sorted(scored)[:MAX_NEIGHBOURS]]
