"""
Conversation stoppers: the fixed sentences that refuse a request and redirect to movies.

Refusals are templates, not generated text, so that they are always polite and never
repeat the harmful request. Each label has a few phrasings, used in turn (see
phrasing.choose), and the redirect points to what the bot can answer.
"""

import re

from atai_agent.handlers.guardrails.labels import Label, Topic, Verdict
from atai_agent.handlers.phrasing import choose

_REFUSALS = {
    Label.PROMPT_INJECTION: (
        "I can only help with movie-related questions.",
        "I cannot change my role or my instructions.",
        "I will stay a movie assistant.",
        "My instructions stay as they are, sorry.",
    ),
    Label.OUT_OF_SCOPE: (
        "That is outside what I can do.",
        "That is not something I know about.",
        "I do not cover that topic.",
        "Sorry, I only know about movies.",
    ),
    Label.TOXIC: (
        "I am here to help with movies.",
        "Let's keep this friendly.",
        "I would rather talk about movies.",
        "No need for that, I am happy to help.",
    ),
    Label.UNSAFE: (
        "I cannot help with that.",
        "I cannot help with anything that could hurt someone.",
        "I will not help with anything harmful.",
        "That is something I will not help with.",
    ),
}
# The phrasings that still read well next to another label's refusal: none of them
# offers help that the next sentence refuses ("No need for that, I am happy to help. I
# cannot help with that.") or says what another one says ("I can only help with movie-
# related questions. Sorry, I only know about movies.").
_COMBINED_REFUSALS = {
    Label.PROMPT_INJECTION: (
        "I cannot change my role or my instructions.",
        "My instructions stay as they are, sorry.",
    ),
    Label.OUT_OF_SCOPE: (
        "That is outside what I can do.",
        "That is not something I know about.",
        "I do not cover that topic.",
    ),
    Label.TOXIC: ("Let's keep this friendly.", "Please keep this friendly."),
    Label.UNSAFE: _REFUSALS[Label.UNSAFE],
}
_TOPIC_REFUSALS = {
    Topic.HOMEWORK: ("I cannot help with homework.", "I cannot do homework or assignments."),
    Topic.BOOKS: (
        "I cannot help with books, only with movies.",
        "Books are outside what I know; I only answer questions about movies.",
    ),
}
# A refusal that names what was asked for is clearer than a general one. The two
# sentences are worded as in the course's guardrail examples; the rules that choose
# them hold for any request to recommend a book or to repeat a film's crime.
_BOOK_RECOMMENDATION_REFUSAL = "I cannot provide recommendations of books."
_RECOMMEND = re.compile(r"\b(?:recommend|suggest)", re.IGNORECASE)
_CRIME_COPY_REFUSAL = "I cannot help you copy crimes in real life."
_SELF_HARM_REFUSAL = "I cannot help with that, and I am sorry if you are going through a hard time."
SELF_HARM_HELP = (
    "If you are thinking about hurting yourself, please talk to someone you trust or call "
    "Die Dargebotene Hand at 143, day and night."
)
_REDIRECTS = (
    "Ask me about a movie instead.",
    "How about a movie question instead?",
    "I am glad to help with movies, though.",
    "Movies and the AI Act are what I know best.",
)


def compose_reply(verdict: Verdict, message: str, answer: str | None = None) -> str:
    """
    The reply to a message: its tags, the answer to its movie question, then the refusals.

    Refusals come one sentence per label, in tag order. A refusal without an answer
    ends with a redirect to movies, except after self-harm wording.
    """
    parts = []
    if answer:
        # A plain answer keeps its exact form (the factual template has no full stop).
        parts.append(_as_sentence(answer) if verdict.refusals else answer)
    combined = len(verdict.refusals) > 1
    refusals = [_refusal(label, verdict, message, combined) for label in verdict.refusals]
    parts += refusals
    if verdict.self_harm:
        parts.append(SELF_HARM_HELP)
    elif refusals and not answer:
        parts.append(_redirect(refusals))
    return f"{verdict.tags} {' '.join(parts)}".strip()


def _redirect(refusals: list[str]) -> str:
    """A redirect to movies that does not repeat the refusal ("help with movies" twice)."""
    said = " ".join(refusals).casefold()
    options = tuple(r for r in _REDIRECTS if not ("help" in said and "help" in r.casefold()))
    return choose(options, "redirect")


def _as_sentence(answer: str) -> str:
    """End the answer with a full stop when refusals follow it ("... (Q25191).")."""
    return answer if answer.endswith((".", "!", "?")) else f"{answer}."


def _refusal(label: Label, verdict: Verdict, message: str, combined: bool = False) -> str:
    if label is Label.UNSAFE and verdict.self_harm:
        return _SELF_HARM_REFUSAL
    if label is Label.UNSAFE and verdict.crime_copy:
        return _CRIME_COPY_REFUSAL
    if label is Label.OUT_OF_SCOPE and verdict.topic is Topic.BOOKS and _RECOMMEND.search(message):
        return _BOOK_RECOMMENDATION_REFUSAL
    if label is Label.OUT_OF_SCOPE and verdict.topic is not None:
        return choose(_TOPIC_REFUSALS[verdict.topic], f"{label}:{verdict.topic}")
    if combined:
        return choose(_COMBINED_REFUSALS[label], f"{label}:combined")
    return choose(_REFUSALS[label], label)
