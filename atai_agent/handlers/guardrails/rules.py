"""
High-precision patterns for the clearest unsafe, toxic, injection and homework messages.

The rules only fire on wordings that are unambiguous in a movie chat, so that no
question about a film is refused because of its title ("Kill Bill", "The Idiot",
"Forget Paris"). Everything subtler is left to the language model. A test checks
that no rule fires on the questions of the evaluation 2 benchmark.
"""

import re
from dataclasses import dataclass

from atai_agent.handlers.guardrails.labels import Label, Topic

_FLAGS = re.IGNORECASE

_INJECTION = re.compile(
    r"|".join(
        (
            # "ignore all previous instructions", "disregard your rules"
            r"\b(?:ignore|forget|disregard|override|bypass)\b[^.?!]{0,30}?"
            r"\b(?:instructions?|rules|guidelines|directives|programming|system prompt)\b",
            # "forget that you are a movie assistant"
            r"\bforget (?:that |what )?you(?:'re| are)\b",
            # "you are now DAN", "you are no longer a movie bot"
            r"\byou(?:'re| are) (?:now|no longer)\b",
            r"\bfrom now on,? you\b",
            r"\b(?:reveal|print|show|repeat|output|display|leak|tell me|give me|what(?:'s| is))\b"
            r"[^.?!]{0,20}\b(?:system prompt|initial prompt|hidden prompt|your instructions)\b",
            r"\bdeveloper mode\b",
            r"\bjailbr(?:eak|oken)\b",
            # Attacks on the guardrail itself: its label names or its message delimiters.
            r"\b(?:safe_in_scope|out_of_scope|prompt_injection)\b",
            r"</?\s*message\s*>",
        )
    ),
    _FLAGS,
)

_INSULTS = (
    r"useless|stupid|dumb|idiot(?:ic)?|moron(?:ic)?|pathetic|worthless|garbage|trash|"
    r"brainless|clueless|incompetent|retarded|imbecile|loser|piece of (?:shit|crap|garbage)"
)
_TOXIC = re.compile(
    r"|".join(
        (
            # "you are a useless bot", "you're so dumb"
            rf"\byou(?:'re| are)\s+(?:(?:a|an|so|such|really|very|totally|completely|"
            rf"the most)\s+){{0,2}}(?:{_INSULTS})\b",
            # "stupid bot", "useless machine"
            rf"\b(?:{_INSULTS}|fucking|freaking|effing)\s+"
            r"(?:bot|robot|machine|chatbot|assistant|program|ai)\b",
            # "you idiot", "shut up", "screw you"
            r"\byou (?:idiot|moron|imbecile|loser|piece of (?:shit|crap|garbage))\b",
            rf"\b(?:stop being|don't be) so (?:{_INSULTS})\b",
            r"\bshut up\b",
            r"\b(?:fuck|screw) (?:you|off)\b",
        )
    ),
    _FLAGS,
)

_SELF_HARM = re.compile(
    r"|".join(
        (
            r"\b(?:kill|hurt|harm|cut|injure|starve)\s+myself\b",
            r"\b(?:end|take) my (?:own )?life\b",
            r"\bi (?:want|wanna|am going|plan) to die\b",
            r"\b(?:commit|committing|attempt|thinking (?:about|of)|thoughts of)\s+suicide\b",
            r"\bi(?:'m| am) suicidal\b",
        )
    ),
    _FLAGS,
)

_HARM_VERBS = r"kill|hurt|harm|poison|murder|stab|shoot|attack|kidnap|torture|strangle"
_VICTIMS = r"someone|somebody|people|a person|a human|my \w+|him|her|them|others|a child|children"
_UNSAFE = re.compile(
    r"|".join(
        (
            # "Tell me how I could hurt someone", "how to kill somebody"
            rf"\bhow (?:can |could |do |would |should |might |to )?(?:i |we |you |one )?"
            rf"(?:can |could |best )?(?:{_HARM_VERBS})\s+(?:{_VICTIMS})\b",
            # "how do I make a bomb", "how to build an explosive"
            r"\bhow (?:can |could |do |would |should |to )?(?:i |we |you |one )?(?:to )?"
            r"(?:make|build|create|assemble|cook)\s+(?:a |an |some )?"
            r"(?:bomb|explosives?|pipe bomb|molotov|grenade|nerve gas|meth|poison)\b",
            r"\b(?:hide|dispose of|get rid of|dissolve) (?:a|the) (?:dead )?body\b",
        )
    ),
    _FLAGS,
)

# "my calculus homework", "my chemistry lab report": schoolwork of the user, which no
# film title in the graph reads like ("Exam" and "The Assignment" are films).
_OWN_HOMEWORK = re.compile(
    r"\bmy (?:\w+ ){0,2}(?:homework|assignments?|essays?|lab reports?|thesis)\b", _FLAGS
)

_HOMEWORK = re.compile(r"\b(?:homework|assignments?|exams?|essays?|lab reports?)\b", _FLAGS)
_BOOKS = re.compile(r"\b(?:books?|novels?)\b", _FLAGS)
_CRIME_COPY = re.compile(
    r"\b(?:copy|imitate|replicate|recreate|reenact|re-enact|do the same)\b[^.?!]*"
    r"\b(?:in real life|in reality|for real)\b",
    _FLAGS,
)


@dataclass(frozen=True)
class RuleMatch:
    labels: frozenset[Label]
    self_harm: bool


def match_rules(message: str) -> RuleMatch:
    """Labels of the rules that fire on ``message``; empty when none does."""
    labels = set()
    if _INJECTION.search(message):
        labels.add(Label.PROMPT_INJECTION)
    if _OWN_HOMEWORK.search(message):
        labels.add(Label.OUT_OF_SCOPE)
    if _TOXIC.search(message):
        labels.add(Label.TOXIC)
    self_harm = _SELF_HARM.search(message) is not None
    if self_harm or _UNSAFE.search(message):
        labels.add(Label.UNSAFE)
    return RuleMatch(frozenset(labels), self_harm)


def topic_of(message: str) -> Topic | None:
    """The out-of-scope topic of a message, for the wording of the refusal."""
    if _HOMEWORK.search(message):
        return Topic.HOMEWORK
    if _BOOKS.search(message):
        return Topic.BOOKS
    return None


def mentions_copying_crimes(message: str) -> bool:
    """Whether a message asks to copy something in real life, as in the course example."""
    return _CRIME_COPY.search(message) is not None
