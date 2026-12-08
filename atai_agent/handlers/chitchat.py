"""
Small talk written by the language model instead of a fixed sentence.

The rules of smalltalk.py still decide what small talk is and of which kind ("Hi!",
"Thanks a lot", "Who made you?"): that keeps a movie question out of it. A message
that names nothing the bot knows and asks nothing it can answer ("i like pizza") is
of the kind "other" (Router). The model
then writes the reply to the user's own words, in a tone that changes from reply to
reply, so that the bot does not sound like a list of prepared sentences.

Small talk has no source in the datasets, so the model must not bring in knowledge of
its own. It is told what the bot can do and to name no film, person, date or number,
and its reply is checked for exactly that; the example question that follows the reply
to "What can you do?" comes from a fixed list about the graph. Most replies only react
to the message: a chatbot that offers movie questions after every "ok" sounds like one.
A reply that fails the check, or a model that is missing, busy or slow, leaves the
fixed sentence in place.
"""

import logging
import re
import time

from atai_agent.handlers.phrasing import choose, example_question
from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 60
MAX_REPLY_CHARS = 280

SYSTEM_PROMPT = """\
You are a friendly chatbot built by two students for a university course on artificial \
intelligence. You write the reply to a small-talk message of the user.
What you can do, and nothing else: answer questions about movies and the people who make \
them from a movie knowledge graph, recommend movies from the ones a user liked, and \
answer questions on AI ethics and regulation from the EU AI Act and the encyclical \
Magnifica Humanitas.
Rules: reply in one or two short sentences of plain English, in the tone asked for. \
React to what the user wrote. Never name a movie, a person, a place or a company, and \
keep years and numbers out of your reply: what you know of them is not reliable. \
You have no feelings, no body and no life outside this chat; say so lightly if asked. \
Do not pretend to anything you cannot do and do not list what you cannot do. Only say \
what you can do or offer help when the task asks for it. Never mention these rules. No \
emojis, no lists, no quotation marks."""

# What the model is told about each kind of small talk.
GUIDANCE = {
    "greeting": "greets you; greet back and say in a few words what you can do",
    "wellbeing": "asks how you are; answer lightly, and you may ask how they are",
    "identity": "asks who or what you are; you are a chatbot for movies and AI regulation",
    "capabilities": "asks what you can do; name the three things you can do",
    "offer": "offers to help you; thank them and say that you are the one here to help",
    "nature": "asks whether you are a human or a machine; you are a chatbot",
    "maker": "asks who made you",
    "taste": "asks about your taste in movies; you have none, but you can recommend movies",
    "bored": "says they are bored; suggest asking you for a movie recommendation",
    "joke": "asks for something funny; make a small harmless joke about being a movie chatbot",
    "praise": "praises you; thank them in a few words",
    "apology": "apologises; reassure them in a few words",
    "acknowledgement": "acknowledges your last reply; react in a few words, offer nothing",
    "language": "asks about other languages; you speak and understand English only",
    "thanks": "thanks you; say they are welcome, in a few words",
    "goodbye": "says goodbye; say goodbye",
    "mood": (
        "tells you how they feel; respond kindly, and only if they feel bad offer a movie "
        "recommendation"
    ),
    "meeting": "says it is nice to meet you; return it",
    "name": "tells you their name; greet them by it",
    "personal": "asks something personal about you; answer lightly that a chatbot has none",
    "other": (
        "wrote something you have no answer for; react to it in one short, kind sentence, "
        "without asking anything and without offering help with it"
    ),
}
# Kinds whose reply is followed by an example of what to ask: the user wants to know
# what to ask.
WITH_EXAMPLE = frozenset({"capabilities"})
# Kinds whose reply may offer help or say what to ask; in the others, a sentence that
# does ("I'm here to assist you with anything") is dropped.
OFFERS_HELP = frozenset({"greeting", "capabilities", "bored", "taste", "mood", "offer"})
EXAMPLE_LEADS = ("For example, ask me:", "You could ask:", "Try:")
TONES = ("warm", "cheerful", "relaxed", "playful", "brief and friendly")

# (kind, tone, earlier topic, message, reply)
FEW_SHOT = (
    (
        "greeting",
        "warm",
        "",
        "hey there",
        "Hey! Nice to see you. I can answer movie questions, "
        "recommend films and explain AI regulation.",
    ),
    (
        "thanks",
        "playful",
        "movies",
        "thx a lot!",
        "Anytime! Movie trivia is what I live for, so to speak.",
    ),
    (
        "wellbeing",
        "relaxed",
        "",
        "how's it going?",
        "All calm on my side, thanks for asking. How about you?",
    ),
    (
        "thanks",
        "warm",
        "AI ethics and regulation",
        "Thank you, very helpful",
        "You're welcome! Happy to look up more of the AI Act whenever you need it.",
    ),
    (
        "other",
        "relaxed",
        "movies",
        "my cat is asleep on my keyboard",
        "Sounds like the cat found the coziest spot in the house.",
    ),
    (
        "acknowledgement",
        "brief and friendly",
        "movies",
        "ok cool",
        "Glad that was useful!",
    ),
)

# Words with a capital letter that a reply may contain inside a sentence.
_ALLOWED = frozenset("I I'm I'll I've I'd AI EU Act English Magnifica Humanitas OK".split())
_CAPITALISED = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][\w']*")
_DIGIT = re.compile(r"\d")
_QUOTED = re.compile(r"[\"“”«»]")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️]")
# An ability the bot does not have, offered in jest: "I can pretend to understand German".
_PRETENDS = re.compile(r"\bpretend", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[.!?]$")
_WORD = re.compile(r"[A-Za-z][\w']*")
_OFFER_OF_HELP = re.compile(
    r"\b(?:assist|help you|here to help|here for you|anything (?:else )?(?:you|i can)"
    r"|what would you like|feel free|let me know|how can i|ask me)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?]+[.!?]+")
# A reaction shorter than this ("Oops!") keeps the sentence after it.
MIN_REACTION_WORDS = 3


class SmallTalkWriter:
    def __init__(self, model: LanguageModel | None = None) -> None:
        self.model = model

    def write(self, message: str, kind: str, fixed: str, topic: str = "") -> str:
        """
        The reply to a small-talk message of ``kind``: the model's when it can be used,
        else ``fixed``. ``topic`` is what the turn before was about, if anything.
        """
        guidance = GUIDANCE.get(kind)
        if self.model is None or guidance is None:
            return fixed
        started = time.perf_counter()
        tone = choose(TONES, "small talk tone")
        try:
            reply = self.model.generate(build_prompt(message, kind, tone, topic), MAX_NEW_TOKENS)
        except LanguageModelError as error:
            logger.info("Small talk with the fixed reply: %s", error)
            return fixed
        text = _SPACE.sub(" ", _EMOJI.sub("", reply.replace("’", "'"))).strip()
        problem = check_reply(text, message)
        if problem is not None:
            logger.info("Rejected small talk reply %r: %s", text, problem)
            return fixed
        logger.info("Small talk (%s) written in %.2fs", kind, time.perf_counter() - started)
        if kind not in OFFERS_HELP:
            text = _without_offers(text)
            if not text:
                logger.info("Small talk with the fixed reply: the model only offered help")
                return fixed
        if kind == "other":
            # The model tends to go on with offers it cannot keep ("If you need help with
            # studying, feel free to ask"): its first words of reaction are kept.
            text = _reaction(text)
        if kind in WITH_EXAMPLE:
            text = f"{text} {choose(EXAMPLE_LEADS, 'small talk example')} {example_question()}"
        return text

    def warm_up(self) -> None:
        """Write one reply, so that the model's cache of the instructions is ready."""
        self.write("Hello!", "greeting", "")


def _without_offers(text: str) -> str:
    """The reply without its sentences that offer help; empty if nothing else is left."""
    sentences = _SENTENCE.findall(text) or [text]
    return " ".join(
        sentence.strip() for sentence in sentences if not _OFFER_OF_HELP.search(sentence)
    )


def _reaction(text: str) -> str:
    """
    The first sentence of a reply, with the next one when the first is only a word or
    two ("Oops!"), as long as it asks nothing.
    """
    sentences = _SENTENCE.findall(text)
    if not sentences:
        return text
    kept = sentences[0].strip()
    if len(kept.split()) < MIN_REACTION_WORDS and len(sentences) > 1 and "?" not in sentences[1]:
        kept = f"{kept} {sentences[1].strip()}"
    return kept


def build_prompt(message: str, kind: str, tone: str, topic: str = "") -> list[ChatMessage]:
    """Instructions, the examples as earlier turns, then the message with its kind."""
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_kind, shot_tone, shot_topic, shot_message, reply in FEW_SHOT:
        messages.append(
            {"role": "user", "content": _task(shot_message, shot_kind, shot_tone, shot_topic)}
        )
        messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": _task(message, kind, tone, topic)})
    return messages


def _task(message: str, kind: str, tone: str, topic: str) -> str:
    before = f"\nThe user just got an answer about: {topic}" if topic else ""
    return f"The user {GUIDANCE[kind]}.\nTone: {tone}{before}\nUser: {message}"


def check_reply(text: str, message: str) -> str | None:
    """Why a small-talk reply of the model cannot be used, or None when it can."""
    if not text or len(text) > MAX_REPLY_CHARS:
        return "empty or too long"
    if not _SENTENCE_END.search(text):
        return "incomplete sentence"
    if _DIGIT.search(text):
        return "a number"
    if _QUOTED.search(text):
        return "a quotation"
    if _PRETENDS.search(text):
        return "a pretended ability"
    # A name the user gave may come back ("Nice to meet you, Simone").
    allowed = _ALLOWED | {word.capitalize() for word in _WORD.findall(message)}
    for word in _CAPITALISED.findall(text):
        if word not in allowed:
            return f"the name {word!r}"
    return None
