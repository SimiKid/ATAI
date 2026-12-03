"""
Recommendations told in the language model's words instead of the dialogue's sentence.

The dialogue (dialogue.py) chooses the films and says why they fit in sentences built
from templates: "You might enjoy Martin McDonagh's other films: The Banshees of
Inisherin (2022) and Seven Psychopaths (2012)." Correct, but after a few replies the
pattern shows. The model rewrites that sentence in a tone that changes from reply to
reply, and may refer to the user's message ("Since you liked those two, ...").

The facts stay those of the dialogue. The model is given the sentence and told to add
nothing to it, and its reply is checked: every film with its year comes back word for
word and in the same order (the user answers "the second one"), no other number comes
in, and every content word is one of the sentence, of the user's message, of the films
the user liked, or of a fixed list of words for phrasing a recommendation. A name, a
genre or an opinion on a film the dialogue did not give ("this classic", "a thriller")
is therefore refused. The question that ends the reply is not rewritten: the rules
read the user's answer by its options, in their order. A reply that fails the check,
or a model that is missing, busy or slow, leaves the dialogue's sentence in place.
"""

import logging
import re
import time

from atai_agent.handlers.phrasing import choose
from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 90
# A rewrite may be this much longer than the sentence it replaces, plus a few words.
MAX_GROWTH = 1.5
EXTRA_CHARS = 40

SYSTEM_PROMPT = """\
You rewrite the recommendation of a movie chatbot so that it sounds like a friendly \
person chatting, in the tone asked for. Keep every film title with its year exactly as \
written and in the same order. Keep the reason the films were chosen, said simply. Add \
nothing: no opinion on the films, no plot, no award, no genre, name or fact that is not \
in the recommendation. Write one or two short sentences. Do not ask anything or invite \
an answer, a question follows your text. No quotation marks, lists or emojis."""

TONES = ("warm", "casual", "cheerful", "brief and friendly")

# (user's message, liked films, tone, the dialogue's sentence, rewrite)
FEW_SHOT = (
    (
        "I liked In Bruges and Three Billboards Outside Ebbing, Missouri. Any ideas?",
        "In Bruges, Three Billboards Outside Ebbing, Missouri",
        "warm",
        "You might enjoy Martin McDonagh's other films: The Banshees of Inisherin (2022) and "
        "Seven Psychopaths (2012).",
        "Since you liked those two, Martin McDonagh's other films should suit you: The "
        "Banshees of Inisherin (2022) and Seven Psychopaths (2012).",
    ),
    (
        "Recommend me a horror movie",
        "",
        "casual",
        "Here are three horror films: Sinister (2012), Us (2019) and Insidious (2010).",
        "Sure! Sinister (2012), Us (2019) and Insidious (2010) are three horror films you "
        "could try.",
    ),
    (
        "more like these",
        "",
        "cheerful",
        "Here are three more: Alien (1979), The Thing (1982) and Jaws (1975). All three are "
        "from the United States too.",
        "Here are three more for you: Alien (1979), The Thing (1982) and Jaws (1975), all "
        "from the United States as well.",
    ),
    (
        "I would prefer drama movies.",
        "",
        "brief and friendly",
        "Of the ones I just named, In the Mood for Love (2000) and 2046 (2004) are drama films.",
        "Then go for In the Mood for Love (2000) and 2046 (2004): of the ones I named, they "
        "are the drama films.",
    ),
)

# Words that carry no fact: articles, pronouns, auxiliaries, connectives.
_FUNCTION_WORDS = frozenset(
    """a an the and or but nor of in on at to for with from by as into onto over after
    before than then there here if since because so too also just very really quite
    is are was were be been being am it its it's they them their theirs these those
    this that you your yours you'd you'll you're you've i i'd i'm i'll i've me my we
    us our all both each either neither one two three four five six some any every
    more most other others another such same what which who whom whose how why when
    where not no yes do does did done have has had having will would can could may
    might should shall must let let's here's there's that's what's up out about off
    well even still yet only once now they're they've we're""".split()
)
# Words for phrasing a recommendation: they say how the films are offered, not what
# they are.
_PHRASING_WORDS = frozenset(
    """sure great okay ok alright enjoy enjoyed like liked love loved fan taste suit
    fit match try give worth look watch see seen check suggest suggestion recommend
    recommendation pick option choice idea film movie similar kind sort maybe perhaps
    probably definitely something else different next list few couple several
    together way go want think hope happy glad mind interest interested appeal fancy
    new ones named mentioned earlier already lot plenty good nice favourite favorite
    start enjoyable round batch set selection along line vein spirit lineup choose
    chosen offer offered bring brought course consider include work sorry""".split()
)
_TITLE_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
_NUMBER = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️]")
_QUOTED = re.compile(r"[\"“”«»]")
_SENTENCE_END = re.compile(r"[.!]$")
# The question after the rewrite asks for an answer already: "let me know" repeats it.
_INVITATION = re.compile(r"\b(?:let me know|tell me|what you think)\b", re.IGNORECASE)
# The question that ends a reply of the dialogue: "Have you seen any of them?"
_LAST_QUESTION = re.compile(r"(?<=[.!])\s+([^.!?]+\?)$")


class RecommendationWriter:
    def __init__(self, model: LanguageModel | None = None) -> None:
        self.model = model

    def write(self, reply: str, message: str, films: list[str], liked: list[str]) -> str:
        """
        ``reply`` of the dialogue with the model's words in place of its sentence, or
        ``reply`` itself. ``films`` are the films shown, as the reply names them with
        their year; ``liked`` are the titles of the films the user liked.
        """
        body, question = split_question(reply)
        named = [film for film in films if film in body]
        if self.model is None or not named or any(film in question for film in films):
            return reply
        started = time.perf_counter()
        tone = choose(TONES, "recommendation tone")
        try:
            text = self.model.generate(build_prompt(message, liked, tone, body), MAX_NEW_TOKENS)
        except LanguageModelError as error:
            logger.info("Recommendation with the dialogue's sentence: %s", error)
            return reply
        text = _SPACE.sub(" ", _EMOJI.sub("", text.replace("’", "'"))).strip()
        problem = check_rewrite(text, body, named, message, liked)
        if problem is not None:
            logger.info("Rejected recommendation wording %r: %s", text, problem)
            return reply
        logger.info("Recommendation worded in %.2fs", time.perf_counter() - started)
        return f"{text} {question}".strip()

    def warm_up(self) -> None:
        """Word one reply, so that the model's cache of the instructions is ready."""
        message, liked, _, body, _ = FEW_SHOT[1]
        self.write(body, message, ["Sinister (2012)", "Us (2019)", "Insidious (2010)"], [])


def split_question(reply: str) -> tuple[str, str]:
    """The reply without its closing question, and that question ("" if none)."""
    found = _LAST_QUESTION.search(reply)
    if found is None:
        return reply, ""
    return reply[: found.start()].strip(), found[1].strip()


def build_prompt(message: str, liked: list[str], tone: str, body: str) -> list[ChatMessage]:
    """Instructions, the examples as earlier turns, then the sentence to rewrite."""
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_message, shot_liked, shot_tone, shot_body, rewrite in FEW_SHOT:
        messages.append(
            {"role": "user", "content": _task(shot_message, shot_liked, shot_tone, shot_body)}
        )
        messages.append({"role": "assistant", "content": rewrite})
    messages.append({"role": "user", "content": _task(message, ", ".join(liked), tone, body)})
    return messages


def _task(message: str, liked: str, tone: str, body: str) -> str:
    liked_line = f"\nFilms the user liked: {liked}" if liked else ""
    return f"User: {message}{liked_line}\nTone: {tone}\nRecommendation: {body}"


def check_rewrite(
    text: str, body: str, films: list[str], message: str, liked: list[str]
) -> str | None:
    """Why a rewrite of the model cannot be used, or None when it can."""
    if not text or len(text) > MAX_GROWTH * len(body) + EXTRA_CHARS:
        return "empty or too long"
    if not _SENTENCE_END.search(text) or "?" in text:
        return "not a statement"
    if _INVITATION.search(text):
        return "an invitation to answer"
    if _QUOTED.search(text):
        return "a quotation"
    positions = [text.find(film) for film in films]
    if any(position < 0 for position in positions):
        return "a film left out or changed"
    if positions != sorted(positions) or any(text.count(film) > 1 for film in films):
        return "the films in another order"
    rest = text
    for film in films:
        rest = rest.replace(film, " ")
    numbers = set(_NUMBER.findall(rest)) - set(_NUMBER.findall(body))
    if numbers:
        return f"the number {min(numbers)}"
    known = _words(body) | _words(message) | _words(" ".join(liked))
    for word in _TITLE_WORD.findall(rest):
        if _stem(word) not in known | _FUNCTION_WORDS | _PHRASING_WORDS:
            return f"the word {word!r}"
    return None


def _words(text: str) -> set[str]:
    return {_stem(word) for word in _TITLE_WORD.findall(text)}


def _stem(word: str) -> str:
    """A word in lower case without a possessive or a plural ending: "films" is "film"."""
    word = word.lower().removesuffix("'s").removesuffix("'")
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word
