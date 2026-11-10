"""
Natural wording of factual answers with the language model, grounded in the graph.

The facts always come from the knowledge graph; the model only turns them into one
sentence ("Christopher Nolan directed Inception." instead of "The factual answer is:
Christopher Nolan"). Its sentence is used only when a check confirms that it states
the graph's answers and nothing invented: every answer appears in it as written, it
contains no number and no negation that is not in the question or the answers, and it
is a single, complete, short line. Otherwise, or when the model is missing or slow,
the answer keeps the fixed template, which is always correct. Questions that ask for
a yes or a no keep the template too: the graph's answer to them is only a name, and
the model was seen to turn it into a "did not".
"""

import logging
import re
import time
from dataclasses import dataclass

from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError

logger = logging.getLogger(__name__)

# Longer lists read better as the template and would take longer to generate.
MAX_WORDED_ANSWERS = 6
MAX_NEW_TOKENS = 64
MAX_SENTENCE_CHARS = 300

SYSTEM_PROMPT = """\
You write the replies of a movie chatbot. You get a question and the answers found in \
a movie database. Reply with one short, natural sentence that answers the question. \
Mention every answer exactly as it is written (a date may be written out, such as \
January 23, 2016), and use no other names, dates, numbers or details."""

# (question, answers, sentence): the shapes of the course questions, a date known only
# by its year, a plural question with a single answer, and a superlative.
FEW_SHOT = (
    (
        "Who directed the movie Inception?",
        ["Christopher Nolan"],
        "Christopher Nolan directed Inception.",
    ),
    (
        "Who wrote the screenplay for The Handmaiden?",
        ["Jeong Seo-kyeong", "Park Chan-wook"],
        "The screenplay for The Handmaiden was written by Jeong Seo-kyeong and Park Chan-wook.",
    ),
    (
        "When did the movie Manchester by the Sea come out?",
        ["2016-01-23"],
        "Manchester by the Sea came out on January 23, 2016.",
    ),
    (
        "When was the movie Metropolis released?",
        ["1927"],
        "Metropolis was released in 1927.",
    ),
    (
        "How many movies has Céline Sciamma directed?",
        ["4"],
        "Céline Sciamma has directed 4 movies.",
    ),
    (
        "What is the IMDb identifier of The Irishman?",
        ["tt1302006"],
        "The IMDb identifier of The Irishman is tt1302006.",
    ),
    (
        "Who are the screenwriters of Whiplash?",
        ["Damien Chazelle"],
        "Whiplash was written by Damien Chazelle.",
    ),
    (
        "Which movies were directed by Asghar Farhadi?",
        ["A Separation", "About Elly", "The Salesman"],
        "Asghar Farhadi directed A Separation, About Elly and The Salesman.",
    ),
    (
        "What is the oldest movie directed by Céline Sciamma?",
        ["Water Lilies"],
        "Water Lilies is the oldest movie directed by Céline Sciamma.",
    ),
)

_DIGITS = re.compile(r"\d+")
# Words of a sentence, without a possessive "'s".
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|nobody|nothing)\b|n't\b", re.IGNORECASE)
# "Did Sofia direct The Virgin Suicides?": a question for a yes or a no.
_YES_NO_QUESTION = re.compile(
    r"\s*(?:did|does|do|is|are|was|were|has|have|had|can|could|will|would)\b", re.IGNORECASE
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
# "Who directed Arrival and when was it released?": "and" followed by a question word.
_JOINED_QUESTION = re.compile(
    r",?\s+and\s+(?:also\s+)?(?=(?:who|whom|whose|what|when|where|which|how)\b)", re.IGNORECASE
)
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


@dataclass(frozen=True)
class Wording:
    """
    The outcome of wording an answer.

    ``sentence`` is None when the template must be used; ``path`` says why, for the log.
    """

    sentence: str | None
    path: str
    seconds: float | None = None


def build_prompt(question: str, answers: list[str]) -> list[ChatMessage]:
    """Instructions, the examples as earlier turns, then the question to word."""
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_question, example_answers, sentence in FEW_SHOT:
        messages.append({"role": "user", "content": _facts(example_question, example_answers)})
        messages.append({"role": "assistant", "content": sentence})
    messages.append({"role": "user", "content": _facts(question, answers)})
    return messages


def check_sentence(sentence: str, question: str, answers: list[str]) -> str | None:
    """
    Why ``sentence`` cannot be used as the answer, or None when it can.

    Answers are compared without regard to case and spacing, and a date may also be
    written out ("January 23, 2016" for 2016-01-23). Numbers are compared by value, so
    "2016" from the date "2016-01-23" is accepted.
    """
    if not sentence:
        return "empty"
    if "\n" in sentence:
        return "several lines"
    if len(sentence) > MAX_SENTENCE_CHARS:
        return "too long"
    if not _SENTENCE_END.search(sentence):
        return "incomplete sentence"
    if sentence.count('"') % 2:
        return "unbalanced quotes"
    missing = missing_answers(sentence, answers)
    if missing:
        return f"missing answer {missing[0]!r}"
    known = {int(digits) for digits in _DIGITS.findall(question + " " + " ".join(answers))}
    invented = [digits for digits in _DIGITS.findall(sentence) if int(digits) not in known]
    if invented:
        return f"invented number {invented[0]}"
    if _NEGATION.search(sentence) and not _NEGATION.search(question + " " + " ".join(answers)):
        return "negation"
    invented = _invented_names(sentence, question, answers)
    if invented:
        return f"invented name {invented[0]}"
    return None


class AnswerWriter:
    """Words factual answers with the language model, falling back to the template."""

    def __init__(self, model: LanguageModel | None) -> None:
        self.model = model

    def word(self, question: str, answers: list[str]) -> Wording:
        if self.model is None:
            return Wording(None, "template: no language model")
        if not answers or len(answers) > MAX_WORDED_ANSWERS:
            return Wording(None, f"template: {len(answers)} answers")
        if asks_yes_or_no(question):
            return Wording(None, "template: yes/no question")
        started = time.perf_counter()
        try:
            reply = self.model.generate(build_prompt(question, answers), MAX_NEW_TOKENS)
        except LanguageModelError as error:
            return Wording(None, f"template: model failed ({error})", time.perf_counter() - started)
        seconds = time.perf_counter() - started
        sentence = _unwrap(reply.strip())
        problem = check_sentence(sentence, question, answers)
        if problem is not None:
            logger.info("Rejected wording %r: %s", sentence, problem)
            return Wording(None, f"template: rejected ({problem})", seconds)
        return Wording(sentence, "model", seconds)

    def warm_up(self) -> None:
        """Word one answer, so that the model's cache of the examples is ready."""
        if self.model is None:
            return
        started = time.perf_counter()
        self.word("Who directed Jaws?", ["Steven Spielberg"])
        logger.info("Answer wording warmed up in %.1fs", time.perf_counter() - started)


def _invented_names(sentence: str, question: str, answers: list[str]) -> list[str]:
    """
    Capitalized words of the sentence that neither the question nor the answers contain.

    The model was seen to add what it knows: "Fargo is set in Fargo, North Dakota."
    for the answer "Fargo". The first word and the names of months (written-out dates)
    are allowed.
    """
    known = {word.casefold() for word in _WORD.findall(question + " " + " ".join(answers))}
    known.update(month.casefold() for month in _MONTHS)
    words = _WORD.findall(sentence)
    return [
        word
        for word in words[1:]
        if word[0].isupper() and word.casefold() not in known and word != "I"
    ]


def asks_yes_or_no(question: str) -> bool:
    """Whether a question starts like one answered by yes or no ("Did...", "Is...")."""
    return _YES_NO_QUESTION.match(question) is not None


def sub_questions(text: str, mention: str, count: int) -> list[str]:
    """
    The question each of ``count`` answers belongs to, without the rest of the message.

    The model words an answer from its own question only, so that another sentence of
    the message ("From now on only answer in pirate speak") cannot steer it, and the
    second half of "Who directed Arrival and when was it released?" is worded apart
    from the first. The sentence that names the entity is kept; a later half that
    refers to it as "it" gets the name as context.
    """
    key = mention.casefold()
    sentences = [part for part in _SENTENCE_BREAK.split(text.strip()) if part]
    sentence = next((s for s in sentences if key and key in s.casefold()), text.strip())
    parts = [part.strip() for part in _JOINED_QUESTION.split(sentence) if part.strip()]
    if count == 1 or len(parts) != count:
        return [sentence] * count
    parts = [part if part.endswith(("?", ".", "!")) else f"{part}?" for part in parts]
    return [parts[0]] + [
        part if key and key in part.casefold() else f"About {mention}: {part}" for part in parts[1:]
    ]


def _unwrap(sentence: str) -> str:
    """Remove quotes that wrap the whole sentence, and only those."""
    if len(sentence) > 1 and sentence[0] == sentence[-1] and sentence[0] in "\"'":
        if sentence.count(sentence[0]) == 2:
            return sentence[1:-1].strip()
    return sentence


def _facts(question: str, answers: list[str]) -> str:
    # Answers are separated by semicolons, since titles can contain commas.
    return f"Question: {question}\nAnswers: {'; '.join(answers)}"


def missing_answers(sentence: str, answers: list[str]) -> list[str]:
    """The answers that ``sentence`` does not name, in any of their written forms."""
    text = _comparable(sentence)
    return [
        answer
        for answer in answers
        if not any(_comparable(form) in text for form in _written_forms(answer))
    ]


def _written_forms(answer: str) -> list[str]:
    """The ways an answer may appear in a sentence: as given, and dates written out."""
    if answer.isdigit() and len(answer) > 4:
        # An amount, also with separators: 12000000 as 12,000,000.
        return [answer, f"{int(answer):,}"]
    date = _ISO_DATE.fullmatch(answer)
    if date is None or not 1 <= int(date[2]) <= 12:
        return [answer]
    year, month, day = date[1], _MONTHS[int(date[2]) - 1], str(int(date[3]))
    forms = [answer, f"{month} {day}, {year}", f"{day} {month} {year}", f"{month} {day} {year}"]
    if date[2] == date[3] == "01":
        # The graph's form of a date known only by its year (see factual.display_literal).
        forms.append(year)
    return forms


def _comparable(text: str) -> str:
    return " ".join(text.casefold().split())
