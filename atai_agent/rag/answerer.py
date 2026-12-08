"""
Answers a question on AI ethics and regulation from the passages found for it.

The course orders the documents: the regulation first, the encyclical when the
regulation does not answer. The reranker gives the best passage of each document a
relevance on one scale, so the regulation is used unless the encyclical fits clearly
better; and when the language model finds no answer in the passages of the document
chosen, the other document is tried before the bot says that it found nothing. The
course script is complementary material and comes last: it is read only when neither
document answers, for the questions on AI ethics that the lecture covers and the two
documents do not (fairness measures, explainability, AI safety).

The language model only words what the passages say. It gets the few best passages,
numbered, and replies with the number of the passage it used and a short answer. Its
answer is used only when every figure in it stands in that passage or in the question,
written the same way ("EUR 35 million" for "EUR 35 000 000" is not);
otherwise, or without the model, the reply is the sentence of the best passage that
shares most with the question, quoted as it is. Every reply names its source the way
the course does: "(Regulation, Article 6(3))".
"""

import logging
import re
import time
from dataclasses import dataclass

from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.index import terms
from atai_agent.rag.retriever import Found, Retriever

logger = logging.getLogger(__name__)

# Passages shown to the language model, chosen among this many found.
PASSAGES_IN_PROMPT = 4
PASSAGES_FOUND = 8
# With this many passages of the operative text found, the recitals are left out: a
# recital explains an article in similar words, and the answer should cite the article.
ENOUGH_OPERATIVE = 2
# A passage this relevant is quoted when the model finds no answer in it: the reranker
# and the model disagree, and a quotation with its source is the safer reply.
QUOTED_RELEVANCE = 0.5
MAX_QUOTED_CHARS = 420
MAX_NEW_TOKENS = 110
MAX_ANSWER_CHARS = 600
# The encyclical is used instead of the regulation when its best passage is this much
# more relevant, on the reranker's scale of 0 to 1. On the question set, the widest gap
# in favour of the wrong document is 0.03 for the regulation's questions.
ENCYCLICAL_MARGIN = 0.25
# Below this relevance a document is not worth showing to the model.
MIN_FALLBACK_RELEVANCE = 0.2
# A passage this relevant is clearly the place asked for: the model then only sees the
# passages within CLEAR_MARGIN of it, since it sometimes answers from a weaker one that
# shares the words of the question (fines of Article 101 for a question on Article 99).
CLEAR_RELEVANCE = 0.9
CLEAR_MARGIN = 0.5

NOT_FOUND_ANSWER = (
    "I could not find this in the AI Act, in the encyclical Magnifica Humanitas or in the "
    "course script. Could you ask it in other words?"
)

SYSTEM_PROMPT = """\
You answer questions about AI ethics and regulation for a chatbot. You get numbered \
passages from an official document and a question. Answer only with what the passages \
say, in one or two short sentences, and keep their exact figures, dates and terms. Do \
not use anything you know from elsewhere. Reply in this form:
Source: the number of the one passage that contains the answer
Answer: your answer
If none of the passages answers the question, reply with "Source: 0" and nothing else."""

# (passages, question, reply): a figure to keep as written, found in one of two passages
# of the same article; a definition; and a question that the passages do not answer.
FEW_SHOT = (
    (
        (
            "Testing of high-risk AI systems in real world conditions outside AI regulatory "
            "sandboxes. Providers or prospective providers may conduct the testing in real "
            "world conditions only where all of the following conditions are met: (b) the "
            "market surveillance authority in the Member State where the testing in real "
            "world conditions is to be conducted has approved the testing in real world "
            "conditions and the real-world testing plan; where the market surveillance "
            "authority has not provided an answer within 30 days, the testing in real world "
            "conditions and the real-world testing plan shall be understood to have been "
            "approved;",
            "Testing of high-risk AI systems in real world conditions outside AI regulatory "
            "sandboxes. Providers or prospective providers may conduct the testing in real "
            "world conditions only where all of the following conditions are met: (f) the "
            "testing in real world conditions does not last longer than necessary to achieve "
            "its objectives and in any case not longer than six months, which may be "
            "extended for an additional period of six months;",
        ),
        "What if the authority does not answer a plan for testing in real world conditions?",
        "Source: 1\nAnswer: If the market surveillance authority has not answered within 30 "
        "days, the testing in real world conditions and the real-world testing plan are "
        "understood to have been approved.",
    ),
    (
        (
            "AI literacy. Providers and deployers of AI systems shall take measures to "
            "ensure, to their best extent, a sufficient level of AI literacy of their staff.",
            "Definitions. ‘deployer’ means a natural or legal person, public authority, "
            "agency or other body using an AI system under its authority except where the "
            "AI system is used in the course of a personal non-professional activity.",
        ),
        "Who is a deployer?",
        "Source: 2\nAnswer: A natural or legal person, public authority, agency or other "
        "body that uses an AI system under its authority, except for personal "
        "non-professional use.",
    ),
    (
        (
            "The value of work. Work is not only a means of earning a living; it is a "
            "dimension of human dignity and of participation in the common good.",
        ),
        "How many hours per week should people work?",
        "Source: 0",
    ),
)

# The model sometimes names several passages: "Source: 1, 2" or "Source: 1-3".
_REPLY = re.compile(r"^\s*Source:\s*([\d\s,and-]+?)\s*(?:\n+\s*Answer:\s*(.*))?$", re.DOTALL)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
_DIGITS = re.compile(r"\d+")
# A figure as it is written, with the spaces or commas that group its digits:
# "35 000 000", "7", "2026", "1.5".
_FIGURE = re.compile(r"\d+(?:[ \u00a0\u202f.,]\d+)*")
_DIGIT_GROUPING = re.compile(r"[ \u00a0\u202f,]")
# A sentence ends at a period that does not follow the number of a point ("3.", "(a)").
_SENTENCE = re.compile(r"(?:[^.!?;]|(?<=\b\d)\.|(?<=\b\d\d)\.)+(?:[.!?;]+|$)")
_SPACE = re.compile(r"\s+")
# An answer that only says that the passages have none, in the model's own words.
_NO_ANSWER = re.compile(
    r"\b(?:do(?:es)? not (?:explicitly |directly )?(?:define|explain|say|state|mention|specify"
    r"|address|provide|contain|answer)|(?:is|are) not (?:provided|mentioned|defined|stated"
    r"|specified|addressed)|no (?:information|answer|mention))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RagAnswer:
    """An answer with the passage it comes from; ``passage`` is None when nothing was found."""

    text: str
    passage: Passage | None = None
    # "model" or "extract", for the log and the evaluation.
    path: str = "none"

    @property
    def reply(self) -> str:
        """The answer and, on a line of its own, where it comes from."""
        if self.passage is None:
            return self.text
        return f"{self.text}\n({self.passage.citation})"


class RagAnswerer:
    def __init__(self, retriever: Retriever, model: LanguageModel | None = None) -> None:
        self.retriever = retriever
        self.model = model

    def answer(self, question: str, each: dict[Source, list[Found]] | None = None) -> RagAnswer:
        """The answer to a question; ``each`` are its passages when already searched."""
        started = time.perf_counter()
        if each is None:
            each = self.retriever.search_each(question, PASSAGES_FOUND)
        searched = time.perf_counter() - started
        each = {source: for_prompt(found) for source, found in each.items()}
        answer = None
        order = documents_in_order(each)
        # A document without a passage worth reading is not shown to the model. When none
        # has one, the better of the two documents gets its chance: the reranker may
        # underrate a passage, and the script is no answer of last resort.
        worth = [s for s in order if each[s][0].relevance >= MIN_FALLBACK_RELEVANCE]
        official = [s for s in order if s is not Source.SCRIPT]
        if any(each[s][0].relevance >= QUOTED_RELEVANCE for s in official):
            # A document talks about the question: the script does not answer in its place.
            worth = [s for s in worth if s is not Source.SCRIPT]
        if not worth:
            worth = sorted(official, key=lambda s: -each[s][0].relevance)[:1]
        for source in worth:
            answer = self._from_passages(question, each[source])
            if answer is not None:
                break
        if answer is None and order:
            best = each[order[0]][0]
            if self.model is None or best.relevance >= QUOTED_RELEVANCE:
                answer = _extract(question, best.passage)
        if answer is None:
            answer = RagAnswer(NOT_FOUND_ANSWER)
        logger.info(
            "RAG answer from %s by %s (search %.2fs, total %.2fs)",
            answer.passage.citation if answer.passage is not None else "no passage",
            answer.path,
            searched,
            time.perf_counter() - started,
        )
        return answer

    def _from_passages(self, question: str, found: list[Found]) -> RagAnswer | None:
        """The model's answer from these passages; None when it finds none in them."""
        passages = [item.passage for item in found]
        if self.model is None:
            return None
        try:
            reply = self.model.generate(
                build_prompt(question, passages), MAX_NEW_TOKENS, reply_prefix="Source:"
            )
        except LanguageModelError as error:
            logger.info("RAG answer without the model: %s", error)
            return _extract(question, passages[0])
        parsed = _REPLY.match(reply)
        numbers = _cited(parsed[1], len(passages)) if parsed is not None else None
        if numbers == [0]:
            return None
        text = _whole_sentences(_SPACE.sub(" ", parsed[2] or "").strip()) if parsed else ""
        if not numbers or not text:
            logger.info("Rejected RAG reply %r: not in the form asked for", reply)
            return _quoted(question, found[0])
        # Of several passages named, the one the answer shares most words with is cited.
        said = set(terms(text))
        cited = [passages[number - 1] for number in numbers]
        passage = max(cited, key=lambda item: len(said & set(terms(item.text))))
        if _NO_ANSWER.search(text):
            return None
        # The pages of the script are read as one text: a figure may stand in the
        # passage before the one named. In the documents it has to be in the place cited.
        script = passage.source is Source.SCRIPT
        problem = check_answer(text, question, passages if script else cited)
        if problem is not None:
            logger.info("Rejected RAG answer %r: %s", text, problem)
            return _quoted(question, next(item for item in found if item.passage is passage))
        return RagAnswer(text, passage, "model")

    def warm_up(self) -> None:
        """Answer one question, so that the model's cache of the instructions is ready."""
        started = time.perf_counter()
        self.answer("What is an AI system?")
        logger.info("RAG answers warmed up in %.1fs", time.perf_counter() - started)


def for_prompt(found: list[Found]) -> list[Found]:
    """The passages to show the model: without the recitals when the articles suffice."""
    operative = [item for item in found if not item.passage.place.startswith("Recital")]
    if found and found[0] in operative and len(operative) >= ENOUGH_OPERATIVE:
        found = operative
    if found and found[0].relevance >= CLEAR_RELEVANCE:
        close = found[0].relevance - CLEAR_MARGIN
        found = [item for item in found if item.relevance >= close]
    return found[:PASSAGES_IN_PROMPT]


def documents_in_order(each: dict[Source, list[Found]]) -> list[Source]:
    """
    The documents that have a passage for the question, the one to answer from first:
    the regulation, unless the encyclical fits clearly better; the course script last.
    """
    best = {source: found[0].relevance for source, found in each.items() if found}
    order = [source for source in Source if source in best]
    if (
        Source.ENCYCLICAL in best
        and best[Source.ENCYCLICAL] - best.get(Source.REGULATION, 0.0) >= ENCYCLICAL_MARGIN
    ):
        order.remove(Source.ENCYCLICAL)
        order.insert(0, Source.ENCYCLICAL)
    return order


def build_prompt(question: str, passages: list[Passage]) -> list[ChatMessage]:
    """Instructions, the examples as earlier turns, then the passages and the question."""
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_passages, example_question, reply in FEW_SHOT:
        messages.append({"role": "user", "content": _task(example_question, example_passages)})
        messages.append({"role": "assistant", "content": reply})
    texts = [
        f"{passage.heading}. {passage.text}" if passage.heading else passage.text
        for passage in passages
    ]
    messages.append({"role": "user", "content": _task(question, texts)})
    return messages


def _task(question: str, passages) -> str:
    numbered = "\n".join(f"[{number}] {text}" for number, text in enumerate(passages, 1))
    return f"Passages:\n{numbered}\n\nQuestion: {question}"


def _cited(numbers: str, count: int) -> list[int] | None:
    """The passages a reply names, in order; [0] for none; None when a number is not one."""
    found = [int(digits) for digits in _DIGITS.findall(numbers)]
    if "-" in numbers and len(found) == 2 and found[0] < found[1]:
        found = list(range(found[0], found[1] + 1))
    if not found or any(number > count for number in found):
        return None
    cited = [number for number in dict.fromkeys(found) if number]
    return cited or [0]


def _whole_sentences(text: str) -> str:
    """An answer cut off by the token limit, without its unfinished last sentence."""
    if not text or _SENTENCE_END.search(text):
        return text
    sentences = [part.strip() for part in _SENTENCE.findall(text)]
    whole = " ".join(part for part in sentences[:-1] if not part.endswith(";"))
    return whole or text


def check_answer(text: str, question: str, passages: list[Passage]) -> str | None:
    """Why an answer of the model cannot be used, or None when it can."""
    if len(text) > MAX_ANSWER_CHARS:
        return "too long"
    if not _SENTENCE_END.search(text):
        return "incomplete sentence"
    # Figures are compared whole: "35" is not a figure of a passage that says
    # "35 000 000", so an amount put in other words gives way to the passage's own.
    known = _figures(question + " " + " ".join(item.text for item in passages))
    invented = [figure for figure in _FIGURE.findall(text) if _plain(figure) not in known]
    if invented:
        return f"number {invented[0]} is not in the passage"
    return None


def _figures(text: str) -> set[str]:
    """The figures of a text, each without the spaces or commas that group its digits."""
    return {_plain(figure) for figure in _FIGURE.findall(text)}


def _plain(figure: str) -> str:
    return _DIGIT_GROUPING.sub("", figure)


def _quoted(question: str, found: Found) -> RagAnswer | None:
    """
    The sentence of a passage quoted in place of an answer of the model that cannot be
    used; None when the passage is not relevant enough to stand for the answer. "Who is
    the pope?" finds a paragraph that names an earlier pope: quoting it would answer
    the question wrongly, and the next document or "I could not find this" is better.
    """
    if found.relevance < QUOTED_RELEVANCE:
        return None
    return _extract(question, found.passage)


def _extract(question: str, passage: Passage) -> RagAnswer:
    """
    The sentence of a passage that shares most with the question, as it is written; the
    start of the passage when that sentence is only the opening of a list.
    """
    asked = set(terms(question, expand=True))
    sentences = [part.strip() for part in _SENTENCE.findall(passage.text) if part.strip()]
    best = max(
        sentences or [passage.text],
        key=lambda sentence: len(asked & set(terms(sentence))) / (len(terms(sentence)) ** 0.5 + 1),
    )
    if best.endswith(":") or len(best.split()) < 8:
        best = passage.text
        if len(best) > MAX_QUOTED_CHARS:
            best = best[:MAX_QUOTED_CHARS].rsplit(" ", 1)[0] + " ..."
    return RagAnswer(best.rstrip(";"), passage, "extract")
