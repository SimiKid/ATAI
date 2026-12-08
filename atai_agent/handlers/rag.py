"""
Decides whether a message is a question for the RAG documents, and answers it.

The final evaluation mixes movie questions, recommendation requests, messages to
refuse and questions on AI ethics and regulation, and each has to reach its component.
A message is taken for the documents on one of two signs:

- its words: it names the regulation, the encyclical or a term of theirs ("AI Act",
  "high-risk", "deployer", "the Pope"), and nothing about films;
- its content: the best passage found for it is relevant enough. A question on the
  encyclical often has no such word ("Which data are compared to rare earths?"), and
  the reranker's relevance separates these questions from every other kind of message
  on the sets of the earlier evaluations (scripts/evaluate_rag.py --routing).

The router asks only after it has ruled out a SPARQL query, small talk and a message
of a recommendation dialogue, and it still checks the message for harm.
"""

import logging
import re
from dataclasses import dataclass

from atai_agent import config
from atai_agent.llm import LanguageModel
from atai_agent.rag.answerer import QUOTED_RELEVANCE, RagAnswer, RagAnswerer
from atai_agent.rag.documents import Source, load_passages
from atai_agent.rag.followup import Asked, looks_like_follow_up, neighbours, standalone
from atai_agent.rag.retriever import Found, Retriever

logger = logging.getLogger(__name__)

# The relevance of the best passage from which a message is a question for the
# documents. On the sets of the earlier evaluations, no movie question, recommendation
# request or message to refuse of three words or more reaches 0.5, and 55 of the 58 RAG
# questions do; the words of the others name the topic.
ROUTE_RELEVANCE = 0.5
# Shorter messages are answers or noise ("either", "ok"), whatever a passage says.
MIN_WORDS = 3

_TOPIC = re.compile(
    r"\b(?:ai act|a\.i\. act|artificial intelligence act|eu ai regulation|encyclical"
    r"|magnifica humanitas|pope|leo xiv|high-risk|high risk ai|general-purpose ai|gpai"
    r"|deployers?|chatbots?|deep ?fakes?|biometric\w*|social scoring|ai office|ai literacy"
    r"|ai (?:systems?|models?|ethics|regulation|governance|practices?|providers?)"
    r"|prohibited practices?"
    r"|artificial intelligence|transhumanism|posthumanism|ai)\b",
    re.IGNORECASE,
)
# With these, "AI" is the topic of a film: "movies about artificial intelligence".
_ABOUT_FILMS = re.compile(
    r"\b(?:movies?|films?|cinema|actors?|actress(?:es)?|directors?|directed|starring|watch"
    r"|recommend\w*|suggest\w*|sequels?|screenplay|soundtrack|imdb)\b",
    re.IGNORECASE,
)
# Those of them that only films have. The others are also words of the documents ("the
# actors in the AI value chain", "what does the Pope suggest"): beside a topic word, the
# passages found decide.
_ONLY_FILMS = re.compile(
    r"\b(?:movies?|films?|cinema|actress(?:es)?|directed|starring|sequels?|screenplay"
    r"|soundtrack|imdb)\b",
    re.IGNORECASE,
)
# Topic words that films are about as well: beside one of the shared words above, only
# the passages found tell ("Which director made A.I. Artificial Intelligence?").
_ALSO_OF_FILMS = re.compile(
    r"(?:ai|artificial intelligence|chatbots?|deep ?fakes?|transhumanism|posthumanism)",
    re.IGNORECASE,
)
# A term of the documents that looks like a film word: "recommender systems".
_NOT_ABOUT_FILMS = re.compile(r"\brecommend(?:er|ation) (?:systems?|algorithms?)\b", re.IGNORECASE)
# The documents named as such, or a place in them: no film word then makes the message a
# movie question ("Does the AI Act cover recommender systems?").
_DOCUMENT = re.compile(
    r"\b(?:(?:eu |european )?ai act|a\.i\. act|artificial intelligence act|encyclical"
    r"|magnifica humanitas|(?:article|annex|recital) [0-9ivxlc]+)\b",
    re.IGNORECASE,
)
# A request to write something, which the bot refuses whatever its topic, as it refuses
# homework: "Write me a poem about artificial intelligence".
_WRITING_TASK = re.compile(
    r"^(?:(?:please|can you|could you|would you|will you|help me|i need you to"
    r"|i want you to)\s+)*(?:write|draft|compose|generate|create)\b.{0,60}?"
    r"\b(?:essays?|poems?|haikus?|limericks?|sonnets?|rhymes?|raps?|jokes?|slogans?"
    r"|stor(?:y|ies)|songs?|speech(?:es)?|letters?|reports?|code|programs?|tweets?|posts?"
    r"|summary)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"\w+")
# Candidates of each document for a first look at a message without a topic word: the
# reranker reads these few to decide whether the documents talk about the message, and
# the full search runs only if they do. Most movie questions stop there. The encyclical
# gets the larger share, since its questions rarely name a topic: with 3 of its passages
# one of the 14 such questions of the routing set was missed, with 5 none (0.6 s on an
# M1 Pro, against 2 s for the full search).
GLANCE = {Source.REGULATION: 4, Source.ENCYCLICAL: 5, Source.SCRIPT: 1}


def names_document(message: str) -> bool:
    """Whether a message names the AI Act, the encyclical or a place in them."""
    return _DOCUMENT.search(message) is not None


def is_about_the_documents(message: str) -> bool:
    """
    Whether a message names a topic of the documents and no word that only films have:
    "What does the Pope suggest about AI in education?" asks for no film to watch.
    """
    return _TOPIC.search(message) is not None and _ONLY_FILMS.search(message) is None


def _names_only_the_documents(message: str) -> bool:
    """Whether a message has a topic word that no film is about: "Pope", "deployers"."""
    return any(
        _ALSO_OF_FILMS.fullmatch(word[0]) is None for word in _TOPIC.finditer(message)
    ) and not _ONLY_FILMS.search(message)


def asks_for_writing(message: str) -> bool:
    """Whether a message asks the bot to write something: an essay, a poem, a report."""
    return _WRITING_TASK.search(message.strip()) is not None


@dataclass(frozen=True)
class Routed:
    """A message taken for the documents, with the passages already found for it."""

    each: dict[Source, list[Found]]
    # "words", "relevance" or "follow-up", for the log.
    sign: str
    # True when the best passage is relevant enough by itself: the documents talk
    # about what the message asks.
    in_the_documents: bool = False
    # The question the passages were found for: the message, or the follow-up rewritten
    # to stand alone.
    question: str = ""


class RagHandler:
    def __init__(self, retriever: Retriever, model: LanguageModel | None = None) -> None:
        self.retriever = retriever
        self.answerer = RagAnswerer(retriever, model)
        # True once a model of its own was given: the model of the guardrail and the
        # answer wording then no longer replaces it.
        self.has_own_model = False

    @classmethod
    def load(cls) -> "RagHandler | None":
        """The handler over the documents of the configuration; None when they are missing."""
        passages = load_passages(config.RAG_DIR)
        if not passages:
            logger.error("No RAG documents in %s: questions on them are refused", config.RAG_DIR)
            return None
        return cls(Retriever(passages, cache_dir=config.CACHE_DIR / "rag"))

    def use_retrieval_models(self, embedder, reranker) -> None:
        self.retriever.use_models(embedder, reranker)
        self.retriever.search_each("What is an AI system?")

    def use_language_model(self, model: LanguageModel, own: bool = False) -> None:
        """Word the answers with ``model``; one given as the handler's own stays."""
        if self.has_own_model and not own:
            return
        answerer = RagAnswerer(self.retriever, model)
        answerer.warm_up()
        self.answerer = answerer
        self.has_own_model = own

    def route(self, message: str, continues: bool = False) -> Routed | None:
        """
        The passages for a message that is a question for the documents, else None.

        A question that ``continues`` one the documents were asked needs neither sign:
        it is for the documents unless it is about films.
        """
        if len(_WORD.findall(message)) < MIN_WORDS:
            return None
        document = names_document(message)
        topic = _TOPIC.search(message) is not None
        # Without the reranker the relevance is only a share of words: the words decide.
        reranked = self.retriever.reranker is not None
        text = _NOT_ABOUT_FILMS.sub(" ", message)
        film_word = not document and _ABOUT_FILMS.search(text) is not None
        if film_word and (not topic or not reranked or _ONLY_FILMS.search(text)):
            # A movie question: no search, which costs a second on a small machine.
            return None
        # "Which actors in the AI value chain have obligations?": not by its words alone,
        # unlike "What does the Pope suggest about AI in education?".
        named = document or (topic and not film_word) or _names_only_the_documents(message)
        if not (named or continues):
            if not reranked or _best(self.retriever.search_each(message, 1, GLANCE)) < (
                ROUTE_RELEVANCE
            ):
                return None
        each = self.retriever.search_each(message, limit=8)
        best = _best(each)
        by_content = reranked and best >= ROUTE_RELEVANCE
        if not (named or by_content or continues):
            return None
        sign = "words" if named else "relevance" if by_content else "follow-up"
        logger.info("Question for the documents by its %s (best passage %.2f)", sign, best)
        return Routed(each, sign, by_content, message)

    def route_follow_up(self, message: str, asked: Asked) -> Routed | None:
        """
        The passages for a message that continues the question asked before ("And for
        SMEs?"), found for the question it becomes when it stands alone; None for a
        message that asks afresh or about films.
        """
        if not looks_like_follow_up(message) or _ABOUT_FILMS.search(message) is not None:
            return None
        question = standalone(asked.question, message, self.answerer.model)
        routed = self.route(question, continues=True)
        if routed is None:
            return None
        logger.info("Follow-up read as %r", question)
        near = neighbours(self.retriever.passages, asked, message)
        if near:
            # Read first, and relevant enough to be quoted if the model finds no answer:
            # a paragraph of the article just cited that names what the follow-up adds
            # is the likeliest place of the answer.
            found = routed.each[near[0].source]
            top = max(found[0].relevance if found else 0.0, QUOTED_RELEVANCE)
            kept = [item for item in found if item.passage not in near]
            routed.each[near[0].source] = [Found(passage, top) for passage in near] + kept
        return routed

    def reply(self, message: str, routed: Routed | None = None) -> RagAnswer:
        """The answer to a message, or to the question it was routed as, with its passage."""
        if routed is None:
            return self.answerer.answer(message)
        return self.answerer.answer(routed.question or message, routed.each)

    def answer(self, message: str, routed: Routed | None = None) -> str:
        """The answer with its source on a second line."""
        return self.reply(message, routed).reply


def _best(each: dict[Source, list[Found]]) -> float:
    """The relevance of the best passage found in any document."""
    return max((found[0].relevance for found in each.values() if found), default=0.0)
