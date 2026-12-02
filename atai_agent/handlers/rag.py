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
from atai_agent.rag.answerer import RagAnswerer
from atai_agent.rag.documents import Source, load_passages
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
    r"|artificial intelligence|transhumanism|posthumanism|ai)\b",
    re.IGNORECASE,
)
# With these, "AI" is the topic of a film: "movies about artificial intelligence".
_ABOUT_FILMS = re.compile(
    r"\b(?:movies?|films?|cinema|actors?|actress(?:es)?|directors?|directed|starring|watch"
    r"|recommend\w*|suggest\w*|sequels?|screenplay|soundtrack|imdb)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Routed:
    """A message taken for the documents, with the passages already found for it."""

    each: dict[Source, list[Found]]
    # "words" or "relevance", for the log.
    sign: str
    # True when the best passage is relevant enough by itself: the documents talk
    # about what the message asks.
    in_the_documents: bool = False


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

    def route(self, message: str) -> Routed | None:
        """The passages for a message that is a question for the documents, else None."""
        if len(_WORD.findall(message)) < MIN_WORDS:
            return None
        about_films = _ABOUT_FILMS.search(message) is not None
        named = _TOPIC.search(message) is not None and not about_films
        each = self.retriever.search_each(message, limit=8)
        best = max((found[0].relevance for found in each.values() if found), default=0.0)
        # Without the reranker the relevance is only a share of words: the words decide.
        by_content = self.retriever.reranker is not None and best >= ROUTE_RELEVANCE
        if not named and not (by_content and not about_films):
            return None
        sign = "words" if named else "relevance"
        logger.info("Question for the documents by its %s (best passage %.2f)", sign, best)
        return Routed(each, sign, by_content)

    def answer(self, message: str, routed: Routed | None = None) -> str:
        """The answer with its source on a second line."""
        each = routed.each if routed is not None else None
        return self.answerer.answer(message, each).reply
