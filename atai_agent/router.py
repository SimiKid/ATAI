"""
Routes each incoming message to the handler of its question category.

Planned categories: SPARQL query, factual question, embedding question,
recommendation request, AI ethics and regulation question (RAG), and unsafe
or out-of-scope input (guardrails).
"""

import logging

from atai_agent import config
from atai_agent.handlers.factual import FactualHandler
from atai_agent.handlers.sparql import SparqlHandler, looks_like_sparql
from atai_agent.kg.graph import KnowledgeGraph, load_graph
from atai_agent.kg.labels import LabelIndex
from atai_agent.nlu.question import EntityNotFound, QuestionParser, RelationNotFound

logger = logging.getLogger(__name__)

ENTITY_NOT_FOUND_ANSWER = (
    "I could not find the movie or person you are asking about. Could you write the "
    "title or name in quotes, for example: Who directed 'Arrival'?"
)
RELATION_NOT_FOUND_ANSWER = (
    "I am not sure what you would like to know. You can ask me, for example, who "
    "directed a movie, when it came out, or what its genre is."
)


class Router:
    """
    Owns the handlers and decides which one answers a message.

    Heavy resources (knowledge graph, embeddings, models) are loaded once in
    ``__init__`` and shared by all chatrooms, so handlers must be thread-safe.
    """

    def __init__(self, graph: KnowledgeGraph | None = None) -> None:
        if graph is None:
            graph = load_graph(config.GRAPH_PATH)
        labels = LabelIndex(graph)
        self.sparql = SparqlHandler(graph)
        self.parser = QuestionParser(graph, labels)
        self.factual = FactualHandler(graph, labels)

    def answer(self, message: str) -> str:
        if looks_like_sparql(message):
            return self.sparql.answer(message)
        return self.answer_question(message)

    def answer_question(self, message: str) -> str:
        comparison = self.parser.parse_comparison(message)
        if comparison is not None:
            answer = self.factual.answer_comparison(comparison)
            if answer is not None:
                return answer
        yes_no = self.parser.parse_yes_no(message)
        if yes_no is not None:
            return self.factual.answer_yes_no(yes_no)
        try:
            question = self.parser.parse(message)
        except EntityNotFound:
            return ENTITY_NOT_FOUND_ANSWER
        except RelationNotFound:
            return RELATION_NOT_FOUND_ANSWER
        logger.info(
            "Parsed as %s %s, looking for the %s (%s approach)",
            question.entity,
            question.predicate,
            question.target.value,
            question.approach.value,
        )
        answer = self.factual.answer(question)
        if not question.followups:
            return answer
        # Two questions in one message get one sentence each.
        answers = [answer, *(self.factual.answer(part) for part in question.followups)]
        return ". ".join(part.rstrip(".") for part in answers) + "."
