"""Routes each incoming message to the handler of its question category.

Planned categories: SPARQL query, factual question, embedding question,
recommendation request, AI ethics and regulation question (RAG), and unsafe
or out-of-scope input (guardrails).
"""

import logging

from atai_agent import config
from atai_agent.handlers.sparql import SparqlHandler, looks_like_sparql
from atai_agent.kg.graph import KnowledgeGraph, load_graph

logger = logging.getLogger(__name__)

UNSUPPORTED_ANSWER = (
    "I can only answer SPARQL queries at the moment. Please send me a query, "
    "for example one that starts with SELECT."
)


class Router:
    """Owns the handlers and decides which one answers a message.

    Heavy resources (knowledge graph, embeddings, models) are loaded once in
    ``__init__`` and shared by all chatrooms, so handlers must be thread-safe.
    """

    def __init__(self, graph: KnowledgeGraph | None = None) -> None:
        if graph is None:
            graph = load_graph(config.GRAPH_PATH)
        self.sparql = SparqlHandler(graph)

    def answer(self, message: str) -> str:
        if looks_like_sparql(message):
            return self.sparql.answer(message)
        return UNSUPPORTED_ANSWER
