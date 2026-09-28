"""Routes each incoming message to the handler of its question category.

Planned categories: SPARQL query, factual question, embedding question,
recommendation request, AI ethics and regulation question (RAG), and unsafe
or out-of-scope input (guardrails).
"""

import logging

logger = logging.getLogger(__name__)


class Router:
    """Owns the handlers and decides which one answers a message.

    Heavy resources (knowledge graph, embeddings, models) are loaded once in
    ``__init__`` and shared by all chatrooms, so handlers must be thread-safe.
    """

    def __init__(self) -> None:
        pass

    def answer(self, message: str) -> str:
        # Placeholder until the first handler exists: echo the message back.
        return f"Received your message: '{message}'"
