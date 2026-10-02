"""Loading of the course knowledge graph and time limits for reading it."""

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from rdflib import Graph

logger = logging.getLogger(__name__)

ENTITY_NAMESPACE = "http://www.wikidata.org/entity/"

# Prefixes of the course dataset, offered to queries that do not declare them. The
# graph itself stores full IRIs, so loading it keeps every namespace as it is.
PREFIXES = {
    "ddis": "http://ddis.ch/atai/",
    "wd": ENTITY_NAMESPACE,
    "wdt": "http://www.wikidata.org/prop/direct/",
    "schema": "http://schema.org/",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

# Within one lookup, the deadline is checked again after this many matches.
_CHECK_INTERVAL = 256

_clock = time.monotonic
_limits = threading.local()


class QueryTimeout(Exception):
    """Raised by a graph lookup once the time limit of the calling thread has passed."""


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Let graph lookups made by the current thread fail once ``seconds`` have passed."""
    _limits.deadline = _clock() + seconds
    try:
        yield
    finally:
        _limits.deadline = None


class KnowledgeGraph(Graph):
    """In-memory graph whose lookups observe the time limit of the calling thread.

    The SPARQL engine cannot cancel a running query, but every step of a query reads
    the graph through ``triples``. Checking the deadline there stops a query shortly
    after its time is up, whatever it is computing, and frees its worker thread.
    """

    def triples(self, triple):
        deadline = getattr(_limits, "deadline", None)
        if deadline is None:
            return super().triples(triple)
        if _clock() > deadline:
            raise QueryTimeout
        return _until(deadline, super().triples(triple))


def _until(deadline: float, matches: Iterator) -> Iterator:
    for count, match in enumerate(matches, start=1):
        if count % _CHECK_INTERVAL == 0 and _clock() > deadline:
            raise QueryTimeout
        yield match


def load_graph(path: Path) -> KnowledgeGraph:
    """Parse the N-Triples knowledge graph into memory.

    This takes around a minute for the course graph, so it is done once at startup
    and the resulting graph is shared by all handlers.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Knowledge graph not found at {path}. Set ATAI_GRAPH_PATH or ATAI_DATA_DIR."
        )
    logger.info("Loading knowledge graph from %s", path)
    started = time.perf_counter()
    graph = KnowledgeGraph()
    graph.parse(path, format="nt")
    logger.info(
        "Knowledge graph loaded: %d triples in %.1fs", len(graph), time.perf_counter() - started
    )
    return graph
