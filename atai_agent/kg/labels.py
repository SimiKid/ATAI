"""Label index of the knowledge graph used to find entities and relations by name."""

import logging
import re
import time
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz, process
from rdflib import RDFS, URIRef

from atai_agent.kg.graph import ENTITY_NAMESPACE, KnowledgeGraph

logger = logging.getLogger(__name__)

PREDICATE_NAMESPACE = "http://www.wikidata.org/prop/direct/"
INSTANCE_OF = URIRef(PREDICATE_NAMESPACE + "P31")
FILM = URIRef(ENTITY_NAMESPACE + "Q11424")

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Token:
    """A word of a text in normalized form, with its character offsets in that text."""

    text: str
    start: int
    end: int


def normalize(text: str) -> str:
    """
    Fold case and accents and reduce punctuation to word boundaries.

    Labels and questions go through the same function, so "Céline Sciamma" matches
    "celine sciamma" and "The Cat o' Nine Tails" matches "the cat o nine tails".
    """
    return " ".join(token.text for token in tokenize(text))


def tokenize(text: str) -> list[Token]:
    """Split a text into normalised words, keeping their offsets in the original text."""
    return [
        Token(_fold(match.group()), match.start(), match.end()) for match in _WORD.finditer(text)
    ]


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class LabelIndex:
    """
    Maps normalised labels to graph entities and predicates, and terms back to labels.

    Several entities can share a label (about 4,500 labels in the course graph). Their
    candidates are ordered so that films come first, then the entities with the most
    statements, which is the most plausible reading for a movie agent.
    """

    def __init__(self, graph: KnowledgeGraph) -> None:
        started = time.perf_counter()
        self._labels: dict[URIRef, str] = {}
        entities: dict[str, list[URIRef]] = {}
        self._predicates: dict[str, URIRef] = {}

        for term, label in graph.subject_objects(RDFS.label):
            if not isinstance(term, URIRef):
                continue
            self._labels.setdefault(term, str(label))
            key = normalize(str(label))
            if not key:
                continue
            if term.startswith(ENTITY_NAMESPACE):
                candidates = entities.setdefault(key, [])
                if term not in candidates:
                    candidates.append(term)
            elif term.startswith(PREDICATE_NAMESPACE):
                self._predicates.setdefault(key, term)

        self._entities = {
            key: tuple(_rank(graph, candidates) if len(candidates) > 1 else candidates)
            for key, candidates in entities.items()
        }
        self._keys = list(self._entities)
        self.max_tokens = max((key.count(" ") + 1 for key in self._keys), default=0)
        logger.info(
            "Label index built: %d entity labels, %d predicate labels in %.1fs",
            len(self._entities),
            len(self._predicates),
            time.perf_counter() - started,
        )

    def entities(self, key: str) -> tuple[URIRef, ...]:
        """Entities whose normalised label is exactly "key", most plausible first."""
        return self._entities.get(key, ())

    def closest_entity_label(self, text: str, min_score: float) -> tuple[str, float] | None:
        """
        Normalized entity label most similar to "text" and its score (0 to 100).

        Used for misspelled names. The score is the normalized edit-distance similarity,
        so "interstelar" and "interstellar" score about 96.
        """
        match = process.extractOne(
            normalize(text), self._keys, scorer=fuzz.ratio, score_cutoff=min_score
        )
        return (match[0], match[1]) if match else None

    def predicates(self) -> dict[str, URIRef]:
        """Normalized predicate label to predicate, e.g. "director" to wdt:P57."""
        return dict(self._predicates)

    def label(self, term: URIRef) -> str | None:
        return self._labels.get(term)


def _rank(graph: KnowledgeGraph, candidates: list[URIRef]) -> list[URIRef]:
    def key(entity: URIRef) -> tuple[bool, int]:
        is_film = (entity, INSTANCE_OF, FILM) in graph
        statements = sum(1 for _ in graph.predicate_objects(entity))
        return (not is_film, -statements)

    return sorted(candidates, key=key)
