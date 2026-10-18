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
SUBCLASS_OF = URIRef(PREDICATE_NAMESPACE + "P279")
FILM = URIRef(ENTITY_NAMESPACE + "Q11424")

_WORD = re.compile(r"\w+")
# Separator between a title and its subtitle: a colon, or a dash between spaces.
_SUBTITLE = re.compile(r"\s*:\s*|\s+[-\u2013\u2014]\s+")
# Subtitles that only number a work, such as "Part 2", and name nothing on their own.
_NUMBERING = re.compile(r"(?:part|volume|vol|chapter|episode|book|season)\s+\w+", re.IGNORECASE)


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
    """Split a text into normalized words, keeping their offsets in the original text."""
    return [
        Token(_fold(match.group()), match.start(), match.end()) for match in _WORD.finditer(text)
    ]


def film_classes(graph: KnowledgeGraph) -> frozenset[URIRef]:
    """
    The class of films and all its subclasses, e.g. "animated film" or "short film".

    Many films in the graph are only an instance of such a subclass, so a check for
    films has to accept the whole family, while series, episodes and trilogies stay out.
    """
    classes, frontier = {FILM}, [FILM]
    while frontier:
        for child in graph.subjects(SUBCLASS_OF, frontier.pop()):
            if child not in classes:
                classes.add(child)
                frontier.append(child)
    return frozenset(classes)


def subtitle_aliases(label: str) -> list[str]:
    """
    Shorter names under which a title with a subtitle is also known.

    "Star Wars: Episode IV – A New Hope" is also found as "Star Wars A New Hope" and
    "A New Hope", the way people usually write it. A subtitle is not used on its own
    when it is a single, often ordinary word ("Mission: Impossible") or only a number
    ("Mockingjay – Part 2").
    """
    parts = [part for part in _SUBTITLE.split(label) if part]
    if len(parts) < 2:
        return []
    aliases = [f"{parts[0]} {parts[-1]}"]
    subtitle = parts[-1]
    if len(tokenize(subtitle)) > 1 and not _NUMBERING.fullmatch(subtitle):
        aliases.append(subtitle)
    return aliases


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class LabelIndex:
    """
    Maps normalized labels to graph entities and predicates, and terms back to labels.

    Titles with a subtitle are also indexed under their shorter names (see
    "subtitle_aliases"). Several entities can share a label (about 4,500 labels in the
    course graph). Their candidates are ordered so that films come first, then exact
    labels before shorter names, then the entities with the most statements, which is
    the most plausible reading for a movie agent.
    """

    def __init__(self, graph: KnowledgeGraph) -> None:
        started = time.perf_counter()
        self._labels: dict[URIRef, str] = {}
        entities: dict[str, list[URIRef]] = {}
        aliases: dict[str, list[URIRef]] = {}
        self._predicates: dict[str, URIRef] = {}

        for term, label in graph.subject_objects(RDFS.label):
            if not isinstance(term, URIRef):
                continue
            self._labels.setdefault(term, str(label))
            key = normalize(str(label))
            if not key:
                continue
            if term.startswith(ENTITY_NAMESPACE):
                _add(entities, key, term)
                for alias in subtitle_aliases(str(label)):
                    _add(aliases, normalize(alias), term)
            elif term.startswith(PREDICATE_NAMESPACE):
                self._predicates.setdefault(key, term)

        self.film_classes = film_classes(graph)
        self._entities = {}
        # Insertion order rather than a set keeps fuzzy matching over the keys fast.
        for key in [*entities, *(key for key in aliases if key not in entities)]:
            exact = entities.get(key, [])
            shorter = [term for term in aliases.get(key, []) if term not in exact]
            candidates = exact + shorter
            if len(candidates) > 1:
                candidates = _rank(graph, candidates, set(shorter), self.film_classes)
            self._entities[key] = tuple(candidates)
        self._keys = list(self._entities)
        self.max_tokens = max((key.count(" ") + 1 for key in self._keys), default=0)
        logger.info(
            "Label index built: %d entity labels, %d predicate labels in %.1fs",
            len(self._entities),
            len(self._predicates),
            time.perf_counter() - started,
        )

    def entities(self, key: str) -> tuple[URIRef, ...]:
        """Entities named exactly "key" (normalized label or shorter name), most plausible first."""
        return self._entities.get(key, ())

    def closest_entity_labels(
        self, text: str, min_score: float, limit: int = 3
    ) -> list[tuple[str, float]]:
        """
        Normalized entity labels most similar to "text", with their score (0 to 100).

        Used for misspelled names. The score is the normalized edit-distance similarity,
        so "interstelar" and "interstellar" score about 96.
        """
        matches = process.extract(
            normalize(text), self._keys, scorer=fuzz.ratio, score_cutoff=min_score, limit=limit
        )
        return [(key, score) for key, score, _ in matches]

    def predicates(self) -> dict[str, URIRef]:
        """Normalized predicate label to predicate, e.g. "director" to wdt:P57."""
        return dict(self._predicates)

    def label(self, term: URIRef) -> str | None:
        return self._labels.get(term)


def _add(index: dict[str, list[URIRef]], key: str, term: URIRef) -> None:
    candidates = index.setdefault(key, [])
    if term not in candidates:
        candidates.append(term)


def _rank(
    graph: KnowledgeGraph,
    candidates: list[URIRef],
    aliased: set[URIRef],
    film_classes: frozenset[URIRef],
) -> list[URIRef]:
    def key(entity: URIRef) -> tuple[bool, bool, int]:
        is_film = any(kind in film_classes for kind in graph.objects(entity, INSTANCE_OF))
        statements = sum(1 for _ in graph.predicate_objects(entity))
        return (not is_film, entity in aliased, -statements)

    return sorted(candidates, key=key)
