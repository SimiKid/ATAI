"""Parsing of single-hop questions into an entity, a relation and the missing end.

The steps follow the knowledge-graph question answering pipeline of the course:
entity recognition and linking, relation detection, and the choice of whether the
head or the tail of the triple is asked for. Building and running the query is left
to the factual and embedding handlers, which share this parser.
"""

import re
from dataclasses import dataclass
from enum import Enum

from rdflib import URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import FILM, INSTANCE_OF, PREDICATE_NAMESPACE, LabelIndex, tokenize
from atai_agent.nlu.entities import EntityLinker, EntityMention
from atai_agent.nlu.relations import RelationDetector, RelationMatch

PUBLICATION_DATE = URIRef(PREDICATE_NAMESPACE + "P577")

# "Please answer this question with a factual approach: ..." as used in the evaluation.
_PREFIX = re.compile(
    r"^\s*(?:please\s+)?answer\s+(?:this|the\s+following)\s+question"
    r"(?:\s+(?:with|using)\s+(?:an?\s+)?(?:factual|embeddings?)\s+(?:approach|method))?"
    r"\s*:?\s*",
    re.IGNORECASE,
)
_APPROACH = re.compile(r"\b(factual|embeddings?)\s+(?:approach|method)\b", re.IGNORECASE)

_ASKS_FOR_FILMS = re.compile(r"\b(?:movies?|films?)\b")
_ASCENDING = frozenset({"earliest", "oldest", "first"})
_DESCENDING = frozenset({"latest", "newest", "recent", "recently", "last"})
_DATE_CONTEXT = frozenset({"release", "released", "date", "came", "come", "year", "movie", "film"})


class Approach(Enum):
    """Answering approach requested by the question."""

    FACTUAL = "factual"
    EMBEDDINGS = "embeddings"
    ANY = "any"


class Target(Enum):
    """End of the triple the question asks for."""

    TAIL = "tail"  # The entity is the subject: "Who directed 'Arrival'?"
    HEAD = "head"  # The entity is the object: "Which movies did 'Sofia Coppola' direct?"


@dataclass(frozen=True)
class Ordering:
    """Sort order for superlative questions such as "the earliest release date"."""

    predicate: URIRef
    descending: bool


@dataclass(frozen=True)
class ParsedQuestion:
    approach: Approach
    text: str
    mention: str
    entity: URIRef
    predicate: URIRef
    target: Target
    # False when the graph has no triple of this shape, which only the embeddings can fill.
    in_graph: bool
    ordering: Ordering | None = None


# Mention, entity, predicate, target, and whether the graph has a matching triple.
_Choice = tuple[EntityMention, URIRef, URIRef, Target, bool]


class QuestionNotUnderstood(Exception):
    """Base class for questions that cannot be mapped onto the graph."""


class EntityNotFound(QuestionNotUnderstood):
    pass


class RelationNotFound(QuestionNotUnderstood):
    pass


def split_approach(message: str) -> tuple[Approach, str]:
    """Return the requested approach and the question without the instruction prefix."""
    found = _APPROACH.search(message)
    if found is None:
        approach = Approach.ANY
    elif found.group(1).lower() == "factual":
        approach = Approach.FACTUAL
    else:
        approach = Approach.EMBEDDINGS
    return approach, _PREFIX.sub("", message, count=1).strip()


def detect_ordering(words: list[str]) -> Ordering | None:
    """Detect a superlative over release dates, e.g. "earliest" or "most recent"."""
    vocabulary = set(words)
    if not vocabulary & _DATE_CONTEXT:
        return None
    if vocabulary & _ASCENDING:
        return Ordering(PUBLICATION_DATE, descending=False)
    if vocabulary & _DESCENDING:
        return Ordering(PUBLICATION_DATE, descending=True)
    return None


class QuestionParser:
    """Maps a question to an entity, a predicate and the end of the triple to find.

    Entity and relation are chosen together: the first pair, in order of plausibility,
    for which the graph has a matching triple wins. This resolves most ambiguities,
    e.g. "father" in "Who is the composer of The Father?" is part of the title and not
    the relation, because a film has a composer but no father. The parser only reads
    the graph and keeps no state, so one instance serves all chatrooms.
    """

    def __init__(self, graph: KnowledgeGraph, labels: LabelIndex) -> None:
        self.graph = graph
        self.linker = EntityLinker(labels)
        self.relations = RelationDetector(labels)

    def parse(self, message: str) -> ParsedQuestion:
        approach, text = split_approach(message)
        tokens = tokenize(text)
        words = [token.text for token in tokens]
        asks_for_films = bool(_ASKS_FOR_FILMS.search(" ".join(words)))

        ordering = detect_ordering(words)
        relations = self.relations.find(words)
        if ordering is not None:
            # The date only orders the answers; another relation selects them.
            others = [match for match in relations if ordering.predicate not in match.predicates]
            relations = others or relations

        mentions = self.linker.mentions(text, tokens)
        found = self._match(mentions, relations, asks_for_films)
        if found is None:
            excluded = {i for match in relations for i in range(match.start, match.end)}
            fuzzy = self.linker.fuzzy_mention(text, tokens, excluded)
            if fuzzy is not None:
                mentions.append(fuzzy)
                found = self._match([fuzzy], relations, asks_for_films)
        if found is None:
            found = self._guess(mentions, relations, asks_for_films)

        mention, entity, predicate, target, in_graph = found
        return ParsedQuestion(
            approach=approach,
            text=text,
            mention=mention.text,
            entity=entity,
            predicate=predicate,
            target=target,
            in_graph=in_graph,
            ordering=ordering,
        )

    def _match(
        self,
        mentions: list[EntityMention],
        relations: list[RelationMatch],
        asks_for_films: bool,
    ) -> _Choice | None:
        """First entity and predicate pair that occurs in the graph."""
        for mention in mentions:
            for relation in relations:
                if mention.overlaps(relation.start, relation.end):
                    continue
                for entity in mention.candidates:
                    for predicate in relation.predicates:
                        target = self._target_in_graph(entity, predicate, asks_for_films)
                        if target is not None:
                            return mention, entity, predicate, target, True
        return None

    def _guess(
        self,
        mentions: list[EntityMention],
        relations: list[RelationMatch],
        asks_for_films: bool,
    ) -> _Choice:
        """Most plausible pair when the graph confirms none, as embeddings may still answer."""
        if not relations:
            raise RelationNotFound if mentions else EntityNotFound
        for mention in mentions:
            for relation in relations:
                if not mention.overlaps(relation.start, relation.end):
                    entity = mention.candidates[0]
                    films_wanted = asks_for_films and not self._is_film(entity)
                    target = Target.HEAD if films_wanted else Target.TAIL
                    return mention, entity, relation.predicates[0], target, False
        # Every mention is part of a relation phrase, e.g. "composer" in "Who is the composer?".
        raise EntityNotFound

    def _target_in_graph(
        self, entity: URIRef, predicate: URIRef, asks_for_films: bool
    ) -> Target | None:
        has_tail = _exists(self.graph.objects(entity, predicate))
        has_head = _exists(self.graph.subjects(predicate, entity))
        if has_tail and has_head:
            # E.g. "follows" links films both ways; a question asking for films about a
            # person or company wants the films that point to it.
            return Target.HEAD if asks_for_films and not self._is_film(entity) else Target.TAIL
        if has_tail:
            return Target.TAIL
        if has_head:
            return Target.HEAD
        return None

    def _is_film(self, entity: URIRef) -> bool:
        return (entity, INSTANCE_OF, FILM) in self.graph


def _exists(iterator) -> bool:
    return next(iter(iterator), None) is not None
