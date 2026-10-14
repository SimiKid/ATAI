"""
Parsing of single-hop questions into an entity, a relation and the missing end.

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
from atai_agent.nlu.entities import STOPWORDS, EntityLinker, EntityMention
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
_SUPERLATIVES = _ASCENDING | _DESCENDING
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
    # False when the graph has no triple of this shape.
    in_graph: bool
    ordering: Ordering | None = None


@dataclass(frozen=True)
class _Question:
    """The words of a question that readings are checked against."""

    words: list[str]
    relations: list[RelationMatch]
    # Positions of words that need no entity: stopwords, relation phrases, superlatives.
    explained: frozenset[int]
    # Exact entity mentions; a quoted one, if any, replaces all the others.
    names: list[EntityMention]
    asks_for_films: bool

    def unexplained(self, mention: EntityMention | None) -> set[int]:
        """Positions of words that neither the mention nor another name accounts for."""
        covered = set(self.explained)
        for name in self.names:
            if mention is None or not mention.overlaps(name.start, name.end):
                covered.update(range(name.start, name.end))
        if mention is not None:
            covered.update(range(mention.start, mention.end))
        return set(range(len(self.words))) - covered


@dataclass(frozen=True)
class _Reading:
    """One interpretation of a question: a mention linked to an entity, and a predicate."""

    mention: EntityMention
    entity: URIRef
    predicate: URIRef
    target: Target
    in_graph: bool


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
    """
    Maps a question to an entity, a predicate and the end of the triple to find.

    Entity and relation are chosen together. Every entity mention and relation phrase
    that do not overlap form a possible reading, and the readings are ranked by:

    1. Consistency of the words. A reading is penalized if its relation phrase lies inside
       a longer name ("star" in "Star Wars"), or if its mention only consists of relation
       words ("the director", which is also a film title).
    2. Quotes, which mark the name the user means.
    3. Unexplained words. A reading that leaves a word unaccounted for has probably
       missed a misspelled name: "Blade Runnner" is not "Blade", the 1998 film. Such
       readings make the parser look for a fuzzy match that covers the word.
    4. The graph: a reading with a matching triple beats one the graph does not confirm.
       In "Who is the composer of The Father?", "father" is part of the title and not the
       relation, because a film has a composer but no father.
    5. Longer mentions first, then the order of the relation rules.

    The parser only reads the graph and keeps no state, so one instance serves all chatrooms.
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
        found = self.relations.find(words)
        relations = found
        if ordering is not None:
            # The date only orders the answers; another relation selects them.
            others = [match for match in found if ordering.predicate not in match.predicates]
            relations = others or found
        explained = {
            i for i, word in enumerate(words) if word in STOPWORDS or word in _SUPERLATIVES
        }
        explained.update(i for match in found for i in range(match.start, match.end))

        mentions = self.linker.mentions(text, tokens)
        if any(mention.quoted for mention in mentions):
            mentions = [mention for mention in mentions if mention.quoted]
        question = _Question(words, relations, frozenset(explained), mentions, asks_for_films)

        reading = self._best_reading(mentions, question)
        if relations and self._may_be_misspelled(reading, question):
            unexplained = question.unexplained(reading.mention if reading else None)
            fuzzy = self.linker.fuzzy_mentions(text, tokens, unexplained)
            if fuzzy:
                # A correction must be confirmed by the graph to replace an exact reading.
                corrected = self._best_reading(
                    [*mentions, *fuzzy], question, fuzzy_needs_graph=reading is not None
                )
                reading = corrected or reading
        if reading is None:
            raise RelationNotFound if mentions and not relations else EntityNotFound

        return ParsedQuestion(
            approach=approach,
            text=text,
            mention=reading.mention.text,
            entity=reading.entity,
            predicate=reading.predicate,
            target=reading.target,
            in_graph=reading.in_graph,
            ordering=ordering,
        )

    def _best_reading(
        self, mentions: list[EntityMention], question: _Question, fuzzy_needs_graph: bool = False
    ) -> _Reading | None:
        """Highest-ranked reading that pairs one of the mentions with a relation phrase."""
        best_key, best = None, None
        for mention in mentions:
            relation_words_only = not mention.quoted and _only_relation_words(
                mention, question.relations, question.words
            )
            unexplained = len(question.unexplained(mention))
            for rank, relation in enumerate(question.relations):
                if mention.overlaps(relation.start, relation.end):
                    continue
                reading = self._reading(mention, relation, question.asks_for_films)
                if not reading.in_graph and (
                    relation_words_only or (mention.fuzzy and fuzzy_needs_graph)
                ):
                    # "the director" only counts as a title if the graph confirms the reading.
                    continue
                inside_name = any(_inside_longer_name(relation, other) for other in mentions)
                key = (
                    relation_words_only + inside_name,
                    not mention.quoted,
                    unexplained,
                    not reading.in_graph,
                    mention.start - mention.end,
                    mention.start,
                    rank,
                )
                if best_key is None or key < best_key:
                    best_key, best = key, reading
        return best

    @staticmethod
    def _may_be_misspelled(reading: _Reading | None, question: _Question) -> bool:
        """Whether a fuzzy match could give a better reading than the exact mentions."""
        if reading is None or not reading.in_graph:
            return True
        return not reading.mention.quoted and bool(question.unexplained(reading.mention))

    def _reading(
        self, mention: EntityMention, relation: RelationMatch, asks_for_films: bool
    ) -> _Reading:
        """
        Link the mention and the relation phrase to a candidate entity and predicate.

        The first combination with a matching triple is taken. Without one, the most
        plausible combination is kept, as the embeddings may still answer it.
        """
        for entity in mention.candidates:
            for predicate in relation.predicates:
                target = self._target_in_graph(entity, predicate, asks_for_films)
                if target is not None:
                    return _Reading(mention, entity, predicate, target, in_graph=True)
        entity = mention.candidates[0]
        films_wanted = asks_for_films and not self._is_film(entity)
        target = Target.HEAD if films_wanted else Target.TAIL
        return _Reading(mention, entity, relation.predicates[0], target, in_graph=False)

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


def _only_relation_words(
    mention: EntityMention, relations: list[RelationMatch], words: list[str]
) -> bool:
    """Whether every word of the mention, apart from stopwords, is part of a relation phrase."""
    content = [i for i in range(mention.start, mention.end) if words[i] not in STOPWORDS]
    return bool(content) and all(
        any(match.start <= i < match.end for match in relations) for i in content
    )


def _inside_longer_name(relation: RelationMatch, mention: EntityMention) -> bool:
    return (
        mention.start <= relation.start
        and relation.end <= mention.end
        and relation.end - relation.start < mention.end - mention.start
    )


def _exists(iterator) -> bool:
    return next(iter(iterator), None) is not None
