"""
Parsing of single-hop questions into an entity, a relation and the missing end.

The steps follow the knowledge-graph question answering pipeline of the course:
entity recognition and linking, relation detection, and the choice of whether the
head or the tail of the triple is asked for. Building and running the query is left
to the factual and embedding handlers, which share this parser.
"""

import re
from dataclasses import dataclass, field
from enum import Enum

from rdflib import URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import FILM, INSTANCE_OF, PREDICATE_NAMESPACE, LabelIndex, tokenize
from atai_agent.nlu.entities import STOPWORDS, EntityLinker, EntityMention
from atai_agent.nlu.relations import (
    MADE_FILM,
    RelationDetector,
    RelationMatch,
    word_range,
    word_starts,
)

PUBLICATION_DATE = URIRef(PREDICATE_NAMESPACE + "P577")
BOX_OFFICE = URIRef(PREDICATE_NAMESPACE + "P2142")
RATING = URIRef("http://ddis.ch/atai/rating")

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
# Superlatives over a numeric value, matched on the normalized text.
_VALUE_ORDERINGS = (
    (
        re.compile(r"\b(?:highest|best|top|most) ?rated\b|\b(?:highest|best|top) ratings?\b"),
        RATING,
        True,
    ),
    (
        re.compile(r"\b(?:lowest|worst) ?rated\b|\b(?:lowest|worst) ratings?\b"),
        RATING,
        False,
    ),
    (
        re.compile(
            r"\b(?:highest|top|biggest|most) ?grossing\b|\bmost (?:successful|money)\b"
            r"|\b(?:highest|biggest|largest) box office\b"
        ),
        BOX_OFFICE,
        True,
    ),
    (
        re.compile(
            r"\b(?:lowest|least) ?grossing\b|\bleast (?:successful|money)\b"
            r"|\blowest box office\b"
        ),
        BOX_OFFICE,
        False,
    ),
)
_COUNT = re.compile(r"\bhow many\b|\bnumber of\b")
_NEGATIONS = frozenset({"not", "never", "without", "except", "excluding"})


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
    # Numeric values are compared as numbers, dates as strings.
    numeric: bool = False


@dataclass(frozen=True)
class Filter:
    """
    A condition on the answers: a link to one of the candidate entities, through one
    of the predicates (any predicate when empty). Negated, the link must not exist:
    "Which movies by Sofia Coppola are not in Japanese?"
    """

    predicates: tuple[URIRef, ...]
    candidates: tuple[URIRef, ...]
    negated: bool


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
    # "How many ...": the number of answers is asked for.
    count: bool = False
    filters: tuple[Filter, ...] = ()
    # "Which movies ...": the answers are meant to be films.
    asks_for_films: bool = False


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
    # Positions of negating words: "films by X that did NOT win an award".
    negations: frozenset[int] = frozenset()
    # Every exact mention, quoted or not: the further names a reading may leave over.
    all_names: list[EntityMention] = field(default_factory=list)

    def left_over(self, mention: EntityMention) -> int:
        """Number of words that neither the mention nor the explained words account for."""
        covered = set(self.explained) | set(range(mention.start, mention.end))
        return len(self.words) - len(covered)

    def unexplained(self, mention: EntityMention | None) -> set[int]:
        """
        Positions of words that neither the mention nor another name accounts for.

        A name only found through its singular does not account for its words: the
        "Transformerss" of a misspelled title is more likely a typo than a plural, and
        the misspelling search must still get to see it.
        """
        covered = set(self.explained)
        for name in self.names:
            if name.inflected:
                continue
            if mention is None or not mention.overlaps(name.start, name.end):
                covered.update(range(name.start, name.end))
        if mention is not None and not mention.inflected:
            covered.update(range(mention.start, mention.end))
        return set(range(len(self.words))) - covered


@dataclass(frozen=True)
class _Reading:
    """One interpretation of a question: a mention linked to an entity, and a predicate."""

    mention: EntityMention
    relation: RelationMatch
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
    """Detect a superlative, e.g. "earliest", "most recent" or "highest rated"."""
    ordering, _ = find_ordering(words)
    return ordering


def find_ordering(words: list[str]) -> tuple[Ordering | None, set[int]]:
    """The superlative of a question and the positions of the words that express it."""
    text = " ".join(words)
    starts = word_starts(words)
    for pattern, predicate, descending in _VALUE_ORDERINGS:
        found = pattern.search(text)
        if found:
            start, end = word_range(starts, found.start(), found.end())
            return Ordering(predicate, descending, numeric=True), set(range(start, end))
    vocabulary = set(words)
    if not vocabulary & _DATE_CONTEXT:
        return None, set()
    positions = {i for i, word in enumerate(words) if word in _SUPERLATIVES}
    if vocabulary & _ASCENDING:
        return Ordering(PUBLICATION_DATE, descending=False), positions
    if vocabulary & _DESCENDING:
        return Ordering(PUBLICATION_DATE, descending=True), positions
    return None, set()


def negation_positions(words: list[str]) -> set[int]:
    """Positions of negating words, including the "t" of contractions like "didn't"."""
    return {
        i
        for i, word in enumerate(words)
        if word in _NEGATIONS or (word == "t" and i > 0 and words[i - 1].endswith("n"))
    }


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
    4. Pairing of the leftovers. In "Which films by Sofia Coppola star Bill Murray?",
       "star" belongs to the name next to it, so a reading that pairs it with Coppola
       and leaves Bill Murray without a relation phrase is worse than one that takes
       "films by" and leaves "star Bill Murray" together.
    5. The graph: a reading with a matching triple beats one the graph does not confirm.
       In "Who is the composer of The Father?", "father" is part of the title and not the
       relation, because a film has a composer but no father.
    6. Longer mentions first, then the order of the relation rules.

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
        joined = " ".join(words)
        asks_for_films = bool(_ASKS_FOR_FILMS.search(joined))
        count = bool(_COUNT.search(joined))
        negations = negation_positions(words)

        ordering, ordering_words = find_ordering(words)
        found = self.relations.find(words)
        relations = found
        if ordering is not None:
            # The ordering value only sorts the answers; another relation selects them.
            others = [match for match in found if ordering.predicate not in match.predicates]
            if not others and asks_for_films:
                # "Which Wes Anderson movie was released first?": no phrase is left to
                # select the films, so they are the ones the person made.
                spans = [(match.start, match.end) for match in found] or [
                    (min(ordering_words), max(ordering_words) + 1)
                ]
                others = [
                    RelationMatch(MADE_FILM, start, end, implied=True) for start, end in spans
                ]
            relations = others or found
        explained = {i for i, word in enumerate(words) if word in STOPWORDS}
        explained.update(ordering_words, negations)
        explained.update(i for match in found for i in range(match.start, match.end))
        for match in _COUNT.finditer(joined):
            explained.update(range(*word_range(word_starts(words), match.start(), match.end())))

        all_mentions = self.linker.mentions(text, tokens)
        mentions = all_mentions
        if any(mention.quoted for mention in mentions):
            mentions = [mention for mention in mentions if mention.quoted]
        question = _Question(
            words,
            relations,
            frozenset(explained),
            mentions,
            asks_for_films,
            frozenset(negations),
            all_names=all_mentions,
        )

        reading = self._best_reading(mentions, question)
        if relations and self._may_be_misspelled(reading, question):
            unexplained = question.unexplained(reading.mention if reading else None)
            fuzzy = self.linker.fuzzy_mentions(text, tokens, unexplained)
            if reading is not None and reading.in_graph:
                # A correction replaces a confirmed reading when it respells the same
                # name ("Blade Runnner") or accounts for more of the question, as when
                # the exact name is an incidental word ("Made" in "has X made"). It
                # may not trade the name for some other word it resembles.
                main = reading.mention
                left = question.left_over(main)
                fuzzy = [
                    mention
                    for mention in fuzzy
                    if mention.overlaps(main.start, main.end) or question.left_over(mention) < left
                ]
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
            count=count,
            filters=_filters(reading, question),
            asks_for_films=asks_for_films,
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
                # A relation phrase after a negation is a condition on the answers,
                # not the relation asked for, when there is another one.
                negated = any(position < relation.start for position in question.negations)
                names, spare = _leftovers(mention, relation, question)
                key = (
                    relation_words_only + inside_name,
                    not mention.quoted,
                    unexplained,
                    negated,
                    _unpaired(names, spare, question.words),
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
            if relation.implied and self._is_film(entity):
                # Only a person or company "made" films.
                continue
            for predicate in relation.predicates:
                target = self._target_in_graph(entity, predicate, asks_for_films)
                if target is not None:
                    return _Reading(mention, relation, entity, predicate, target, in_graph=True)
        entity = mention.candidates[0]
        films_wanted = asks_for_films and not self._is_film(entity)
        target = Target.HEAD if films_wanted else Target.TAIL
        return _Reading(mention, relation, entity, relation.predicates[0], target, in_graph=False)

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


def _leftovers(
    mention: EntityMention, relation: RelationMatch, question: _Question
) -> tuple[list[EntityMention], list[RelationMatch]]:
    """
    The further names and relation phrases of the question that a reading leaves over.

    An unquoted name made only of words the question already accounts for, such as
    the film "Star!" in "star Bill Murray", is read as those words, not as a name.
    Where names overlap, the longest one is the name meant.
    """
    names = [
        other
        for other in question.all_names
        if not other.fuzzy
        and not other.overlaps(mention.start, mention.end)
        and not other.overlaps(relation.start, relation.end)
        and (other.quoted or not question.explained.issuperset(range(other.start, other.end)))
    ]
    chosen: list[EntityMention] = []
    for other in sorted(names, key=lambda m: (m.start - m.end, m.start)):
        if not any(other.overlaps(taken.start, taken.end) for taken in chosen):
            chosen.append(other)
    chosen.sort(key=lambda m: m.start)

    spare = [
        match
        for match in question.relations
        if match is not relation
        and not _overlap(match, relation.start, relation.end)
        and not _overlap(match, mention.start, mention.end)
        and not any(_overlap(match, other.start, other.end) for other in chosen)
    ]
    return chosen, spare


def _unpaired(names: list[EntityMention], spare: list[RelationMatch], words: list[str]) -> int:
    """
    Leftover names with no leftover relation phrase next to them.

    Counted over the names rather than the phrases, since a relation is often said
    twice ("composed the music for") without any name belonging to the repetition.
    """
    return sum(1 for name in names if not any(_adjacent(match, name, words) for match in spare))


def _adjacent(match: RelationMatch, name: EntityMention, words: list[str]) -> bool:
    """Whether only stopwords stand between the relation phrase and the name."""
    if match.end <= name.start:
        between = range(match.end, name.start)
    elif name.end <= match.start:
        between = range(name.end, match.start)
    else:
        return False
    return all(words[i] in STOPWORDS for i in between)


def _filters(reading: _Reading, question: _Question) -> tuple[Filter, ...]:
    """
    Conditions on the answers from the parts of the question the reading leaves over.

    Every further exact name becomes a filter, with the relation phrase just before it
    if there is one ("starring Bill Murray"), and negated if a negating word precedes
    it. A leftover relation phrase after a negation becomes a filter on its own ("did
    not win an award"). Whether a filter really belongs to the question is decided
    when it is applied: one that touches none of the answers is ignored.
    """
    names, spare = _leftovers(reading.mention, reading.relation, question)
    filters = []
    for mention in names:
        predicates: tuple[URIRef, ...] = ()
        preceding = [match for match in spare if match.end <= mention.start]
        if preceding:
            match = max(preceding, key=lambda m: m.end)
            predicates = match.predicates
            spare.remove(match)
        negated = any(position < mention.start for position in question.negations)
        filters.append(Filter(predicates, mention.candidates, negated))
    for match in spare:
        if any(position < match.start for position in question.negations):
            filters.append(Filter(match.predicates, (), negated=True))
    # "win an award" matches the award relation twice; one filter is enough.
    return tuple(dict.fromkeys(filters))


def _overlap(match: RelationMatch, start: int, end: int) -> bool:
    return match.start < end and start < match.end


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
