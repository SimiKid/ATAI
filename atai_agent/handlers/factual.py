"""Factual answers: a parsed question becomes a SPARQL query on the knowledge graph."""

import logging

from rdflib import XSD, Literal, URIRef
from rdflib.plugins.sparql import prepareQuery
from rdflib.query import Result

from atai_agent.kg.graph import KnowledgeGraph, QueryTimeout, time_limit
from atai_agent.kg.labels import INSTANCE_OF, LabelIndex
from atai_agent.nlu.question import Filter, Ordering, ParsedQuestion, Target

logger = logging.getLogger(__name__)

TIME_LIMIT_SECONDS = 10.0
MAX_ANSWERS = 100

ANSWER_TEMPLATE = "The factual answer is: {}"
NO_ANSWER_TEMPLATE = "I could not find the {relation} of {entity} in my knowledge graph."
NO_HEAD_ANSWER_TEMPLATE = (
    "I could not find anything with {entity} as {relation} in my knowledge graph."
)
NONE_LEFT_TEMPLATE = (
    "None of the {count} I found for {entity} ({relation}) match the rest of your question."
)
TIMEOUT_ANSWER = "Looking this up took too long, sorry. Could you ask a more specific question?"

# One query per shape of single-hop question. ?entity and ?predicate are bound to the
# parsed entity and predicate when the query runs.
TAIL_QUERY = "SELECT DISTINCT ?answer WHERE { ?entity ?predicate ?answer . }"
HEAD_QUERY = "SELECT DISTINCT ?answer WHERE { ?answer ?predicate ?entity . }"


class FactualHandler:
    """
    Answers a parsed question with a SPARQL query and lists every answer found.

    The queries are parsed once; each question only binds its entity and predicate,
    so a message can never change the structure of the query. Filters and
    superlatives are applied to the answers in Python afterwards.
    """

    def __init__(
        self,
        graph: KnowledgeGraph,
        labels: LabelIndex,
        time_limit_seconds: float = TIME_LIMIT_SECONDS,
    ) -> None:
        self.graph = graph
        self.labels = labels
        self.time_limit_seconds = time_limit_seconds
        self.film_classes = labels.film_classes
        self._queries = {
            Target.TAIL: prepareQuery(TAIL_QUERY),
            Target.HEAD: prepareQuery(HEAD_QUERY),
        }

    def answer(self, question: ParsedQuestion) -> str:
        try:
            with time_limit(self.time_limit_seconds):
                terms = self.lookup(question)
        except QueryTimeout:
            logger.warning("Factual query stopped after %.0fs.", self.time_limit_seconds)
            return TIMEOUT_ANSWER
        if question.count:
            return ANSWER_TEMPLATE.format(len(terms))
        if not terms:
            return self._no_answer(question)
        return ANSWER_TEMPLATE.format(join_answers(self._render_all(terms)))

    def _no_answer(self, question: ParsedQuestion) -> str:
        entity = self.labels.label(question.entity) or question.mention
        relation = self.labels.label(question.predicate) or question.predicate.rsplit("/", 1)[-1]
        if question.filters:
            # The filters may have removed every answer the graph has.
            unfiltered = len(self._candidates(question))
            if unfiltered:
                return NONE_LEFT_TEMPLATE.format(count=unfiltered, entity=entity, relation=relation)
        if question.target is Target.HEAD:
            return NO_HEAD_ANSWER_TEMPLATE.format(entity=entity, relation=relation)
        return NO_ANSWER_TEMPLATE.format(entity=entity, relation=relation)

    def lookup(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """Graph terms that answer the question: entities or literal values."""
        terms = self._candidates(question)
        for condition in question.filters:
            terms = self._apply(condition, terms)
        ordering = question.ordering
        if ordering is not None and ordering.predicate != question.predicate:
            terms = self._best_by(ordering, terms)
        return terms

    def _candidates(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """
        All answers of the triple pattern, before filters and ordering.

        A question for movies is not answered with a trilogy or a series the person
        is also credited for, as long as it has at least one film to answer with.
        """
        bindings = {"entity": question.entity, "predicate": question.predicate}
        rows = self.graph.query(self._queries[question.target], initBindings=bindings)
        terms = _first_column(rows)
        if _wants_films(question):
            films = [term for term in terms if self.is_film(term)]
            if films:
                return films
        return terms

    def is_film(self, term: URIRef | Literal) -> bool:
        """Whether the term is an instance of film or of one of its subclasses."""
        return isinstance(term, URIRef) and any(
            kind in self.film_classes for kind in self.graph.objects(term, INSTANCE_OF)
        )

    def _apply(self, condition: Filter, terms: list[URIRef | Literal]) -> list[URIRef | Literal]:
        """
        Keep the answers linked as the filter says, or the others when it is negated.

        A filter that touches none of the answers is ignored: it either comes from a
        name the question mentions for another reason, or it would not change a
        negated answer anyway.
        """
        candidates = condition.candidates or (None,)
        for candidate in candidates:
            linked = {term for term in terms if self._linked(term, condition.predicates, candidate)}
            if linked:
                return [term for term in terms if (term in linked) != condition.negated]
        return terms

    def _linked(
        self, term: URIRef | Literal, predicates: tuple[URIRef, ...], entity: URIRef | None
    ) -> bool:
        if not isinstance(term, URIRef):
            return False
        if entity is None:
            return any(
                _exists(self.graph.objects(term, p)) or _exists(self.graph.subjects(p, term))
                for p in predicates
            )
        if not predicates:
            return _exists(self.graph.predicates(term, entity)) or _exists(
                self.graph.predicates(entity, term)
            )
        return any(
            (term, p, entity) in self.graph or (entity, p, term) in self.graph for p in predicates
        )

    def _best_by(self, ordering: Ordering, terms: list[URIRef | Literal]) -> list[URIRef | Literal]:
        """
        The answers with the smallest or largest value of the ordering predicate.

        Every answer that reaches the best value is kept: most release dates in the
        graph only give the year, so ties are common. Answers without a value to
        order by are all returned, as nothing distinguishes them.
        """
        keyed = []
        for term in terms:
            if not isinstance(term, URIRef):
                continue
            found = self.graph.objects(term, ordering.predicate)
            values = [_order_key(value, ordering.numeric) for value in found]
            values = [value for value in values if value is not None]
            if values:
                keyed.append((max(values) if ordering.descending else min(values), term))
        if not keyed:
            return terms
        best = max(key for key, _ in keyed) if ordering.descending else min(key for key, _ in keyed)
        return [term for key, term in keyed if key == best]

    def render(self, term: URIRef | Literal) -> str:
        """Entities by their label (or id when unlabelled), literals by their value."""
        if isinstance(term, Literal):
            return render_literal(term)
        return self.labels.label(term) or term.rsplit("/", 1)[-1]

    def _render_all(self, terms: list[URIRef | Literal]) -> list[str]:
        names = sorted({self.render(term) for term in terms}, key=str.casefold)
        if len(names) > MAX_ANSWERS:
            hidden = len(names) - MAX_ANSWERS
            names = names[:MAX_ANSWERS] + [f"{hidden} more"]
        return names


def render_literal(literal: Literal) -> str:
    """Dates as YYYY-MM-DD and whole numbers without a decimal part, as in the course answers."""
    if literal.datatype in (XSD.date, XSD.dateTime):
        return str(literal)[:10]
    if literal.datatype in (XSD.float, XSD.double, XSD.decimal):
        try:
            number = float(str(literal))
        except ValueError:
            return str(literal)
        if number.is_integer():
            return str(int(number))
    return str(literal)


def join_answers(names: list[str]) -> str:
    """Join answers as "A and B" or "A, B, and C", the format of the course examples."""
    if len(names) <= 2:
        return " and ".join(names)
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _wants_films(question: ParsedQuestion) -> bool:
    """Whether the answers, being the subjects of the triples, are meant to be films."""
    return question.asks_for_films and question.target is Target.HEAD


def _order_key(value, numeric: bool) -> float | str | None:
    """Numbers compare as numbers; dates by their day, so a date and a dateTime can tie."""
    if not numeric:
        return render_literal(value) if isinstance(value, Literal) else str(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def _exists(iterator) -> bool:
    return next(iter(iterator), None) is not None


def _first_column(rows: Result) -> list[URIRef | Literal]:
    return [row[0] for row in rows if row[0] is not None]
