"""Factual answers: a parsed question becomes a SPARQL query on the knowledge graph."""

import logging

from rdflib import XSD, Literal, URIRef
from rdflib.plugins.sparql import prepareQuery
from rdflib.query import Result

from atai_agent.kg.graph import KnowledgeGraph, QueryTimeout, time_limit
from atai_agent.kg.labels import LabelIndex
from atai_agent.nlu.question import ParsedQuestion, Target

logger = logging.getLogger(__name__)

TIME_LIMIT_SECONDS = 10.0
MAX_ANSWERS = 100

ANSWER_TEMPLATE = "The factual answer is: {}"
NO_ANSWER_TEMPLATE = "I could not find the {relation} of {entity} in my knowledge graph."
NO_HEAD_ANSWER_TEMPLATE = (
    "I could not find anything with {entity} as {relation} in my knowledge graph."
)
TIMEOUT_ANSWER = "Looking this up took too long, sorry. Could you ask a more specific question?"

# One query per shape of single-hop question. ?entity and ?predicate are bound to the
# parsed entity and predicate when the query runs.
TAIL_QUERY = "SELECT DISTINCT ?answer WHERE { ?entity ?predicate ?answer . }"
HEAD_QUERY = "SELECT DISTINCT ?answer WHERE { ?answer ?predicate ?entity . }"

# Superlatives keep the answer with the smallest or largest ?value of the ordering
# predicate. Values are compared as strings, which orders ISO dates correctly even
# when date and dateTime values are mixed, as they are in the graph.
_ORDERED_QUERY = """
SELECT ?answer ({aggregate}(STR(?value)) AS ?key) WHERE {{
    {pattern}
    ?answer ?order ?value .
}}
GROUP BY ?answer
ORDER BY {direction}(?key)
LIMIT 1
"""
_PATTERNS = {
    Target.TAIL: "?entity ?predicate ?answer .",
    Target.HEAD: "?answer ?predicate ?entity .",
}


class FactualHandler:
    """
    Answers a parsed question with a SPARQL query and lists every answer found.

    The queries are parsed once; each question only binds its entity and predicate,
    so a message can never change the structure of the query.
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
        self._queries = {
            Target.TAIL: prepareQuery(TAIL_QUERY),
            Target.HEAD: prepareQuery(HEAD_QUERY),
        }
        self._ordered_queries = {
            (target, descending): prepareQuery(
                _ORDERED_QUERY.format(
                    aggregate="MAX" if descending else "MIN",
                    pattern=pattern,
                    direction="DESC" if descending else "ASC",
                )
            )
            for target, pattern in _PATTERNS.items()
            for descending in (False, True)
        }

    def answer(self, question: ParsedQuestion) -> str:
        try:
            with time_limit(self.time_limit_seconds):
                terms = self.lookup(question)
        except QueryTimeout:
            logger.warning("Factual query stopped after %.0fs.", self.time_limit_seconds)
            return TIMEOUT_ANSWER
        if not terms:
            return self._no_answer(question)
        return ANSWER_TEMPLATE.format(join_answers(self._render_all(terms)))

    def lookup(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """Graph terms that answer the question: entities or literal values."""
        bindings = {"entity": question.entity, "predicate": question.predicate}
        ordering = question.ordering
        if ordering is not None and ordering.predicate != question.predicate:
            query = self._ordered_queries[(question.target, ordering.descending)]
            rows = self.graph.query(query, initBindings={**bindings, "order": ordering.predicate})
            terms = _first_column(rows)
            # Answers without a value to order by fall back to the plain query.
            if terms:
                return terms
        rows = self.graph.query(self._queries[question.target], initBindings=bindings)
        return _first_column(rows)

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

    def _no_answer(self, question: ParsedQuestion) -> str:
        entity = self.labels.label(question.entity) or question.mention
        relation = self.labels.label(question.predicate) or question.predicate.rsplit("/", 1)[-1]
        if question.target is Target.HEAD:
            return NO_HEAD_ANSWER_TEMPLATE.format(entity=entity, relation=relation)
        return NO_ANSWER_TEMPLATE.format(entity=entity, relation=relation)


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


def _first_column(rows: Result) -> list[URIRef | Literal]:
    return [row[0] for row in rows if row[0] is not None]
