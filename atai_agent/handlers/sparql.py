"""Answers messages that consist of a raw SPARQL query."""

import logging
import re
import threading
from collections.abc import Iterable, Mapping

from pyparsing import ParseException
from rdflib import Literal, URIRef
from rdflib.plugins.sparql import prepareQuery

from atai_agent.kg.graph import ENTITY_NAMESPACE, PREFIXES, KnowledgeGraph, QueryTimeout, time_limit

logger = logging.getLogger(__name__)

MAX_ROWS = 100
TIME_LIMIT_SECONDS = 30.0

NO_RESULTS_ANSWER = "The query returned no results."
# A string literal with a language tag: "Inception"@en.
_LANGUAGE_TAG = re.compile(r'("(?:[^"\\]|\\.)*")@[A-Za-z]+(?:-[A-Za-z0-9]+)*')
PARSE_ERROR_ANSWER = (
    "I could not parse this as a SPARQL query. Please check the syntax and send only "
    "the query itself, starting with PREFIX or SELECT. I can answer SELECT and ASK queries."
)
TIMEOUT_ANSWER = (
    "This query took too long to evaluate, so I stopped it. Could you make it more specific?"
)
PARTIAL_RESULTS_NOTE = "The query took too long, so the results above may be incomplete."
EVALUATION_ERROR_ANSWER = (
    "I could not evaluate this SPARQL query. Could you check it and send it again?"
)
REMOTE_DATA_ANSWER = (
    "I only answer from my own knowledge graph, so I cannot run queries with a "
    "SERVICE or FROM clause."
)
UNSUPPORTED_FORM_ANSWER = (
    "I can answer SELECT and ASK queries, but not CONSTRUCT or DESCRIBE queries."
)

_QUERY_KEYWORD = re.compile(r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE|INSERT|DELETE)\b", re.IGNORECASE)

# Start of a query: a prologue declaration, or else a query form followed by what can
# only follow it in a query. The prologue is preferred, because a sentence before the
# query can contain a word such as "select".
_PROLOGUE_START = re.compile(r"\b(?:PREFIX\s+[A-Za-z_][\w.-]*:|PREFIX\s+:|BASE\s*<)", re.IGNORECASE)
_FORM_START = re.compile(
    r"\b(?:SELECT|ASK|CONSTRUCT|DESCRIBE)\b(?=\s*[?$*({]|\s+(?:DISTINCT|REDUCED|WHERE|FROM)\b)",
    re.IGNORECASE,
)
# Quote marks and code fences that follow a pasted query, including the typographic
# quotes produced by copying from a web page or PDF. A query never ends with a quote
# character, so stripping them is safe.
_TRAILING_MARKS = re.compile(r"[\s'\"`\u2018\u2019\u201c\u201d]+$")

# Algebra nodes that make the query engine fetch data from outside the local graph.
_REMOTE_DATA_NODES = {"ServiceGraphPattern", "DatasetClause"}

# The SPARQL parser is built on a shared pyparsing grammar, which is not guaranteed to
# be safe for concurrent use. Parsing takes milliseconds; evaluation runs unlocked.
_PARSE_LOCK = threading.Lock()


def looks_like_sparql(message: str) -> bool:
    """Distinguish a SPARQL query from a natural-language message.

    A query has a query keyword followed by a brace block. Requiring the brace
    excludes questions such as "Describe the movie Inception".
    """
    match = _QUERY_KEYWORD.search(message)
    return match is not None and "{" in message[match.end() :]


def extract_query(message: str) -> str:
    """Return the query contained in a message.

    Text before the query (a comment line, a sentence, an opening code fence) and
    quote marks or code fences after it are dropped. This matters because the chat
    turns pasted text into a single line, where a leading "# comment" would otherwise
    comment out the whole query.
    """
    match = _PROLOGUE_START.search(message) or _FORM_START.search(message)
    query = message[match.start() :] if match else message
    return _TRAILING_MARKS.sub("", query).strip()


class SparqlHandler:
    """Evaluates read-only SPARQL queries on the knowledge graph and renders the result.

    The graph is only read, so one handler serves all chatrooms concurrently. Each
    query is stopped at the row limit or the time limit, whichever comes first.
    """

    def __init__(
        self,
        graph: KnowledgeGraph,
        max_rows: int = MAX_ROWS,
        time_limit_seconds: float = TIME_LIMIT_SECONDS,
    ) -> None:
        self.graph = graph
        self.max_rows = max_rows
        self.time_limit_seconds = time_limit_seconds

    def answer(self, message: str) -> str:
        text = extract_query(message)
        answer = self._answer(text)
        untagged = _LANGUAGE_TAG.sub(r"\1", text)
        if answer == NO_RESULTS_ANSWER and untagged != text:
            # The graph's labels have no language tag, so "Inception"@en matches nothing.
            logger.info("No results; trying the query again without language tags.")
            return self._answer(untagged)
        return answer

    def _answer(self, text: str) -> str:
        try:
            with _PARSE_LOCK:
                # Only read queries parse here; update statements are a separate grammar.
                query = prepareQuery(text, initNs=PREFIXES)
        except ParseException as error:
            logger.info("SPARQL syntax error: %s", error)
            return PARSE_ERROR_ANSWER
        except Exception as error:
            # Raised while translating a parsed query, e.g. for an undeclared prefix.
            logger.info("SPARQL query rejected: %s", error)
            return f"I could not understand this SPARQL query: {str(error)[:200]}"

        if _node_names(query.algebra) & _REMOTE_DATA_NODES:
            return REMOTE_DATA_ANSWER
        if query.algebra.name not in ("SelectQuery", "AskQuery"):
            # CONSTRUCT and DESCRIBE build their whole result graph before returning,
            # which a single message could use to copy the entire knowledge graph.
            return UNSUPPORTED_FORM_ANSWER

        try:
            # Rows are computed while they are read, so rendering is under the limit too.
            with time_limit(self.time_limit_seconds):
                result = self.graph.query(query)
                if result.type == "ASK":
                    return "Yes" if result.askAnswer else "No"
                return self._render_rows(result)
        except QueryTimeout:
            logger.warning("SPARQL query stopped after %.0fs.", self.time_limit_seconds)
            return TIMEOUT_ANSWER
        except Exception:
            logger.exception("SPARQL evaluation failed.")
            return EVALUATION_ERROR_ANSWER

    def _render_rows(self, rows: Iterable) -> str:
        """Render SELECT rows one per line.

        Rows are produced lazily, so stopping at the row limit also stops the evaluation
        of the query. Rows found before the time limit are still returned.
        """
        lines: list[str] = []
        note = None
        try:
            for row in rows:
                if len(lines) == self.max_rows:
                    note = f"Only the first {self.max_rows} results are shown."
                    break
                line = _render_row(row)
                if line:
                    lines.append(line)
        except QueryTimeout:
            if not lines:
                raise
            logger.warning("SPARQL query stopped after %.0fs.", self.time_limit_seconds)
            note = PARTIAL_RESULTS_NOTE
        if not lines:
            return NO_RESULTS_ANSWER
        if note:
            lines.append(note)
        return "\n".join(lines)


def _render_row(row: Iterable) -> str:
    values = [value for value in row if value is not None]
    if len(values) == 2:
        labels = [value for value in values if isinstance(value, Literal)]
        entities = [value for value in values if _is_entity(value)]
        if len(labels) == 1 and len(entities) == 1:
            return f"{labels[0]} ({_render_term(entities[0])})"
    return ", ".join(_render_term(value) for value in values)


def _render_term(term) -> str:
    """Entities are shown by their id, literals by their plain value, other IRIs in full."""
    if _is_entity(term):
        return term[len(ENTITY_NAMESPACE) :]
    return str(term)


def _is_entity(term) -> bool:
    return isinstance(term, URIRef) and term.startswith(ENTITY_NAMESPACE)


def _node_names(node, found: set[str] | None = None) -> set[str]:
    """Collect the names of all nodes in a query algebra tree."""
    if found is None:
        found = set()
    if isinstance(node, Mapping):
        name = getattr(node, "name", None)
        if name:
            found.add(name)
        for child in node.values():
            _node_names(child, found)
    elif isinstance(node, list | tuple | set):
        for child in node:
            _node_names(child, found)
    return found
