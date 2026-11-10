import itertools
from concurrent.futures import ThreadPoolExecutor

import pytest
from rdflib import RDFS, Literal, URIRef

from atai_agent.handlers.sparql import (
    NO_RESULTS_ANSWER,
    PARSE_ERROR_ANSWER,
    PARTIAL_RESULTS_NOTE,
    REMOTE_DATA_ANSWER,
    TIMEOUT_ANSWER,
    UNSUPPORTED_FORM_ANSWER,
    SparqlHandler,
    extract_query,
    looks_like_sparql,
)
from atai_agent.kg.graph import KnowledgeGraph, QueryTimeout, time_limit

PREFIXES = """
PREFIX ddis: <http://ddis.ch/atai/>
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""
CAST_QUERY = (
    PREFIXES
    + """
SELECT ?label ?item WHERE {
    ?movie rdfs:label "Alpha Film" .
    ?movie wdt:P161 ?item .
    ?item rdfs:label ?label .
}
"""
)
CAST_ANSWER = ["Ada Actor (Q10)", "Bo Actor (Q11)"]


@pytest.fixture
def handler(small_graph) -> SparqlHandler:
    return SparqlHandler(small_graph)


def answer_lines(handler: SparqlHandler, query: str) -> list[str]:
    return sorted(handler.answer(query).splitlines())


def test_label_and_item_are_rendered_as_label_with_id(handler):
    assert answer_lines(handler, CAST_QUERY) == CAST_ANSWER


def test_label_and_item_format_does_not_depend_on_column_order(handler):
    query = CAST_QUERY.replace("SELECT ?label ?item", "SELECT ?item ?label")
    assert answer_lines(handler, query) == CAST_ANSWER


def test_count_is_rendered_as_plain_number(handler):
    query = PREFIXES + "SELECT (COUNT(DISTINCT ?m) AS ?count) WHERE { ?m wdt:P31 wd:Q11424 . }"
    assert handler.answer(query) == "2"


@pytest.mark.parametrize(
    ("movie", "expected"),
    [("Alpha Film", "2016-11-10"), ("Beta Film", "1999-12-08T00:00:00")],
)
def test_dates_are_rendered_as_stored(handler, movie, expected):
    query = PREFIXES + f'SELECT ?v WHERE {{ ?m rdfs:label "{movie}" . ?m wdt:P577 ?v . }}'
    assert handler.answer(query) == expected


def test_language_tagged_literals_are_rendered_without_the_tag(handler):
    query = PREFIXES + 'SELECT ?v WHERE { ?m rdfs:label "Alpha Film" . ?m ddis:tag ?v . }'
    assert answer_lines(handler, query) == ["dark", "funny"]


def test_single_entity_is_rendered_as_id_and_other_iris_in_full(handler):
    entity = PREFIXES + 'SELECT ?m WHERE { ?m rdfs:label "Alpha Film" . }'
    assert handler.answer(entity) == "Q1"
    prop = PREFIXES + "SELECT DISTINCT ?p WHERE { wd:Q10 ?p ?o . }"
    assert handler.answer(prop) == "http://www.w3.org/2000/01/rdf-schema#label"


def test_other_rows_are_rendered_comma_separated(handler):
    query = PREFIXES + "SELECT ?label ?date ?m WHERE { ?m rdfs:label ?label ; wdt:P577 ?date . }"
    assert answer_lines(handler, query) == [
        "Alpha Film, 2016-11-10, Q1",
        "Beta Film, 1999-12-08T00:00:00, Q2",
    ]


def test_unbound_optional_values_are_left_out(handler):
    query = (
        PREFIXES
        + "SELECT ?label ?tag WHERE { wd:Q2 rdfs:label ?label . OPTIONAL { wd:Q2 ddis:tag ?tag } }"
    )
    assert handler.answer(query) == "Beta Film"


def test_ask_is_answered_with_yes_or_no(handler):
    assert handler.answer(PREFIXES + "ASK { wd:Q1 wdt:P161 wd:Q10 . }") == "Yes"
    assert handler.answer(PREFIXES + "ASK { wd:Q2 wdt:P161 wd:Q11 . }") == "No"


def test_empty_result_gets_a_polite_answer(handler):
    query = PREFIXES + 'SELECT ?m WHERE { ?m rdfs:label "No Such Film" . }'
    assert handler.answer(query) == NO_RESULTS_ANSWER


def test_query_without_prefix_declarations_uses_the_course_prefixes(handler):
    assert (
        handler.answer('SELECT ?m WHERE { ?m rdfs:label "Alpha Film" ; wdt:P31 wd:Q11424 . }')
        == "Q1"
    )


def test_surrounding_whitespace_is_ignored(handler):
    assert answer_lines(handler, f"\n\n   {CAST_QUERY}  \n") == CAST_ANSWER


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ?s WHERE { ?s ?p }",
        "SELECT ?s WHERE { ?s ?p ?o",
        "SELECT WHERE { }",
        "SELECT ?s WHERE { ?s unknown:prefix ?o }",
    ],
)
def test_invalid_query_gets_an_explanation_instead_of_an_error(handler, query):
    reply = handler.answer(query)
    assert reply.startswith("I could not")


def test_update_statements_are_rejected_and_leave_the_graph_unchanged(handler, small_graph):
    size = len(small_graph)
    for statement in (
        'INSERT DATA { <http://example.org/a> <http://example.org/b> "c" }',
        "DELETE WHERE { ?s ?p ?o }",
    ):
        assert handler.answer(statement).startswith("I could not parse")
    assert len(small_graph) == size


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ?s WHERE { SERVICE <http://example.org/sparql> { ?s ?p ?o } }",
        "SELECT ?s WHERE { ?s ?p ?o . OPTIONAL { SERVICE <http://example.org/s> { ?s ?p ?o } } }",
        "SELECT ?s FROM <http://example.org/graph.nt> WHERE { ?s ?p ?o }",
    ],
)
def test_queries_reaching_outside_the_graph_are_refused(handler, monkeypatch, query):
    def no_network(*args, **kwargs):
        raise AssertionError("the query must not be evaluated")

    monkeypatch.setattr("rdflib.plugins.sparql.evaluate.urlopen", no_network)
    assert handler.answer(query) == REMOTE_DATA_ANSWER


def test_service_inside_a_string_is_not_mistaken_for_a_service_clause(handler):
    query = PREFIXES + 'SELECT ?m WHERE { ?m rdfs:label "Secret SERVICE { }" . }'
    assert handler.answer(query) == NO_RESULTS_ANSWER


@pytest.mark.parametrize(
    "query",
    ["CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }", "DESCRIBE ?s WHERE { ?s ?p ?o }"],
)
def test_graph_building_query_forms_are_declined(handler, query):
    assert handler.answer(query) == UNSUPPORTED_FORM_ANSWER


def test_long_results_are_cut_at_the_row_limit(small_graph):
    handler = SparqlHandler(small_graph, max_rows=3)
    lines = handler.answer("SELECT ?s ?p ?o WHERE { ?s ?p ?o }").splitlines()
    assert len(lines) == 4
    assert lines[-1] == "Only the first 3 results are shown."


def test_result_at_exactly_the_row_limit_has_no_note(small_graph):
    handler = SparqlHandler(small_graph, max_rows=2)
    assert answer_lines(handler, CAST_QUERY) == CAST_ANSWER


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ?s ?p ?o WHERE { ?s ?p ?o }",
        "SELECT (COUNT(*) AS ?c) WHERE { ?a ?p ?b . ?c ?q ?d }",
        "ASK { ?s ?p ?o }",
    ],
)
def test_query_past_its_time_limit_is_stopped(small_graph, query):
    handler = SparqlHandler(small_graph, time_limit_seconds=-1)
    assert handler.answer(query) == TIMEOUT_ANSWER


def test_rows_found_before_the_time_limit_are_returned_with_a_note(small_graph, monkeypatch):
    # A clock that advances one second per reading lets the query run out of time
    # between two rows, however fast the machine is: the first row takes three lookups.
    ticks = itertools.count()
    monkeypatch.setattr("atai_agent.kg.graph._clock", lambda: next(ticks))
    handler = SparqlHandler(small_graph, time_limit_seconds=3.5)
    lines = handler.answer(CAST_QUERY).splitlines()
    assert len(lines) == 2
    assert lines[0] in CAST_ANSWER
    assert lines[1] == PARTIAL_RESULTS_NOTE


def test_time_limit_ends_with_the_query(small_graph, handler):
    assert SparqlHandler(small_graph, time_limit_seconds=-1).answer(CAST_QUERY) == TIMEOUT_ANSWER
    assert answer_lines(handler, CAST_QUERY) == CAST_ANSWER
    assert len(list(small_graph.triples((None, None, None)))) == len(small_graph)


def test_time_limit_is_checked_within_a_long_lookup(monkeypatch):
    graph = KnowledgeGraph()
    for number in range(1000):
        graph.add((URIRef(f"http://example.org/{number}"), RDFS.label, Literal(str(number))))
    # Readings: start of the limit, start of the lookup, then the checks during it.
    readings = iter([0, 0, 0, 100])
    monkeypatch.setattr("atai_agent.kg.graph._clock", lambda: next(readings))
    seen = 0
    with pytest.raises(QueryTimeout), time_limit(10):
        for _ in graph.triples((None, None, None)):
            seen += 1
    assert 0 < seen < len(graph)


def test_concurrent_queries_get_correct_answers(handler):
    count_query = PREFIXES + "SELECT (COUNT(?m) AS ?c) WHERE { ?m wdt:P31 wd:Q11424 . }"
    queries = [CAST_QUERY, count_query, "SELECT ?s WHERE { ?s ?p }"] * 100
    with ThreadPoolExecutor(max_workers=8) as executor:
        replies = list(executor.map(handler.answer, queries))
    for query, reply in zip(queries, replies, strict=True):
        if query == CAST_QUERY:
            assert sorted(reply.splitlines()) == CAST_ANSWER
        elif query == count_query:
            assert reply == "2"
        else:
            assert reply.startswith("I could not parse")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (CAST_QUERY, True),
        ("select ?s where { ?s ?p ?o }", True),
        ("ASK { ?s ?p ?o }", True),
        ("SELECT ?s WHERE { ?s ?p", True),
        ("INSERT DATA { <a> <b> <c> }", True),
        ("hello", False),
        ("", False),
        ("Describe the movie Inception", False),
        ("Can you select a good movie for me?", False),
        ("Who directed Arrival?", False),
    ],
)
def test_looks_like_sparql(message, expected):
    assert looks_like_sparql(message) is expected


# The course writes its sample queries with a comment line and quote marks around them.
COURSE_STYLE = (
    f"# Who are the cast members of the movie 'Alpha Film'?\n\n'''\n{CAST_QUERY}\n    ''' "
)


@pytest.mark.parametrize(
    "message",
    [
        COURSE_STYLE,
        # The chat turns pasted text into a single line.
        " ".join(COURSE_STYLE.splitlines()),
        f"```sparql\n{CAST_QUERY}\n```",
        # Copied from the course page, which closes the query with typographic quotes.
        f"# When was it released?\n\n'''\n{CAST_QUERY}\n\u2018\u2019\u2019 ",
        f"Could you run this query for me? {CAST_QUERY}",
        # A word such as "select" before the query must not be taken as its start.
        f"# Which actors would you select? ''' {' '.join(CAST_QUERY.splitlines())} '''",
    ],
    ids=[
        "course-style",
        "flattened",
        "code-fence",
        "typographic-quotes",
        "sentence-before",
        "select-in-comment",
    ],
)
def test_query_is_found_inside_surrounding_text(handler, message):
    assert answer_lines(handler, message) == CAST_ANSWER


def test_query_without_prologue_is_found_after_a_comment(handler):
    message = '# films: SELECT ?m WHERE { ?m rdfs:label "Alpha Film" . }'
    assert handler.answer(message) == "Q1"


def test_plain_query_is_left_unchanged():
    assert extract_query(CAST_QUERY) == CAST_QUERY.strip()


def test_parse_error_explains_what_to_send(handler):
    assert handler.answer("SELECT ?s WHERE { ?s ?p }") == PARSE_ERROR_ANSWER


def test_a_label_with_a_language_tag_is_also_tried_without_it(handler):
    # The graph's labels have no language tag.
    query = (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        'SELECT ?m WHERE { ?m rdfs:label "Alpha Film"@en . }'
    )
    assert handler.answer(query) == "Q1"


def test_a_query_without_results_and_without_tags_says_so(handler):
    query = (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        'SELECT ?m WHERE { ?m rdfs:label "No Such Film" . }'
    )
    assert handler.answer(query) == "The query returned no results."
