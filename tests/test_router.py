import pytest

from atai_agent.kg.graph import load_graph
from atai_agent.router import UNSUPPORTED_ANSWER, Router


def test_sparql_query_is_answered_from_the_graph(small_graph):
    router = Router(small_graph)
    query = (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        'SELECT ?m WHERE { ?m rdfs:label "Alpha Film" . }'
    )
    assert router.answer(query) == "Q1"


@pytest.mark.parametrize("message", ["hello", "", "   ", "Who directed Arrival?"])
def test_other_messages_get_a_polite_answer(small_graph, message):
    assert Router(small_graph).answer(message) == UNSUPPORTED_ANSWER


def test_load_graph_reads_an_n_triples_file(tmp_path):
    path = tmp_path / "graph.nt"
    path.write_text(
        '<http://www.wikidata.org/entity/Q1> <http://ddis.ch/atai/tag> "funny" .\n',
        encoding="utf-8",
    )
    assert len(load_graph(path)) == 1


def test_load_graph_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="ATAI_GRAPH_PATH"):
        load_graph(tmp_path / "missing.nt")
