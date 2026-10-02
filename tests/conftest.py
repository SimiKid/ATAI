import pytest

from atai_agent.kg.graph import KnowledgeGraph

SMALL_GRAPH_TURTLE = """
@prefix ddis: <http://ddis.ch/atai/> .
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

wd:Q1 rdfs:label "Alpha Film" ;
    wdt:P31 wd:Q11424 ;
    wdt:P161 wd:Q10, wd:Q11 ;
    wdt:P577 "2016-11-10"^^xsd:date ;
    ddis:tag "funny"@en, "dark"@en .

wd:Q2 rdfs:label "Beta Film" ;
    wdt:P31 wd:Q11424 ;
    wdt:P161 wd:Q10 ;
    wdt:P577 "1999-12-08T00:00:00"^^xsd:dateTime .

wd:Q10 rdfs:label "Ada Actor" .
wd:Q11 rdfs:label "Bo Actor" .
"""


@pytest.fixture(scope="session")
def small_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.parse(data=SMALL_GRAPH_TURTLE, format="turtle")
    return graph
