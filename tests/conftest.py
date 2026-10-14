import pytest

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.router import Router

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


# Entities and relations of the course sample questions, plus look-alikes that make
# entity linking ambiguous: a second "The Father", the family relation "father", the
# occupation "composer", the city "Manchester", the franchise "Star Wars", the film
# "The Director", the episode "A New Hope", and "Blade" next to "Blade Runner".
QA_GRAPH_TURTLE = """
@prefix ddis: <http://ddis.ch/atai/> .
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

wdt:P22 rdfs:label "father"@en .
wdt:P27 rdfs:label "country of citizenship"@en .
wdt:P31 rdfs:label "instance of"@en .
wdt:P57 rdfs:label "director"@en .
wdt:P58 rdfs:label "screenwriter"@en .
wdt:P86 rdfs:label "composer"@en .
wdt:P161 rdfs:label "cast member"@en .
wdt:P495 rdfs:label "country of origin"@en .
wdt:P577 rdfs:label "publication date"@en .
wdt:P1657 rdfs:label "MPA film rating"@en .

wd:Q11424 rdfs:label "film" .
wd:Q36834 rdfs:label "composer" .
wd:Q7565 rdfs:label "father" .
wd:Q30 rdfs:label "United States" .
wd:Q145 rdfs:label "United Kingdom" .

wd:Q100 rdfs:label "The Father" ;
    wdt:P31 wd:Q11424 ;
    wdt:P86 wd:Q101 ;
    wdt:P577 "2020-01-27"^^xsd:date .
wd:Q101 rdfs:label "Ludovico Einaudi" .
wd:Q102 rdfs:label "The Father" .

wd:Q200 rdfs:label "The Handmaiden" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q202 ;
    wdt:P58 wd:Q201, wd:Q202 .
wd:Q201 rdfs:label "Jeong Seo-kyeong" .
wd:Q202 rdfs:label "Park Chan-wook" .

wd:Q300 rdfs:label "Sofia Coppola" ;
    wdt:P27 wd:Q30 ;
    wdt:P22 wd:Q301 .
wd:Q301 rdfs:label "Francis Ford Coppola" .
wd:Q310 rdfs:label "The Virgin Suicides" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q300 ;
    wdt:P577 "1999-05-19"^^xsd:date .
wd:Q311 rdfs:label "Lost in Translation" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q300 ;
    wdt:P577 "2003-08-29"^^xsd:date .

wd:Q400 rdfs:label "Interstellar" ;
    wdt:P31 wd:Q11424 ;
    wdt:P495 wd:Q30, wd:Q145 ;
    wdt:P1657 wd:Q402 .
wd:Q402 rdfs:label "PG-13" .

wd:Q500 rdfs:label "Star Wars" .
wd:Q501 rdfs:label "Star!" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q502 .
wd:Q502 rdfs:label "Robert Wise" .

wd:Q600 rdfs:label "Manchester by the Sea" ;
    wdt:P31 wd:Q11424 ;
    wdt:P577 "2016-01-23"^^xsd:date .
wd:Q601 rdfs:label "Manchester" .

wd:Q700 rdfs:label "The Cat o' Nine Tails" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q701 .
wd:Q701 rdfs:label "Dario Argento" .

wd:Q800 rdfs:label "Céline Sciamma" .
wd:Q801 rdfs:label "Portrait of a Lady on Fire" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q800 ;
    ddis:tag "romance" .

wd:Q900 rdfs:label "The Director" ;
    wdt:P31 wd:Q11424 ;
    wdt:P161 wd:Q901 .
wd:Q901 rdfs:label "Ana Actor" .

wd:Q950 rdfs:label "Star Wars: Episode IV – A New Hope" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q951 .
wd:Q951 rdfs:label "George Lucas" .
wd:Q960 rdfs:label "A New Hope" ;
    wdt:P57 wd:Q961 .

wd:Q970 rdfs:label "Blade" ;
    wdt:P31 wd:Q11424 ;
    wdt:P86 wd:Q971 .
wd:Q971 rdfs:label "Mark Isham" .
wd:Q980 rdfs:label "Blade Runner" ;
    wdt:P31 wd:Q11424 ;
    wdt:P86 wd:Q981 .
wd:Q981 rdfs:label "Vangelis" .
wd:Q990 rdfs:label "Sister Act" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q991 .
wd:Q991 rdfs:label "Emile Ardolino" .
"""


@pytest.fixture(scope="session")
def small_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.parse(data=SMALL_GRAPH_TURTLE, format="turtle")
    return graph


@pytest.fixture(scope="session")
def qa_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.parse(data=QA_GRAPH_TURTLE, format="turtle")
    return graph


@pytest.fixture(scope="session")
def full_router() -> Router:
    """Router on the full course graph, shared by the integration tests (slow to load)."""
    return Router()
