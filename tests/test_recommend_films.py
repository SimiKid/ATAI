import pytest
from rdflib import URIRef

from atai_agent.kg.graph import ENTITY_NAMESPACE, KnowledgeGraph
from atai_agent.kg.labels import film_classes
from atai_agent.recommend.films import FilmRelations, Kind, Relation, decade

# Two horror films by one director, one of them in a sub-genre; a comedy that was only
# nominated; an animated film (a subclass of film); and a novel by the same director,
# which is not a film.
GRAPH_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

wd:Q20 rdfs:label "horror film" ; wdt:P279 wd:Q29 .
wd:Q21 rdfs:label "psychological horror" ; wdt:P279 wd:Q20 .
wd:Q22 rdfs:label "comedy film" ; wdt:P279 wd:Q29 .
wd:Q29 rdfs:label "fiction" .
wd:Q30 rdfs:label "animated film" ; wdt:P279 wd:Q11424 .

wd:Q1 rdfs:label "First Fright" ;
    wdt:P31 wd:Q11424 ;
    wdt:P136 wd:Q20 ;
    wdt:P57 wd:Q50 ;
    wdt:P166 wd:Q60 ;
    wdt:P750 wd:Q70 ;
    wdt:P577 "2014-05-17"^^xsd:date .
wd:Q2 rdfs:label "Second Fright" ;
    wdt:P31 wd:Q11424 ;
    wdt:P136 wd:Q21 ;
    wdt:P57 wd:Q50 ;
    wdt:P577 "2016-01-01"^^xsd:date, "2015-09-10"^^xsd:date .
wd:Q3 rdfs:label "Some Laughs" ;
    wdt:P31 wd:Q11424 ;
    wdt:P136 wd:Q22 ;
    wdt:P1411 wd:Q60 ;
    wdt:P577 "1999-12-08T00:00:00"^^xsd:dateTime .
wd:Q4 rdfs:label "Drawn Together" ;
    wdt:P31 wd:Q30 .
wd:Q9 rdfs:label "The Novel" ;
    wdt:P31 wd:Q7725634 ;
    wdt:P57 wd:Q50 .
"""


def entity(qid: str) -> URIRef:
    return URIRef(ENTITY_NAMESPACE + qid)


@pytest.fixture(scope="module")
def index() -> FilmRelations:
    graph = KnowledgeGraph()
    graph.parse(data=GRAPH_TURTLE, format="turtle")
    return FilmRelations.from_graph(graph, film_classes(graph))


def test_films_include_subclasses_of_film_and_nothing_else(index):
    assert index.films == {entity("Q1"), entity("Q2"), entity("Q3"), entity("Q4")}


def test_relations_of_a_film(index):
    assert index.of(entity("Q1")) == {
        Relation(Kind.GENRE, entity("Q20")),
        Relation(Kind.DIRECTOR, entity("Q50")),
        Relation(Kind.AWARD, entity("Q60")),
        Relation(Kind.DECADE, "2010s"),
    }


def test_a_sub_genre_also_counts_as_its_broader_genre(index):
    genres = {relation.value for relation in index.of(entity("Q2")) if relation.kind is Kind.GENRE}
    # "fiction" is above both genres but the genre of no film, so it is not added.
    assert genres == {entity("Q21"), entity("Q20")}


def test_films_that_share_a_relation(index):
    horror = Relation(Kind.GENRE, entity("Q20"))
    assert index.films_with(horror) == {entity("Q1"), entity("Q2")}
    assert index.frequency(horror) == 2
    assert index.share(horror) == 0.5


def test_award_and_nomination_are_one_kind(index):
    assert index.films_with(Relation(Kind.AWARD, entity("Q60"))) == {entity("Q1"), entity("Q3")}


def test_year_and_decade_of_the_earliest_date(index):
    assert index.year(entity("Q2")) == 2015
    assert index.year(entity("Q4")) is None
    assert decade(2015) in index.of(entity("Q2"))
    assert decade(1999) == Relation(Kind.DECADE, "1990s")
    assert decade(1999) in index.of(entity("Q3"))


def test_distributor_is_left_out(index):
    assert all(relation.value != entity("Q70") for relation in index.of(entity("Q1")))


def test_anything_that_is_not_a_film_has_no_relations(index):
    assert index.of(entity("Q9")) == frozenset()
    assert index.films_with(Relation(Kind.DIRECTOR, entity("Q99"))) == frozenset()
