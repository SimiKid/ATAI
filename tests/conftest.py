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
wdt:P364 rdfs:label "original language"@en .
wdt:P166 rdfs:label "award received"@en .
wdt:P144 rdfs:label "based on"@en .
wdt:P4969 rdfs:label "derivative work"@en .
wdt:P156 rdfs:label "followed by"@en .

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
    wdt:P22 wd:Q301 ;
    wdt:P166 wd:Q320 .
wd:Q320 rdfs:label "Golden Lion" .
wd:Q301 rdfs:label "Francis Ford Coppola" .
wd:Q310 rdfs:label "The Virgin Suicides" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q300 ;
    wdt:P577 "1999-05-19"^^xsd:date ;
    wdt:P364 wd:Q1860 ;
    wdt:P2142 "10409377"^^xsd:decimal ;
    ddis:rating "7.2"^^xsd:decimal .
wd:Q311 rdfs:label "Lost in Translation" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q300 ;
    wdt:P161 wd:Q312 ;
    wdt:P577 "2003-08-29"^^xsd:date ;
    wdt:P364 wd:Q1860, wd:Q5287 ;
    wdt:P166 wd:Q320, wd:Q321 ;
    wdt:P2142 "118685453"^^xsd:decimal ;
    ddis:rating "10.0"^^xsd:decimal .
# wd:Q321 is an award without a label, as some awards in the course graph.
wd:Q312 rdfs:label "Bill Murray" .
# A title close to "the most".
wd:Q317 rdfs:label "The Mist" ;
    wdt:P31 wd:Q11424 ;
    wdt:P2142 "57470220"^^xsd:decimal .
# Sofia Coppola also acted, so "star" could be read as her relation.
wd:Q316 rdfs:label "The Godfather Part III" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q301 ;
    wdt:P161 wd:Q300 .
# A box set, not a film, with the same director and a writer of its own, who also
# directed a short film: an instance of a subclass of film.
wd:Q313 rdfs:label "The Coppola Collection" ;
    wdt:P57 wd:Q300, wd:Q314 ;
    wdt:P58 wd:Q314 .
wd:Q314 rdfs:label "Roman Coppola" .
wd:Q315 rdfs:label "A Glimpse Inside" ;
    wdt:P31 wd:Q24862 ;
    wdt:P57 wd:Q314 .
wd:Q24862 rdfs:label "short film" ;
    wdt:P279 wd:Q11424 .
wd:Q1860 rdfs:label "English" .
wd:Q5287 rdfs:label "Japanese" .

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

# Two films of the same year, one with a date and one with a dateTime, and a later one,
# with genres that questions name in the plural ("crime films"). The romantic comedy
# is a comedy film, itself a kind of comedy.
wd:Q959790 rdfs:label "crime film" .
wd:Q860626 rdfs:label "romantic comedy" ;
    wdt:P279 wd:Q157443 .
wd:Q157443 rdfs:label "comedy film" ;
    wdt:P279 wd:Q40831 .
wd:Q40831 rdfs:label "comedy" .
wd:Q700 rdfs:label "The Cat o' Nine Tails" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q701 ;
    wdt:P136 wd:Q959790 ;
    wdt:P577 "1971-01-01"^^xsd:date .
wd:Q701 rdfs:label "Dario Argento" .
wd:Q702 rdfs:label "Four Flies on Grey Velvet" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q701 ;
    wdt:P136 wd:Q860626 ;
    wdt:P577 "1971-01-01T00:00:00"^^xsd:dateTime .
wd:Q703 rdfs:label "Deep Red" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q701 ;
    wdt:P136 wd:Q959790 ;
    wdt:P577 "1975-03-07"^^xsd:date .
# A film whose title resembles a misspelled genre word.
wd:Q1100 rdfs:label "Romance" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1101 .
wd:Q1101 rdfs:label "Clarence Brown" .

# Two films called "Up"; the better documented one is only typed as a short film.
wd:Q1000 rdfs:label "Up" ;
    wdt:P31 wd:Q24862 ;
    wdt:P57 wd:Q1001 ;
    wdt:P364 wd:Q1860 ;
    wdt:P577 "2009-05-29"^^xsd:date .
wd:Q1001 rdfs:label "Pete Docter" .
wd:Q1002 rdfs:label "Up" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1003 ;
    wdt:P577 "1976-01-01"^^xsd:date .
wd:Q1003 rdfs:label "Russ Meyer" .
# A film whose title is a year.
wd:Q1200 rdfs:label "2012" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1201 ;
    wdt:P577 "2009-11-13"^^xsd:date .
wd:Q1201 rdfs:label "Roland Emmerich" .
# A film whose title contains a superlative.
wd:Q1300 rdfs:label "The Last Emperor" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1301 ;
    wdt:P577 "1987-10-23"^^xsd:date .
wd:Q1301 rdfs:label "Bernardo Bertolucci" .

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

# People named by their family name alone: two Nolans, Christopher being credited more
# often, Steven Spielberg, and a "Star" whose family name is mostly a word of titles.
wd:Q1400 rdfs:label "Christopher Nolan" ;
    wdt:P31 wd:Q5 .
wd:Q1401 rdfs:label "Jonathan Nolan" ;
    wdt:P31 wd:Q5 .
wd:Q1402 rdfs:label "Dunkirk" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1400 ;
    wdt:P577 "2017-07-13"^^xsd:date .
wd:Q1403 rdfs:label "The Prestige" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1400 ;
    wdt:P58 wd:Q1400, wd:Q1401 ;
    wdt:P577 "2006-10-17"^^xsd:date .
# A film trilogy counts as a movie, as the course defines it; a television series does not.
wd:Q13593818 rdfs:label "film trilogy" ;
    wdt:P279 wd:Q24856 .
wd:Q24856 rdfs:label "film series" .
wd:Q5398426 rdfs:label "television series" .
wd:Q1413 rdfs:label "The Dark Knight trilogy" ;
    wdt:P31 wd:Q13593818 ;
    wdt:P57 wd:Q1400 .
wd:Q1414 rdfs:label "Person of Interest" ;
    wdt:P31 wd:Q5398426 ;
    wdt:P57 wd:Q1400 .
wd:Q1415 rdfs:label "John Williams" .
wd:Q1404 rdfs:label "Steven Spielberg" ;
    wdt:P31 wd:Q5 .
wd:Q1405 rdfs:label "Jaws" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1404 ;
    wdt:P86 wd:Q1415 ;
    wdt:P577 "1975-06-20"^^xsd:date .
wd:Q1406 rdfs:label "Mia Star" ;
    wdt:P31 wd:Q5 .
wd:Q1407 rdfs:label "A Star Is Born" .

# A misspelled title that is a family name ("Mullan"), and a label close to "did
# Spielberg".
wd:Q1408 rdfs:label "Peter Mullan" ;
    wdt:P31 wd:Q5 .
wd:Q1409 rdfs:label "Mulan" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1410 .
wd:Q1410 rdfs:label "Tony Bancroft" .
wd:Q1411 rdfs:label "David Spielberg" .
wd:Q1412 rdfs:label "Night Ride" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1411 .

# A documentary, and two films tagged with the general genre "drama" and with the
# film genre "drama film", which the graph does not place below it.
wd:Q93204 rdfs:label "documentary film" .
wd:Q25372 rdfs:label "drama" .
wd:Q130232 rdfs:label "drama film" .
wd:Q1510 rdfs:label "Michael Wadleigh" .
wd:Q1511 rdfs:label "Woodstock" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1510 ;
    wdt:P136 wd:Q93204 .
wd:Q1512 rdfs:label "Wolfen" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1510 ;
    wdt:P136 wd:Q130232 .
wd:Q1513 rdfs:label "Out of Order" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1510 ;
    wdt:P136 wd:Q25372 .

# A film whose title is a pronoun, as in "Where did they film ...?".
wd:Q1520 rdfs:label "They" ;
    wdt:P31 wd:Q11424 .

# An actor who also directed a film, but acted in many more.
wd:Q1500 rdfs:label "Tom Hanks" ;
    wdt:P31 wd:Q5 .
wd:Q1501 rdfs:label "Splash" ;
    wdt:P31 wd:Q11424 ;
    wdt:P161 wd:Q1500 .
wd:Q1502 rdfs:label "Philadelphia" ;
    wdt:P31 wd:Q11424 ;
    wdt:P161 wd:Q1500 .
wd:Q1503 rdfs:label "That Thing You Do!" ;
    wdt:P31 wd:Q11424 ;
    wdt:P57 wd:Q1500 ;
    wdt:P161 wd:Q1500 .

# A film linked to other films both ways: it is based on a novel and its remakes are
# based on it, and it follows one film and is followed by another.
wd:Q1600 rdfs:label "Yojimbo" ;
    wdt:P31 wd:Q11424 ;
    wdt:P144 wd:Q1601 ;
    wdt:P4969 wd:Q1602, wd:Q1603 ;
    wdt:P156 wd:Q1604 .
wd:Q1601 rdfs:label "Red Harvest" .
wd:Q1602 rdfs:label "A Fistful of Dollars" ;
    wdt:P31 wd:Q11424 ;
    wdt:P144 wd:Q1600 .
wd:Q1603 rdfs:label "Last Man Standing" ;
    wdt:P31 wd:Q11424 ;
    wdt:P144 wd:Q1600 .
wd:Q1604 rdfs:label "Sanjuro" ;
    wdt:P31 wd:Q11424 .
wd:Q1605 rdfs:label "Stray Dog" ;
    wdt:P31 wd:Q11424 ;
    wdt:P156 wd:Q1600 .

# Ratings for bounds on a value: two Nolan films, one stored as a double like the
# altered films of the course graph, and a film whose title is a number.
wd:Q1402 ddis:rating "7.8"^^xsd:decimal .
wd:Q1403 ddis:rating "8.5"^^xsd:double .
wd:Q1700 rdfs:label "9" ;
    wdt:P31 wd:Q11424 ;
    ddis:rating "7.1"^^xsd:decimal .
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
