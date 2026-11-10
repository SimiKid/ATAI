import pytest
from rdflib import URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import (
    LabelIndex,
    family_name,
    film_aliases,
    normalize,
    subtitle_aliases,
    tokenize,
)

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


@pytest.fixture(scope="module")
def labels(qa_graph) -> LabelIndex:
    return LabelIndex(qa_graph)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Céline Sciamma", "celine sciamma"),
        ("The Cat o' Nine Tails", "the cat o nine tails"),
        ("  Star!  ", "star"),
        ("Jeong Seo-kyeong", "jeong seo kyeong"),
        ("", ""),
    ],
)
def test_normalize_folds_case_accents_and_punctuation(text, expected):
    assert normalize(text) == expected


def test_tokens_keep_their_offsets_in_the_original_text():
    text = "Who directed 'Arrival'?"
    assert [(token.text, text[token.start : token.end]) for token in tokenize(text)] == [
        ("who", "Who"),
        ("directed", "directed"),
        ("arrival", "Arrival"),
    ]


def test_entities_are_found_by_normalized_label(labels):
    assert labels.entities("celine sciamma") == (URIRef(WD + "Q800"),)
    assert labels.entities("unknown title") == ()


def test_ambiguous_labels_list_films_first(labels):
    assert labels.entities("the father") == (URIRef(WD + "Q100"), URIRef(WD + "Q102"))
    # A short film is a film too; among films, the one with more statements comes first.
    assert labels.entities("up") == (URIRef(WD + "Q1000"), URIRef(WD + "Q1002"))


@pytest.mark.parametrize(
    ("label", "aliases"),
    [
        (
            "Star Wars: Episode IV – A New Hope",
            ["Star Wars A New Hope", "Star Wars Episode IV", "A New Hope"],
        ),
        ("2001: A Space Odyssey", ["2001 A Space Odyssey", "A Space Odyssey"]),
        ("Mission: Impossible", ["Mission Impossible"]),
        (
            "The Hunger Games: Mockingjay – Part 2",
            ["The Hunger Games Part 2", "The Hunger Games Mockingjay"],
        ),
        ("Spider-Man", []),
        ("The Father", []),
    ],
)
def test_subtitle_aliases(label, aliases):
    assert subtitle_aliases(label) == aliases


def test_titles_are_also_found_by_their_shorter_names(labels):
    assert labels.entities("star wars a new hope") == (URIRef(WD + "Q950"),)
    # The film comes before the exact label of an episode.
    assert labels.entities("a new hope") == (URIRef(WD + "Q950"), URIRef(WD + "Q960"))


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("Christopher Nolan", "nolan"),
        ("Céline Sciamma", "sciamma"),
        ("Robert Downey Jr.", "downey"),
        ("Joseph II, Holy Roman Emperor", None),
        ("Vangelis", None),
        ("Ice-T", None),
    ],
)
def test_family_name(label, name):
    assert family_name(label) == name


def test_people_are_found_by_their_family_name(labels):
    # The Nolan with more credits comes first.
    assert labels.people_named("nolan") == (URIRef(WD + "Q1400"), URIRef(WD + "Q1401"))
    # Only people count, and Céline Sciamma is not typed as one in this graph.
    assert labels.people_named("sciamma") == ()
    # "Star" is far more often a word of titles than a family name.
    assert labels.people_named("star") == ()


def test_predicates_are_indexed_separately_from_entities(labels):
    assert labels.predicates()["composer"] == URIRef(WDT + "P86")
    assert labels.entities("composer") == (URIRef(WD + "Q36834"),)


def test_label_returns_the_original_spelling(labels):
    assert labels.label(URIRef(WD + "Q800")) == "Céline Sciamma"
    assert labels.label(URIRef(WDT + "P57")) == "director"
    assert labels.label(URIRef(WD + "Q999")) is None


def test_closest_label_tolerates_misspellings(labels):
    key, score = labels.closest_entity_labels("Interstelar", min_score=85)[0]
    assert key == "interstellar"
    assert score == pytest.approx(95.7, abs=0.1)
    assert labels.closest_entity_labels("Something else", min_score=85) == []


@pytest.mark.parametrize(
    ("key", "genre", "aliases"),
    [
        ("horror film", True, ["horror movie", "horror"]),
        ("short film", False, ["short movie"]),
        ("the film", False, ["the movie"]),
        ("film", True, []),
        ("arrival", False, []),
    ],
)
def test_film_aliases(key, genre, aliases):
    assert film_aliases(key, genre) == aliases


ARTICLES_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wd:Q1 rdfs:label "Godfather" ; wdt:P31 wd:Q11424 .
wd:Q2 rdfs:label "The Godfather" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q9 ; wdt:P161 wd:Q9 ;
    wdt:P86 wd:Q9 ; wdt:P58 wd:Q9 .
wd:Q9 rdfs:label "Francis Ford Coppola" .
"""


def test_a_title_without_its_article_competes_on_prominence():
    graph = KnowledgeGraph()
    graph.parse(data=ARTICLES_TURTLE, format="turtle")
    labels = LabelIndex(graph)
    assert labels.entities("godfather") == (URIRef(WD + "Q2"), URIRef(WD + "Q1"))
    assert labels.entities("the godfather") == (URIRef(WD + "Q2"),)
