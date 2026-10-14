import pytest
from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex, normalize, tokenize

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


def test_entities_are_found_by_normalised_label(labels):
    assert labels.entities("celine sciamma") == (URIRef(WD + "Q800"),)
    assert labels.entities("unknown title") == ()


def test_ambiguous_labels_list_films_first(labels):
    assert labels.entities("the father") == (URIRef(WD + "Q100"), URIRef(WD + "Q102"))


def test_predicates_are_indexed_separately_from_entities(labels):
    assert labels.predicates()["composer"] == URIRef(WDT + "P86")
    assert labels.entities("composer") == (URIRef(WD + "Q36834"),)


def test_label_returns_the_original_spelling(labels):
    assert labels.label(URIRef(WD + "Q800")) == "Céline Sciamma"
    assert labels.label(URIRef(WDT + "P57")) == "director"
    assert labels.label(URIRef(WD + "Q999")) is None


def test_closest_label_tolerates_misspellings(labels):
    key, score = labels.closest_entity_label("Interstelar", min_score=85)
    assert key == "interstellar"
    assert score == pytest.approx(95.7, abs=0.1)
    assert labels.closest_entity_label("Something else", min_score=85) is None
