import pytest
from rdflib import URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import LabelIndex, tokenize
from atai_agent.nlu.entities import EntityLinker

WD = "http://www.wikidata.org/entity/"


@pytest.fixture(scope="module")
def linker(qa_graph) -> EntityLinker:
    return EntityLinker(LabelIndex(qa_graph))


def mention_texts(linker: EntityLinker, question: str) -> list[str]:
    return [mention.text for mention in linker.mentions(question, tokenize(question))]


def test_quoted_mention_comes_first(linker):
    assert mention_texts(linker, "Is 'Manchester by the Sea' set in Manchester?") == [
        "Manchester by the Sea",
        "Manchester",
    ]


def test_quoted_title_keeps_its_apostrophe(linker):
    question = "Who directed 'The Cat o' Nine Tails'?"
    mention = linker.mentions(question, tokenize(question))[0]
    assert (mention.text, mention.quoted) == ("The Cat o' Nine Tails", True)


def test_title_with_final_punctuation_counts_as_quoted(linker):
    question = "Who directed 'Star!'?"
    assert linker.mentions(question, tokenize(question))[0].quoted


def test_mention_inside_a_longer_one_is_dropped(linker):
    assert mention_texts(linker, "Who directed Star Wars?") == ["Star Wars"]
    assert "Father" not in mention_texts(linker, "Who is the composer of The Father?")


def test_plural_names_match_singular_labels(linker):
    assert mention_texts(linker, "Which movies are crime films or romantic comedies?") == [
        "crime films",
        "romantic comedies",
    ]


def test_stopwords_alone_are_not_mentions(linker):
    assert mention_texts(linker, "Which film is it?") == []


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("Did Nolan direct Dunkirk?", ["Nolan"]),
        # The message capitalizes its names, so the lower case word is not one.
        ("Did nolan direct Dunkirk?", []),
        ("did nolan direct dunkirk", ["nolan"]),
    ],
)
def test_family_name_mentions(linker, question, found):
    mentions = linker.family_name_mentions(question, tokenize(question), {1})
    assert [mention.text for mention in mentions] == found
    for mention in mentions:
        assert mention.family_name
        assert mention.candidates == (URIRef(WD + "Q1400"), URIRef(WD + "Q1401"))


def test_fuzzy_mentions_correct_a_misspelled_quoted_title(linker):
    question = "Who directed 'Interstelar'?"
    mention = linker.fuzzy_mentions(question, tokenize(question))[0]
    assert mention.candidates == (URIRef(WD + "Q400"),)
    assert mention.fuzzy and mention.quoted


def test_fuzzy_mentions_contain_a_required_word_and_skip_exact_labels(linker):
    question = "When did manchester by the see come out"
    # "see" is the word no exact mention explains; "manchester" alone is an exact label.
    mentions = linker.fuzzy_mentions(question, tokenize(question), required={5})
    assert mentions[0].text == "manchester by the see"
    assert mentions[0].candidates == (URIRef(WD + "Q600"),)


def test_fuzzy_mentions_give_up_below_the_threshold(linker):
    question = "Who directed 'Completely Unknown'?"
    assert linker.fuzzy_mentions(question, tokenize(question)) == []


def test_a_short_quoted_title_is_not_respelled():
    graph = KnowledgeGraph()
    graph.parse(
        data="@prefix wd: <http://www.wikidata.org/entity/> . "
        '@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . wd:Q1 rdfs:label "Gus" .',
        format="turtle",
    )
    linker = EntityLinker(LabelIndex(graph))
    text = "Who directed 'Us'?"
    assert linker.fuzzy_mentions(text, tokenize(text)) == []


def test_a_quoted_title_means_the_entity_with_exactly_that_label():
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wd:Q1 rdfs:label "Godfather" ; wdt:P31 wd:Q11424 .
wd:Q2 rdfs:label "The Godfather" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q9 ; wdt:P161 wd:Q9 ;
    wdt:P86 wd:Q9 ; wdt:P58 wd:Q9 .
wd:Q9 rdfs:label "Francis Ford Coppola" .
""",
        format="turtle",
    )
    linker = EntityLinker(LabelIndex(graph))

    def first(text: str) -> URIRef:
        return linker.mentions(text, tokenize(text))[0].candidates[0]

    # Without quotes the better-known film wins; in quotes the title is taken as written.
    assert first("Who directed Godfather?") == URIRef(WD + "Q2")
    assert first("Who directed 'Godfather'?") == URIRef(WD + "Q1")
    assert first("Who directed 'The Godfather'?") == URIRef(WD + "Q2")
