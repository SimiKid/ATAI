import pytest
from rdflib import URIRef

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


def test_stopwords_alone_are_not_mentions(linker):
    assert mention_texts(linker, "Which film is it?") == []


def test_fuzzy_mention_corrects_a_misspelled_quoted_title(linker):
    question = "Who directed 'Interstelar'?"
    mention = linker.fuzzy_mention(question, tokenize(question), excluded=set())
    assert mention.candidates == (URIRef(WD + "Q400"),)
    assert mention.fuzzy


def test_fuzzy_mention_skips_excluded_words_and_exact_labels(linker):
    question = "When did manchester by the see come out"
    # "come out" is the relation phrase; "manchester" alone is an exact label.
    mention = linker.fuzzy_mention(question, tokenize(question), excluded={6, 7})
    assert mention.text == "manchester by the see"
    assert mention.candidates == (URIRef(WD + "Q600"),)


def test_fuzzy_mention_gives_up_below_the_threshold(linker):
    question = "Who directed 'Completely Unknown'?"
    assert linker.fuzzy_mention(question, tokenize(question), excluded=set()) is None
