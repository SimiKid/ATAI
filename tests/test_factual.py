import pytest
from rdflib import XSD, Literal, URIRef

from atai_agent.handlers.factual import (
    TIMEOUT_ANSWER,
    FactualHandler,
    join_answers,
    render_literal,
)
from atai_agent.kg.labels import LabelIndex
from atai_agent.nlu.question import QuestionParser

WD = "http://www.wikidata.org/entity/"


@pytest.fixture(scope="module")
def labels(qa_graph) -> LabelIndex:
    return LabelIndex(qa_graph)


@pytest.fixture(scope="module")
def parser(qa_graph, labels) -> QuestionParser:
    return QuestionParser(qa_graph, labels)


@pytest.fixture(scope="module")
def handler(qa_graph, labels) -> FactualHandler:
    return FactualHandler(qa_graph, labels)


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Who wrote the screenplay for 'The Handmaiden'?",
            "The factual answer is: Jeong Seo-kyeong and Park Chan-wook",
        ),
        (
            "What are the countries of origin of 'Interstellar'?",
            "The factual answer is: United Kingdom and United States",
        ),
        (
            "When did the movie 'Manchester by the Sea' come out?",
            "The factual answer is: 2016-01-23",
        ),
        (
            "Which movies did Sofia Coppola direct?",
            "The factual answer is: Lost in Translation and The Virgin Suicides",
        ),
        (
            "Which movie directed by 'Sofia Coppola' has the earliest release date?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which movie directed by 'Sofia Coppola' came out most recently?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "What user tags does 'Portrait of a Lady on Fire' have?",
            "The factual answer is: romance",
        ),
    ],
)
def test_answers_come_from_the_graph(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


def test_missing_tail_is_reported(parser, handler):
    question = parser.parse("Who directed Star Wars?")
    assert handler.answer(question) == (
        "I could not find the director of Star Wars in my knowledge graph."
    )


def test_ordering_without_values_falls_back_to_all_answers(parser, handler):
    # Neither screenwriter has a publication date to order by.
    question = parser.parse("Which screenwriter of the film 'The Handmaiden' came first?")
    assert question.ordering is not None
    assert len(handler.lookup(question)) == 2


def test_timeout_gives_a_polite_answer(qa_graph, labels, parser):
    slow = FactualHandler(qa_graph, labels, time_limit_seconds=-1)
    assert slow.answer(parser.parse("Who directed 'Star!'?")) == TIMEOUT_ANSWER


def test_unlabelled_entity_is_shown_by_its_id(handler):
    assert handler.render(URIRef(WD + "Q999")) == "Q999"


@pytest.mark.parametrize(
    ("literal", "text"),
    [
        (Literal("2016-01-23", datatype=XSD.date), "2016-01-23"),
        (Literal("1999-12-08T00:00:00", datatype=XSD.dateTime), "1999-12-08"),
        (Literal("8430492.0", datatype=XSD.float), "8430492"),
        (Literal("6.4", datatype=XSD.decimal), "6.4"),
        (Literal("tt1302006", datatype=XSD.string), "tt1302006"),
        (Literal("suspenseful", lang="en"), "suspenseful"),
    ],
)
def test_render_literal(literal, text):
    assert render_literal(literal) == text


@pytest.mark.parametrize(
    ("names", "text"),
    [
        (["A"], "A"),
        (["A", "B"], "A and B"),
        (["A", "B", "C"], "A, B, and C"),
    ],
)
def test_join_answers_follows_the_course_format(names, text):
    assert join_answers(names) == text
