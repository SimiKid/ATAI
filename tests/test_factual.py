import pytest
from rdflib import XSD, Literal, URIRef

from atai_agent.handlers.factual import (
    NO_LINK_TEMPLATE,
    NO_YEAR_ANSWER_TEMPLATE,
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
        ("How many movies did Sofia Coppola direct?", "The factual answer is: 2"),
        ("How many movies did Dario Argento write?", "The factual answer is: 0"),
        (
            "Which movies by Sofia Coppola are not in Japanese?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which movies directed by Sofia Coppola are in Japanese?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which films by Sofia Coppola star Bill Murray?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which films by Sofia Coppola do not star Bill Murray?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "How many films by Sofia Coppola are in English?",
            "The factual answer is: 2",
        ),
        (
            "Which movie by Sofia Coppola is the highest rated?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "What is the lowest rated film of Sofia Coppola?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which movie by Sofia Coppola in English came out most recently?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which movie by Sofia Coppola that is not in Japanese is the highest rated?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            # Sofia Coppola has an award herself, which must not become the question.
            "Which films by Sofia Coppola did not win an award?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which films by Sofia Coppola are not in English?",
            "None of the 2 I found for Sofia Coppola (director) match the rest of your question.",
        ),
    ],
)
def test_answers_come_from_the_graph(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which movie directed by 'Dario Argento' has the earliest release date?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
        (
            "Which movie directed by 'Dario Argento' came out most recently?",
            "The factual answer is: Deep Red",
        ),
    ],
)
def test_superlative_keeps_every_tied_answer(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # "the most" is the superlative, not a misspelled "The Mist".
        (
            "Which Sofia Coppola movie grossed the most?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which movie directed by Sofia Coppola earned the least?",
            "The factual answer is: The Virgin Suicides",
        ),
    ],
)
def test_superlatives_after_the_verb(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # "Last" is part of the title, not a superlative over release dates.
        ("When was the movie The Last Emperor released?", "The factual answer is: 1987-10-23"),
        ("When did the film The Last Emperor come out?", "The factual answer is: 1987-10-23"),
        ("Who directed the movie The Last Emperor?", "The factual answer is: Bernardo Bertolucci"),
        # "later than 1970" is a year condition and keeps every film after it.
        (
            "Which movies directed by Dario Argento were released later than 1970?",
            "The factual answer is: Deep Red, Four Flies on Grey Velvet, and The Cat o' Nine Tails",
        ),
    ],
)
def test_words_of_a_title_or_a_year_are_not_superlatives(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Plural genre names match the singular labels.
        (
            "Which movies did Dario Argento direct that are crime films?",
            "The factual answer is: Deep Red and The Cat o' Nine Tails",
        ),
        (
            "Which films directed by Dario Argento are not crime films?",
            "The factual answer is: Four Flies on Grey Velvet",
        ),
        (
            "Which movies by Dario Argento are romantic comedies?",
            "The factual answer is: Four Flies on Grey Velvet",
        ),
        # "released" is the ordering, so the films are the ones the person made.
        (
            "Which Dario Argento movie was released first?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
        # Of two films called "Up", the better documented one is a short film.
        ("Who directed Up?", "The factual answer is: Pete Docter"),
    ],
)
def test_answers_to_questions_from_the_smoke_test(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Sofia Coppola has an award and acted in a film herself; neither may become
        # the relation asked for.
        (
            "Which Sofia Coppola movies did not win an award?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which Sofia Coppola movies star Bill Murray?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which Sofia Coppola films did Bill Murray star in?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which of Sofia Coppola's films are in Japanese?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which Dario Argento movies are crime films?",
            "The factual answer is: Deep Red and The Cat o' Nine Tails",
        ),
        # "movie" belongs to the name before it, so Lost in Translation is the film asked about.
        (
            "Who starred in the Sofia Coppola movie Lost in Translation?",
            "The factual answer is: Bill Murray",
        ),
    ],
)
def test_a_name_before_movies_names_who_made_them(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # A genre covers its subgenres, also when negated.
        (
            "Which Dario Argento movies are comedies?",
            "The factual answer is: Four Flies on Grey Velvet",
        ),
        (
            "Which Dario Argento movies are not comedies?",
            "The factual answer is: Deep Red and The Cat o' Nine Tails",
        ),
        (
            "Which comedy films did Dario Argento direct?",
            "The factual answer is: Four Flies on Grey Velvet",
        ),
        # Film genres are found with "movie" and without "film".
        (
            "Which crime movies did Dario Argento direct?",
            "The factual answer is: Deep Red and The Cat o' Nine Tails",
        ),
        ("Which documentaries did Michael Wadleigh direct?", "The factual answer is: Woodstock"),
        # "drama" also covers "drama film", which is not below it in the graph.
        (
            "Which Michael Wadleigh movies are dramas?",
            "The factual answer is: Out of Order and Wolfen",
        ),
    ],
)
def test_genres_cover_their_subgenres(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which movies came out in 1971?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
        ("How many movies came out in 1971?", "The factual answer is: 2"),
        # A lower case word is not taken for a name: the year still selects the films.
        (
            "Which good movies came out in 1971?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
        ("Which movies were released in 1990?", NO_YEAR_ANSWER_TEMPLATE.format(when="in 1990")),
        (
            "Which films by Dario Argento were released after 1972?",
            "The factual answer is: Deep Red",
        ),
        (
            "Which movies directed by Sofia Coppola came out before 2000?",
            "The factual answer is: The Virgin Suicides",
        ),
        ("Which Dario Argento movie came out later than 1972?", "The factual answer is: Deep Red"),
        # The year picks the film among those of the same name.
        ("Who directed the 1976 Up?", "The factual answer is: Russ Meyer"),
        ("Who directed Up from 2009?", "The factual answer is: Pete Docter"),
        # A year that is the only name in the question is a title, as is a quoted one
        # or one right after "movie" or "film".
        ("Who directed 2012?", "The factual answer is: Roland Emmerich"),
        ("Who directed the movie 2012?", "The factual answer is: Roland Emmerich"),
        ("Who is the director of the film '2012'?", "The factual answer is: Roland Emmerich"),
        ("Which movies came out in 2012?", NO_YEAR_ANSWER_TEMPLATE.format(when="in 2012")),
        # Ranges of years include both ends.
        (
            "Which Dario Argento movies came out between 1972 and 1980?",
            "The factual answer is: Deep Red",
        ),
        (
            "Which films did Dario Argento direct from 1970 to 1971?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
        ("How many Dario Argento movies came out in the 1960s?", "The factual answer is: 0"),
        (
            "Which movies came out between 1980 and 1985?",
            NO_YEAR_ANSWER_TEMPLATE.format(when="between 1980 and 1985"),
        ),
    ],
)
def test_years_are_conditions_on_the_release_date(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Did Sofia Coppola direct Lost in Translation?",
            "Yes, Sofia Coppola is the director of Lost in Translation.",
        ),
        (
            "Was Lost in Translation directed by Sofia Coppola?",
            "Yes, Sofia Coppola is the director of Lost in Translation.",
        ),
        # No relation phrase: any link between the two names counts.
        (
            "Is Lost in Translation in Japanese?",
            "Yes, Japanese is the original language of Lost in Translation.",
        ),
        (
            "Did Sofia Coppola direct Deep Red?",
            "No, Sofia Coppola is not the director of Deep Red. It is Dario Argento.",
        ),
        (
            "Is The Virgin Suicides in Japanese?",
            NO_LINK_TEMPLATE.format(entity="The Virgin Suicides", value="Japanese"),
        ),
        (
            "Has Sofia Coppola won an award?",
            "Yes, the award received of Sofia Coppola is Golden Lion.",
        ),
        (
            "Has Deep Red won an award?",
            "No, I have no award received for Deep Red in my knowledge graph.",
        ),
        # A family name alone names the person.
        ("Did Nolan direct Dunkirk?", "Yes, Christopher Nolan is the director of Dunkirk."),
        (
            "Did Spielberg direct Dunkirk?",
            "No, Steven Spielberg is not the director of Dunkirk. It is Christopher Nolan.",
        ),
    ],
)
def test_yes_no_questions_check_the_triple(parser, handler, question, answer):
    yes_no = parser.parse_yes_no(question)
    assert yes_no is not None
    assert handler.answer_yes_no(yes_no) == answer


@pytest.mark.parametrize(
    "question",
    [
        "Who directed Up?",
        "Is it a good film?",
        "Did it rain?",
        # With one name found, a word left over may be what the question checks: an
        # unknown name or a year. "Yes" would then confirm anything.
        "Did Xyzzy direct Dunkirk?",
        "Was Dunkirk released in 1990?",
    ],
)
def test_other_questions_are_not_yes_no(parser, question):
    assert parser.parse_yes_no(question) is None


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which came out first, Lost in Translation or The Virgin Suicides?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which is rated higher, Lost in Translation or The Virgin Suicides?",
            "The factual answer is: Lost in Translation",
        ),
        (
            "Which is rated lower: The Virgin Suicides or Lost in Translation?",
            "The factual answer is: The Virgin Suicides",
        ),
        (
            "Which came out later, Deep Red or The Cat o' Nine Tails?",
            "The factual answer is: Deep Red",
        ),
        # A tie names both.
        (
            "Which is older, Four Flies on Grey Velvet or The Cat o' Nine Tails?",
            "The factual answer is: Four Flies on Grey Velvet and The Cat o' Nine Tails",
        ),
    ],
)
def test_comparisons_name_the_winner(parser, handler, question, answer):
    comparison = parser.parse_comparison(question)
    assert comparison is not None
    assert handler.answer_comparison(comparison) == answer


def test_comparison_without_values_falls_back(parser, handler):
    # Neither film has a rating, so the message is left to the ordinary reading.
    comparison = parser.parse_comparison("Which is rated higher, Deep Red or Up?")
    assert comparison is not None
    assert handler.answer_comparison(comparison) is None


@pytest.mark.parametrize(
    "question",
    ["Which came out first?", "Who directed Deep Red or Up?", "Is Deep Red rated higher?"],
)
def test_other_questions_are_not_comparisons(parser, question):
    assert parser.parse_comparison(question) is None


def test_a_question_for_movies_leaves_out_what_is_not_a_film(parser, handler):
    # The Coppola Collection is directed by Sofia Coppola too, but it is a box set.
    assert handler.answer(parser.parse("Which movies did Sofia Coppola direct?")) == (
        "The factual answer is: Lost in Translation and The Virgin Suicides"
    )
    assert handler.answer(parser.parse("What did Sofia Coppola direct?")) == (
        "The factual answer is: "
        "Lost in Translation, The Coppola Collection, and The Virgin Suicides"
    )


def test_film_series_and_trilogies_count_as_movies_but_television_does_not(parser, handler):
    assert handler.answer(parser.parse("Which films did Christopher Nolan direct?")) == (
        "The factual answer is: Dunkirk, The Dark Knight trilogy, and The Prestige"
    )


def test_a_subclass_of_film_counts_as_a_film(parser, handler):
    # A short film is a film; the box set is still left out.
    assert handler.answer(parser.parse("Which movies did Roman Coppola direct?")) == (
        "The factual answer is: A Glimpse Inside"
    )


def test_non_films_are_kept_when_no_film_remains(parser, handler):
    assert handler.answer(parser.parse("Which movies did Roman Coppola write?")) == (
        "The factual answer is: The Coppola Collection"
    )


def test_filter_that_touches_no_answer_is_ignored(parser, handler):
    # "Manchester" names a city that no screenwriter of The Handmaiden is linked to.
    question = parser.parse("Who wrote the screenplay for 'The Handmaiden' in Manchester?")
    assert question.filters
    assert handler.answer(question) == "The factual answer is: Jeong Seo-kyeong and Park Chan-wook"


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


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Lost in Translation has a second award that has no label in the graph.
        ("Which awards did Lost in Translation receive?", "The factual answer is: Golden Lion"),
        ("How many awards did Lost in Translation receive?", "The factual answer is: 1"),
    ],
)
def test_unlabelled_entities_are_never_answered(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


def test_unlabelled_entities_are_left_out_of_yes_no_answers(parser, handler):
    yes_no = parser.parse_yes_no("Has Lost in Translation won an award?")
    assert handler.answer_yes_no(yes_no) == (
        "Yes, the award received of Lost in Translation is Golden Lion."
    )


def test_lookup_drops_unlabelled_entities(parser, handler):
    assert handler.lookup(parser.parse("Which awards did Lost in Translation receive?")) == [
        URIRef(WD + "Q320")
    ]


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
