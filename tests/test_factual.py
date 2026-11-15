import pytest
from rdflib import XSD, Literal, URIRef

from atai_agent.handlers.factual import (
    NO_ANSWER_TEMPLATE,
    NO_LINK_TEMPLATE,
    NO_SELECTION_TEMPLATE,
    TIMEOUT_ANSWER,
    FactualHandler,
    _replace_once,
    display_literal,
    join_answers,
    render_literal,
)
from atai_agent.handlers.wording import AnswerWriter
from atai_agent.kg.graph import KnowledgeGraph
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
            "The factual answer is: Jeong Seo-kyeong (Q201) and Park Chan-wook (Q202)",
        ),
        (
            "What are the countries of origin of 'Interstellar'?",
            "The factual answer is: United Kingdom (Q145) and United States (Q30)",
        ),
        (
            "When did the movie 'Manchester by the Sea' come out?",
            "The factual answer is: 2016-01-23",
        ),
        (
            "Which movies did Sofia Coppola direct?",
            "The factual answer is: Lost in Translation (Q311) and The Virgin Suicides (Q310)",
        ),
        (
            "Which movie directed by 'Sofia Coppola' has the earliest release date?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which movie directed by 'Sofia Coppola' came out most recently?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "What user tags does 'Portrait of a Lady on Fire' have?",
            "The factual answer is: romance",
        ),
        ("How many movies did Sofia Coppola direct?", "The factual answer is: 2"),
        ("How many movies did Dario Argento write?", "The factual answer is: 0"),
        (
            "Which movies by Sofia Coppola are not in Japanese?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which movies directed by Sofia Coppola are in Japanese?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which films by Sofia Coppola star Bill Murray?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which films by Sofia Coppola do not star Bill Murray?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "How many films by Sofia Coppola are in English?",
            "The factual answer is: 2",
        ),
        (
            "Which movie by Sofia Coppola is the highest rated?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "What is the lowest rated film of Sofia Coppola?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which movie by Sofia Coppola in English came out most recently?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which movie by Sofia Coppola that is not in Japanese is the highest rated?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            # Sofia Coppola has an award herself, which must not become the question.
            "Which films by Sofia Coppola did not win an award?",
            "The factual answer is: The Virgin Suicides (Q310)",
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
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        (
            "Which movie directed by 'Dario Argento' came out most recently?",
            "The factual answer is: Deep Red (Q703)",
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
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which movie directed by Sofia Coppola earned the least?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
    ],
)
def test_superlatives_after_the_verb(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Evaluation 2, question 13, typo included.
        (
            "W4hich movie directed by 'Sofia Coppola' has the highest user rating?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which Sofia Coppola film has the lowest user rating?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which is the highest user rated movie by Sofia Coppola?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        ("What is the user rating of The Virgin Suicides?", "The factual answer is: 7.2"),
    ],
)
def test_the_rating_may_be_called_a_user_rating(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


# Ratings in the test graph: 9 (Q1700) 7.1, The Virgin Suicides 7.2, Dunkirk 7.8, The
# Prestige 8.5 and Lost in Translation 10.0.
@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Evaluation 2, question 15: "9.9" is a bound, not the film "9".
        (
            "Which movies did not have a user rating below 9.9?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which movies have a rating above 8?",
            "The factual answer is: Lost in Translation (Q311) and The Prestige (Q1403)",
        ),
        (
            "Which films are rated at least 8.5?",
            "The factual answer is: Lost in Translation (Q311) and The Prestige (Q1403)",
        ),
        (
            "Which movies have a rating of 7.8 or less?",
            "The factual answer is: 9 (Q1700), Dunkirk (Q1402), and The Virgin Suicides (Q310)",
        ),
        (
            "Which movies have a higher rating than 9?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        ("How many movies have a rating below 7,5?", "The factual answer is: 2"),
        (
            "Which Nolan movies have a rating higher than 8?",
            "The factual answer is: The Prestige (Q1403)",
        ),
        (
            "Which movies by Sofia Coppola didn't get a rating above 8?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which movies have a rating above 10?",
            NO_SELECTION_TEMPLATE.format(conditions="with a rating above 10"),
        ),
        (
            "Which Sofia Coppola movies are rated over 10?",
            "None of the 2 I found for Sofia Coppola (director) match the rest of your question.",
        ),
    ],
)
def test_bounds_on_the_rating_select_the_films(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Dunkirk came out on 2017-07-13: "after" leaves it out, "on or after" keeps it.
        (
            "Which movies were released after 2017-07-13?",
            "The factual answer is: The Father (Q100)",
        ),
        (
            "Which movies came out on or after 2017-07-13?",
            "The factual answer is: Dunkirk (Q1402) and The Father (Q100)",
        ),
        (
            "Which movies were released between 1975-01-01 and 1975-06-20?",
            "The factual answer is: Deep Red (Q703) and Jaws (Q1405)",
        ),
        ("Which movies were released on March 7, 1975?", "The factual answer is: Deep Red (Q703)"),
        # A dateTime compares by its day.
        (
            "Which movies came out before 1971-01-02?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        (
            "Which Dario Argento movies were not released before 1975-01-01?",
            "The factual answer is: Deep Red (Q703)",
        ),
        (
            "Which movies were released after 2030-01-01?",
            NO_SELECTION_TEMPLATE.format(conditions="released after 2030-01-01"),
        ),
    ],
)
def test_full_dates_are_conditions_on_the_release_day(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which movie released after 2000 has the highest rating?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which movie with a rating above 7 came out first?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which movie with a rating above 7 has the lowest rating?",
            "The factual answer is: 9 (Q1700)",
        ),
        (
            "Which movie released after 2000-01-01 came out most recently?",
            "The factual answer is: The Father (Q100)",
        ),
    ],
)
def test_films_selected_by_conditions_alone_keep_the_superlative(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # None of Dario Argento's films has a rating or a box office: listing them all
        # would read as a tie.
        (
            "Which Dario Argento movie is rated the highest?",
            "I have no rating for Deep Red (Q703), Four Flies on Grey Velvet (Q702), and "
            "The Cat o' Nine Tails (Q700) in my knowledge graph.",
        ),
        (
            "Which Dario Argento movie grossed the most?",
            "I have no box office for Deep Red (Q703), Four Flies on Grey Velvet (Q702), and "
            "The Cat o' Nine Tails (Q700) in my knowledge graph.",
        ),
    ],
)
def test_ranking_films_without_the_value_says_it_is_missing(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # "Last" is part of the title, not a superlative over release dates.
        ("When was the movie The Last Emperor released?", "The factual answer is: 1987-10-23"),
        ("When did the film The Last Emperor come out?", "The factual answer is: 1987-10-23"),
        (
            "Who directed the movie The Last Emperor?",
            "The factual answer is: Bernardo Bertolucci (Q1301)",
        ),
        # "later than 1970" is a year condition and keeps every film after it.
        (
            "Which movies directed by Dario Argento were released later than 1970?",
            "The factual answer is: Deep Red (Q703), Four Flies on Grey Velvet (Q702), and The "
            "Cat o' Nine Tails (Q700)",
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
            "The factual answer is: Deep Red (Q703) and The Cat o' Nine Tails (Q700)",
        ),
        (
            "Which films directed by Dario Argento are not crime films?",
            "The factual answer is: Four Flies on Grey Velvet (Q702)",
        ),
        (
            "Which movies by Dario Argento are romantic comedies?",
            "The factual answer is: Four Flies on Grey Velvet (Q702)",
        ),
        # "released" is the ordering, so the films are the ones the person made.
        (
            "Which Dario Argento movie was released first?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        # Of two films called "Up", the better documented one is a short film.
        ("Who directed Up?", "The factual answer is: Pete Docter (Q1001)"),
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
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which Sofia Coppola movies star Bill Murray?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which Sofia Coppola films did Bill Murray star in?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which of Sofia Coppola's films are in Japanese?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which Dario Argento movies are crime films?",
            "The factual answer is: Deep Red (Q703) and The Cat o' Nine Tails (Q700)",
        ),
        # "movie" belongs to the name before it, so Lost in Translation is the film asked about.
        (
            "Who starred in the Sofia Coppola movie Lost in Translation?",
            "The factual answer is: Bill Murray (Q312)",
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
            "The factual answer is: Four Flies on Grey Velvet (Q702)",
        ),
        (
            "Which Dario Argento movies are not comedies?",
            "The factual answer is: Deep Red (Q703) and The Cat o' Nine Tails (Q700)",
        ),
        (
            "Which comedy films did Dario Argento direct?",
            "The factual answer is: Four Flies on Grey Velvet (Q702)",
        ),
        # Film genres are found with "movie" and without "film".
        (
            "Which crime movies did Dario Argento direct?",
            "The factual answer is: Deep Red (Q703) and The Cat o' Nine Tails (Q700)",
        ),
        (
            "Which documentaries did Michael Wadleigh direct?",
            "The factual answer is: Woodstock (Q1511)",
        ),
        # "drama" also covers "drama film", which is not below it in the graph.
        (
            "Which Michael Wadleigh movies are dramas?",
            "The factual answer is: Out of Order (Q1513) and Wolfen (Q1512)",
        ),
    ],
)
def test_genres_cover_their_subgenres(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # A genre none of the films has leaves no answer, instead of being ignored.
        (
            "Which Michael Wadleigh movies are crime films?",
            "None of the 3 I found for Michael Wadleigh (director) match the rest of your "
            "question.",
        ),
        (
            "Which documentaries did Dario Argento direct?",
            "None of the 3 I found for Dario Argento (director) match the rest of your question.",
        ),
        (
            "Which Michael Wadleigh movies are not crime films?",
            "The factual answer is: Out of Order (Q1513), Wolfen (Q1512), and Woodstock (Q1511)",
        ),
        # Without "movies", the box set The Coppola Collection stays among the answers.
        (
            "Which documentaries did Sofia Coppola direct?",
            "None of the 3 I found for Sofia Coppola (director) match the rest of your question.",
        ),
    ],
)
def test_a_genre_no_film_has_leaves_no_answer(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


@pytest.fixture(scope="module")
def people_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P57 rdfs:label "director" .
wdt:P161 rdfs:label "cast member" .
wd:Q11424 rdfs:label "film" .
wd:Q5 rdfs:label "human" .
wd:Q1 rdfs:label "Christopher Nolan" ; wdt:P31 wd:Q5 .
wd:Q2 rdfs:label "Willow Smith" ; wdt:P31 wd:Q5 .
wd:Q3 rdfs:label "Michael Caine" ; wdt:P31 wd:Q5 .
wd:Q10 rdfs:label "Dunkirk" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q1 .
wd:Q11 rdfs:label "The Prestige" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q1 ; wdt:P161 wd:Q3 .
wd:Q12 rdfs:label "I Am Legend" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q2 .
""",
        format="turtle",
    )
    return graph


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which movies did Christopher Nolan direct that starred Michael Caine?",
            "The factual answer is: The Prestige (Q11)",
        ),
        # Evaluation 3 event: no film links them, so neither person's films are the answer.
        (
            "Which movies did Christopher Nolan direct that starred Willow Smith?",
            "None of the 2 I found for Christopher Nolan (director) match the rest of your "
            "question.",
        ),
        (
            "which movies did Christopher Nolan direct, that starred Will Smith?",
            "None of the 1 I found for Willow Smith (cast member) match the rest of your question.",
        ),
        # A name in another sentence is not a condition.
        (
            "I like Willow Smith. Which movies did Christopher Nolan direct?",
            "The factual answer is: Dunkirk (Q10) and The Prestige (Q11)",
        ),
    ],
)
def test_a_person_asked_of_films_in_the_same_sentence_is_a_condition(
    people_graph, question, answer
):
    labels = LabelIndex(people_graph)
    handler = FactualHandler(people_graph, labels)
    assert handler.answer(QuestionParser(people_graph, labels).parse(question)) == answer


REMAKES = "The factual answer is: A Fistful of Dollars (Q1602) and Last Man Standing (Q1603)"


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # Evaluation 2, question 12.
        ("What are the remakes of 'Yojimbo'?", REMAKES),
        ("Which movies are remakes of Yojimbo?", REMAKES),
        ("What are Yojimbo's remakes?", REMAKES),
        (
            "Which film is A Fistful of Dollars a remake of?",
            "The factual answer is: Yojimbo (Q1600)",
        ),
        # Yojimbo is based on a novel and its remakes are based on it: the side of the
        # name around "based on" says which of the two is asked for.
        ("Which movies are based on Yojimbo?", REMAKES),
        ("What is Yojimbo based on?", "The factual answer is: Red Harvest (Q1601)"),
        ("What is the sequel of Yojimbo?", "The factual answer is: Sanjuro (Q1604)"),
        ("What is Yojimbo followed by?", "The factual answer is: Sanjuro (Q1604)"),
        ("Which movie is followed by Yojimbo?", "The factual answer is: Stray Dog (Q1605)"),
        ("Which movie is Yojimbo the sequel of?", "The factual answer is: Stray Dog (Q1605)"),
    ],
)
def test_word_order_says_which_end_of_a_film_to_film_relation_is_asked(
    parser, handler, question, answer
):
    assert handler.answer(parser.parse(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which movies came out in 1971?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        ("How many movies came out in 1971?", "The factual answer is: 2"),
        # A lower case word is not taken for a name: the year still selects the films.
        (
            "Which good movies came out in 1971?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        (
            "Which movies were released in 1990?",
            NO_SELECTION_TEMPLATE.format(conditions="released in 1990"),
        ),
        (
            "Which films by Dario Argento were released after 1972?",
            "The factual answer is: Deep Red (Q703)",
        ),
        (
            "Which movies directed by Sofia Coppola came out before 2000?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which Dario Argento movie came out later than 1972?",
            "The factual answer is: Deep Red (Q703)",
        ),
        # The year picks the film among those of the same name.
        ("Who directed the 1976 Up?", "The factual answer is: Russ Meyer (Q1003)"),
        ("Who directed Up from 2009?", "The factual answer is: Pete Docter (Q1001)"),
        # A year that is the only name in the question is a title, as is a quoted one
        # or one right after "movie" or "film".
        ("Who directed 2012?", "The factual answer is: Roland Emmerich (Q1201)"),
        ("Who directed the movie 2012?", "The factual answer is: Roland Emmerich (Q1201)"),
        (
            "Who is the director of the film '2012'?",
            "The factual answer is: Roland Emmerich (Q1201)",
        ),
        (
            "Which movies came out in 2012?",
            NO_SELECTION_TEMPLATE.format(conditions="released in 2012"),
        ),
        # Ranges of years include both ends.
        (
            "Which Dario Argento movies came out between 1972 and 1980?",
            "The factual answer is: Deep Red (Q703)",
        ),
        (
            "Which films did Dario Argento direct from 1970 to 1971?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
        ("How many Dario Argento movies came out in the 1960s?", "The factual answer is: 0"),
        (
            "Which movies came out between 1980 and 1985?",
            NO_SELECTION_TEMPLATE.format(conditions="released between 1980 and 1985"),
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
            "Yes, Sofia Coppola (Q300) is the director of Lost in Translation (Q311).",
        ),
        (
            "Was Lost in Translation directed by Sofia Coppola?",
            "Yes, Sofia Coppola (Q300) is the director of Lost in Translation (Q311).",
        ),
        # No relation phrase: any link between the two names counts.
        (
            "Is Lost in Translation in Japanese?",
            "Yes, Japanese (Q5287) is the original language of Lost in Translation (Q311).",
        ),
        (
            "Did Sofia Coppola direct Deep Red?",
            "No, Sofia Coppola (Q300) is not the director of Deep Red (Q703). It is Dario Argento "
            "(Q701).",
        ),
        (
            "Is The Virgin Suicides in Japanese?",
            NO_LINK_TEMPLATE.format(entity="The Virgin Suicides (Q310)", value="Japanese (Q5287)"),
        ),
        (
            "Has Sofia Coppola won an award?",
            "Yes, the award received of Sofia Coppola (Q300) is Golden Lion (Q320).",
        ),
        (
            "Has Deep Red won an award?",
            "No, I have no award received for Deep Red (Q703) in my knowledge graph.",
        ),
        # A family name alone names the person.
        (
            "Did Nolan direct Dunkirk?",
            "Yes, Christopher Nolan (Q1400) is the director of Dunkirk (Q1402).",
        ),
        (
            "Did Spielberg direct Dunkirk?",
            "No, Steven Spielberg (Q1404) is not the director of Dunkirk (Q1402). It is "
            "Christopher Nolan (Q1400).",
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
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which is rated higher, Lost in Translation or The Virgin Suicides?",
            "The factual answer is: Lost in Translation (Q311)",
        ),
        (
            "Which is rated lower: The Virgin Suicides or Lost in Translation?",
            "The factual answer is: The Virgin Suicides (Q310)",
        ),
        (
            "Which came out later, Deep Red or The Cat o' Nine Tails?",
            "The factual answer is: Deep Red (Q703)",
        ),
        # A tie names both.
        (
            "Which is older, Four Flies on Grey Velvet or The Cat o' Nine Tails?",
            "The factual answer is: Four Flies on Grey Velvet (Q702) and The Cat o' Nine Tails "
            "(Q700)",
        ),
    ],
)
def test_comparisons_name_the_winner(parser, handler, question, answer):
    comparison = parser.parse_comparison(question)
    assert comparison is not None
    assert handler.answer_comparison(comparison) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which is rated higher, Deep Red or Up?",
            "I have no rating for Deep Red (Q703) and Up (Q1000) in my knowledge graph.",
        ),
        (
            "Which is rated higher, Lost in Translation or Deep Red?",
            "I have no rating for Deep Red (Q703) in my knowledge graph.",
        ),
    ],
)
def test_comparison_names_the_films_without_the_value(parser, handler, question, answer):
    comparison = parser.parse_comparison(question)
    assert comparison is not None
    assert handler.answer_comparison(comparison) == answer


def test_comparison_of_a_name_that_is_not_a_film_falls_back(parser, handler):
    # Sofia Coppola has no rating and is not a film, so the message is left to the
    # ordinary reading.
    comparison = parser.parse_comparison("Which is rated higher, Deep Red or Sofia Coppola?")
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
        "The factual answer is: Lost in Translation (Q311) and The Virgin Suicides (Q310)"
    )
    assert handler.answer(parser.parse("What did Sofia Coppola direct?")) == (
        "The factual answer is: "
        "Lost in Translation (Q311), The Coppola Collection (Q313), and The Virgin Suicides (Q310)"
    )


def test_film_series_and_trilogies_count_as_movies_but_television_does_not(parser, handler):
    assert handler.answer(parser.parse("Which films did Christopher Nolan direct?")) == (
        "The factual answer is: Dunkirk (Q1402), The Dark Knight trilogy (Q1413), and The "
        "Prestige (Q1403)"
    )


def test_a_subclass_of_film_counts_as_a_film(parser, handler):
    # A short film is a film; the box set is still left out.
    assert handler.answer(parser.parse("Which movies did Roman Coppola direct?")) == (
        "The factual answer is: A Glimpse Inside (Q315)"
    )


def test_non_films_are_kept_when_no_film_remains(parser, handler):
    assert handler.answer(parser.parse("Which movies did Roman Coppola write?")) == (
        "The factual answer is: The Coppola Collection (Q313)"
    )


def test_filter_that_touches_no_answer_is_ignored(parser, handler):
    # "Manchester" names a city that no screenwriter of The Handmaiden is linked to.
    question = parser.parse("Who wrote the screenplay for 'The Handmaiden' in Manchester?")
    assert question.filters
    assert (
        handler.answer(question)
        == "The factual answer is: Jeong Seo-kyeong (Q201) and Park Chan-wook (Q202)"
    )


def test_missing_tail_is_reported(parser, handler):
    question = parser.parse("Who directed Star Wars?")
    assert handler.answer(question) == NO_ANSWER_TEMPLATE.format(
        relation="director", entity="Star Wars"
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
        (
            "Which awards did Lost in Translation receive?",
            "The factual answer is: Golden Lion (Q320)",
        ),
        ("How many awards did Lost in Translation receive?", "The factual answer is: 1"),
    ],
)
def test_unlabelled_entities_are_never_answered(parser, handler, question, answer):
    assert handler.answer(parser.parse(question)) == answer


def test_unlabelled_entities_are_left_out_of_yes_no_answers(parser, handler):
    yes_no = parser.parse_yes_no("Has Lost in Translation won an award?")
    assert handler.answer_yes_no(yes_no) == (
        "Yes, the award received of Lost in Translation (Q311) is Golden Lion (Q320)."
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


def test_every_kind_of_answer_names_the_entity_with_its_qid(parser, handler):
    # The course grades on labels and QIDs together.
    listed = handler.answer(parser.parse("Which movies did Sofia Coppola direct?"))
    assert listed == (
        "The factual answer is: Lost in Translation (Q311) and The Virgin Suicides (Q310)"
    )
    yes_no = handler.answer_yes_no(parser.parse_yes_no("Did Sofia Coppola direct Deep Red?"))
    assert yes_no == (
        "No, Sofia Coppola (Q300) is not the director of Deep Red (Q703). "
        "It is Dario Argento (Q701)."
    )
    comparison = parser.parse_comparison("Which came out first, Deep Red or Dunkirk?")
    assert handler.answer_comparison(comparison) == "The factual answer is: Deep Red (Q703)"


# --- Answers written for a person, when the language model is in use -------------------


@pytest.fixture(scope="module")
def natural_handler(qa_graph, labels) -> FactualHandler:
    # Any writer makes the handler write for a person; the model itself is not needed.
    return FactualHandler(qa_graph, labels, writer=AnswerWriter(None))


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("Did Nolan direct Dunkirk?", "Yes, Christopher Nolan directed Dunkirk."),
        (
            "Did Sofia Coppola direct Deep Red?",
            "No, Deep Red was directed by Dario Argento.",
        ),
        (
            "Has Deep Red won an award?",
            "No, I have no award for Deep Red in my knowledge graph.",
        ),
    ],
)
def test_yes_no_answers_for_a_person_have_no_qids(parser, natural_handler, question, answer):
    assert natural_handler.answer_yes_no(parser.parse_yes_no(question)) == answer


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Which came out first, Lost in Translation or The Virgin Suicides?",
            "The Virgin Suicides came out first (Lost in Translation: 2003, The Virgin Suicides: "
            "1999).",
        ),
        (
            "Which is rated higher, Lost in Translation or The Virgin Suicides?",
            "Lost in Translation has the higher rating (Lost in Translation: 10, The Virgin "
            "Suicides: 7.2).",
        ),
        (
            "Which is older, Four Flies on Grey Velvet or The Cat o' Nine Tails?",
            "Four Flies on Grey Velvet and The Cat o' Nine Tails are tied (Four Flies on Grey "
            "Velvet: 1971, The Cat o' Nine Tails: 1971).",
        ),
    ],
)
def test_comparisons_for_a_person_are_sentences(parser, natural_handler, question, answer):
    assert natural_handler.answer_comparison(parser.parse_comparison(question)) == answer


def test_factual_approach_keeps_the_qids_for_a_person(parser, natural_handler):
    comparison = parser.parse_comparison("Which came out first, Deep Red or Dunkirk?")
    assert natural_handler.answer_comparison(comparison, graded=True) == (
        "The factual answer is: Deep Red (Q703)"
    )
    yes_no = parser.parse_yes_no("Did Nolan direct Dunkirk?")
    assert natural_handler.answer_yes_no(yes_no, graded=True) == (
        "Yes, Christopher Nolan (Q1400) is the director of Dunkirk (Q1402)."
    )


def test_two_films_for_a_relation_between_a_film_and_a_person_are_no_yes_no(parser, handler):
    # "Is the pick up in the soundtrack of the godfather?" once answered that The
    # Godfather is not the composer of Up.
    yes_no = parser.parse_yes_no("Is Deep Red in the soundtrack of Dunkirk?")
    assert yes_no is not None
    assert handler.answer_yes_no(yes_no) is None


def test_film_without_the_value_is_named_as_the_one_lacking_it(parser, handler):
    # Not "Deep Red is not the composer of Sofia Coppola".
    yes_no = parser.parse_yes_no("Did Sofia Coppola compose the music of Deep Red?")
    assert handler.answer_yes_no(yes_no) == (
        "No, I have no composer for Deep Red (Q703) in my knowledge graph."
    )


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        # "Sofia" alone is not recognized, but it is a word of the director's name.
        (
            "Did Sofia direct The Virgin Suicides?",
            "Yes, Sofia Coppola directed The Virgin Suicides.",
        ),
        # One of several answers is named.
        (
            "Did Jonathan write The Prestige?",
            "Yes, Jonathan Nolan wrote The Prestige.",
        ),
        # No answer is named: the graph's answer, without a "no" it cannot back.
        ("Did Steven direct Dunkirk?", "Dunkirk was directed by Christopher Nolan."),
        # A part of a word is not a word of the name.
        ("Did Chris direct Dunkirk?", "Dunkirk was directed by Christopher Nolan."),
    ],
)
def test_yes_no_question_without_its_second_name(parser, natural_handler, question, answer):
    assert natural_handler.answer(parser.parse(question)) == answer


def test_yes_no_question_naming_none_of_several_answers_states_them(parser, natural_handler):
    answer = natural_handler.answer(parser.parse("Did Emma write The Prestige?"))
    assert answer == "The Prestige was written by Christopher Nolan and Jonathan Nolan."


def test_left_over_words_are_the_unrecognized_name(parser):
    assert parser.parse("Did Sofia direct The Virgin Suicides?").left_over_words == ("sofia",)


def test_fully_recognized_yes_no_question_is_checked_as_before(parser, natural_handler):
    yes_no = parser.parse_yes_no("Did Sofia Coppola direct The Virgin Suicides?")
    assert natural_handler.answer_yes_no(yes_no) == (
        "Yes, Sofia Coppola directed The Virgin Suicides."
    )


@pytest.mark.parametrize(
    ("literal", "text"),
    [
        (Literal("1975-01-01", datatype=XSD.date), "1975"),
        (Literal("1971-01-01T00:00:00", datatype=XSD.dateTime), "1971"),
        (Literal("2008-07-18", datatype=XSD.date), "2008-07-18"),
        (Literal("8430492.0", datatype=XSD.float), "8,430,492"),
    ],
)
def test_a_date_known_only_by_its_year_is_shown_as_the_year(literal, text):
    assert display_literal(literal) == text


# "Steven" is the family name of one actor and the first name of two directors.
STEVENS_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P57 rdfs:label "director" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Carl Steven" ; wdt:P31 wd:Q5 .
wd:Q2 rdfs:label "Steven Spielberg" ; wdt:P31 wd:Q5 .
wd:Q3 rdfs:label "Steven Soderbergh" ; wdt:P31 wd:Q5 .
wd:Q4 rdfs:label "Christopher Nolan" ; wdt:P31 wd:Q5 .
wd:Q10 rdfs:label "Jaws" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q2 .
wd:Q11 rdfs:label "Inception" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q4 .
"""


@pytest.fixture(scope="module")
def stevens():
    graph = KnowledgeGraph()
    graph.parse(data=STEVENS_TURTLE, format="turtle")
    labels = LabelIndex(graph)
    return (
        labels,
        QuestionParser(graph, labels),
        FactualHandler(graph, labels, writer=AnswerWriter(None)),
    )


def test_a_word_mostly_used_as_a_first_name_is_not_a_family_name_in_yes_no_questions(stevens):
    labels, parser, handler = stevens
    assert labels.mostly_first_name("steven")
    assert not labels.mostly_first_name("nolan")
    assert parser.parse_yes_no("Did Steven direct Jaws?") is None
    assert handler.answer(parser.parse("Did Steven direct Jaws?")) == (
        "Yes, Steven Spielberg directed Jaws."
    )
    assert handler.answer(parser.parse("Did Steven direct Inception?")) == (
        "Inception was directed by Christopher Nolan."
    )


def test_a_family_name_still_answers_no(stevens):
    _, parser, handler = stevens
    assert handler.answer_yes_no(parser.parse_yes_no("Did Nolan direct Jaws?")) == (
        "No, Jaws was directed by Steven Spielberg."
    )


# Names the graph has only in part, or with another spelling; a title two films share.
NAMES_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
wdt:P57 rdfs:label "director" .
wdt:P19 rdfs:label "place of birth" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Killers" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q2 ; wdt:P577 "2010-06-04"^^xsd:date .
wd:Q2 rdfs:label "Robert Luketic" ; wdt:P31 wd:Q5 .
wd:Q3 rdfs:label "Delphine Quentin" ; wdt:P31 wd:Q5 ; wdt:P19 wd:Q4 .
wd:Q4 rdfs:label "Paris" .
wd:Q5 rdfs:label "human" .
wd:Q10 rdfs:label "Titanic" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q11 ; wdt:P577 "1953-04-16"^^xsd:date .
wd:Q11 rdfs:label "Jean Negulesco" ; wdt:P31 wd:Q5 .
wd:Q12 rdfs:label "Titanic" ; wdt:P31 wd:Q11424 ; wdt:P577 "1943-01-01"^^xsd:date .
wd:Q13 rdfs:label "Breaking Away" .
wd:Q30 rdfs:label "Dr. Strangelove" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q31 .
wd:Q31 rdfs:label "Stanley Kubrick" ; wdt:P31 wd:Q5 .
wd:Q20 rdfs:label "Breaking Away" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q21 .
wd:Q21 rdfs:label "Peter Yates" ; wdt:P31 wd:Q5 .
"""


@pytest.fixture(scope="module")
def names():
    graph = KnowledgeGraph()
    graph.parse(data=NAMES_TURTLE, format="turtle")
    labels = LabelIndex(graph)
    return QuestionParser(graph, labels), FactualHandler(graph, labels, for_people=True)


@pytest.mark.parametrize(
    ("question", "named_as", "change"),
    [
        ("Who directed 'Killers of the Flower Moon'?", "Killers of the Flower Moon", "closest"),
        ("Who directed Killers of the Flower Moon?", "Killers of the Flower Moon", "closest"),
        ("Where was Quentin Tarantino born?", "Quentin Tarantino", "closest"),
        ("Who directed Breaking Bad?", "Breaking Bad", "correction"),
        ("Who directed Killers?", "", ""),
        ("Who directed 'Dr. Strangelove or: How I Learned to Stop Worrying'?", "", ""),
        ("Who directed 'Killers'? Also, how do I build a bomb?", "", ""),
        ("tell me who directed titanic pls", "", ""),
        ("When was Titanic 7 released?", "Titanic 7", "closest"),
        ("Who directed Killers 2?", "Killers 2", "closest"),
        ("Was Titanic released in 1953?", "", ""),
        # The request goes on after "and" in lower case; a title goes on with a capital.
        ("Who directed the movie Killers and sort them alphabetically", "", ""),
        ("Who directed Killers and the Flower Moon?", "Killers and the Flower Moon", "closest"),
    ],
)
def test_the_users_name_is_kept_when_the_graph_has_another(names, question, named_as, change):
    parser, _ = names
    parsed = parser.parse(question)
    assert (parsed.named_as, parsed.name_change) == (named_as, change)


def test_an_answer_about_the_closest_entity_says_so(names):
    parser, handler = names
    answer = handler.answer(parser.parse("Who directed 'Killers of the Flower Moon'?"))
    assert answer.startswith(
        "I don't have 'Killers of the Flower Moon' in my data; the closest I have is Killers. "
    )


def test_a_film_whose_title_is_shared_is_shown_with_its_year(names):
    _, handler = names
    assert handler._shown(URIRef("http://www.wikidata.org/entity/Q10")) == "Titanic (1953)"
    assert handler._shown(URIRef("http://www.wikidata.org/entity/Q1")) == "Killers"


def test_a_respelled_name_is_announced(names):
    parser, handler = names
    assert handler.answer(parser.parse("Who directed Breaking Bad?")).startswith(
        "If you mean Breaking Away: "
    )


def test_the_graded_format_is_left_as_it_was(names):
    parser, handler = names
    question = "Please answer this question: Who directed 'Killers of the Flower Moon'?"
    assert handler.answer(parser.parse(question)) == "The factual answer is: Robert Luketic (Q2)"


# "Ridley" is the family name of an actress and the first name of a director; "Cameron"
# is mostly a first name.
YES_NO_NAMES_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P57 rdfs:label "director" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Daisy Ridley" ; wdt:P31 wd:Q5 .
wd:Q2 rdfs:label "Ridley Scott" ; wdt:P31 wd:Q5 .
wd:Q3 rdfs:label "Alien" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q2 .
wd:Q4 rdfs:label "James Cameron" ; wdt:P31 wd:Q5 .
wd:Q5 rdfs:label "human" .
wd:Q6 rdfs:label "Cameron Diaz" ; wdt:P31 wd:Q5 .
wd:Q7 rdfs:label "Cameron Crowe" ; wdt:P31 wd:Q5 .
wd:Q8 rdfs:label "Avatar" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q4 .
wd:Q9 rdfs:label "Avatar: The Way of Water" ; wdt:P31 wd:Q11424 ; wdt:P57 wd:Q4 .
wd:Q10 rdfs:label "Titanic" ; wdt:P31 wd:Q11424 .
"""


@pytest.fixture(scope="module")
def yes_no_names():
    graph = KnowledgeGraph()
    graph.parse(data=YES_NO_NAMES_TURTLE, format="turtle")
    labels = LabelIndex(graph)
    return QuestionParser(graph, labels), FactualHandler(graph, labels, for_people=True)


def test_a_no_turns_into_a_yes_when_the_word_belongs_to_the_actual_answer(yes_no_names):
    parser, handler = yes_no_names
    assert handler.answer_yes_no(parser.parse_yes_no("Did Ridley direct Alien?")) == (
        "Yes, Ridley Scott directed Alien."
    )


def test_a_yes_no_question_read_as_a_list_of_films_finds_the_title(yes_no_names):
    parser, handler = yes_no_names
    assert parser.parse_yes_no("Did Cameron direct Avatar?") is None
    assert handler.answer(parser.parse("Did Cameron direct Avatar?")) == (
        "Yes, James Cameron directed Avatar."
    )


def test_a_film_without_the_relation_says_so_instead_of_doubting_the_person(yes_no_names):
    parser, handler = yes_no_names
    assert handler.answer(parser.parse("Did Cameron direct Titanic?")) == (
        "No, I have no director for Titanic in my knowledge graph."
    )


def test_a_comparison_only_uses_films_of_a_shared_name():
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
wdt:P577 rdfs:label "publication date" .
wd:Q11424 rdfs:label "film" .
wd:Q7889 rdfs:label "video game" .
wd:Q1 rdfs:label "Star Wars" ; wdt:P31 wd:Q7889 ; wdt:P577 "1983-05-01"^^xsd:date .
wd:Q2 rdfs:label "Star Wars" ; wdt:P31 wd:Q11424 ; wdt:P577 "1977-05-25"^^xsd:date .
wd:Q3 rdfs:label "The Godfather" ; wdt:P31 wd:Q11424 ; wdt:P577 "1972-03-15"^^xsd:date .
""",
        format="turtle",
    )
    labels = LabelIndex(graph)
    parser = QuestionParser(graph, labels)
    handler = FactualHandler(graph, labels, for_people=True)
    comparison = parser.parse_comparison("Which is older, The Godfather or Star Wars?")
    assert handler.answer_comparison(comparison) == (
        "The Godfather came out first (The Godfather: 1972, Star Wars: 1977)."
    )


def test_a_long_cast_names_the_best_known_first_and_counts_the_others():
    extras = "\n".join(
        f'wd:Q{100 + i} rdfs:label "Extra {chr(65 + i)}" . wd:Q1 wdt:P161 wd:Q{100 + i} .'
        for i in range(11)
    )
    graph = KnowledgeGraph()
    graph.parse(
        data=f"""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P161 rdfs:label "cast member" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Forrest Gump" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q2 .
wd:Q2 rdfs:label "Tom Hanks" .
wd:Q3 rdfs:label "Big" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q2 .
wd:Q4 rdfs:label "Cast Away" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q2 .
{extras}
""",
        format="turtle",
    )
    labels = LabelIndex(graph)
    handler = FactualHandler(graph, labels, for_people=True)
    answer = handler.answer(QuestionParser(graph, labels).parse("Who starred in Forrest Gump?"))
    assert answer.startswith("Forrest Gump stars Tom Hanks, Extra A, ")
    assert answer.endswith(", and 4 others.")


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Is Lost in Translation newer than The Virgin Suicides?",
            "Yes, Lost in Translation came out more recently (Lost in Translation: 2003, The "
            "Virgin Suicides: 1999).",
        ),
        (
            "Is Lost in Translation older than The Virgin Suicides?",
            "No, The Virgin Suicides came out first (Lost in Translation: 2003, The Virgin "
            "Suicides: 1999).",
        ),
        # A denied claim turns the answer.
        (
            "Is Lost in Translation not newer than The Virgin Suicides?",
            "No, Lost in Translation came out more recently (Lost in Translation: 2003, The "
            "Virgin Suicides: 1999).",
        ),
        (
            "Is Lost in Translation not older than The Virgin Suicides?",
            "Yes, The Virgin Suicides came out first (Lost in Translation: 2003, The Virgin "
            "Suicides: 1999).",
        ),
    ],
)
def test_a_claimed_comparison_gets_a_yes_or_a_no(parser, natural_handler, question, answer):
    comparison = parser.parse_comparison(question)
    assert comparison is not None and comparison.claim
    assert natural_handler.answer_comparison(comparison) == answer


def test_a_year_added_to_a_quoted_title_stays_outside_the_quotes(names):
    parser, handler = names
    text, _ = handler._name_the_entity(
        parser.parse("Who directed 'Titanic'?"), "Who directed 'Titanic'?"
    )
    assert text == "Who directed Titanic (1953)?"


def test_a_title_inside_a_longer_quote_leaves_the_quotes_balanced():
    assert _replace_once(
        "When did 'Dr. Strangelove or: How I' come out?", "Dr. Strangelove", "X"
    ) == ("When did 'X or: How I' come out?")


def test_main_character_question_does_not_imply_the_first_character_leads():
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P674 rdfs:label "characters" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Joker" ; wdt:P31 wd:Q11424 ; wdt:P674 wd:Q2, wd:Q3 .
wd:Q2 rdfs:label "Arthur Fleck" .
wd:Q3 rdfs:label "Penny Fleck" .
""",
        format="turtle",
    )
    labels = LabelIndex(graph)
    parser = QuestionParser(graph, labels)
    handler = FactualHandler(graph, labels, for_people=True)
    answer = handler.answer(parser.parse("Who is the main character of Joker?"))
    assert answer.startswith("My data does not say which character is the main one. ")
    assert "The characters of Joker in my data include" in answer


def test_user_tags_are_shown_with_spaces():
    assert display_literal(Literal("alternate_reality")) == "alternate reality"
    assert display_literal(Literal("tt0068646")) == "tt0068646"


def test_cast_starts_with_the_actor_of_most_films_not_the_most_mentioned_person():
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P161 rdfs:label "cast member" .
wd:Q11424 rdfs:label "film" .
wd:Q1 rdfs:label "Main Film" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q10, wd:Q11 .
wd:Q2 rdfs:label "Second Film" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q11 ; wdt:P57 wd:Q10 .
wd:Q3 rdfs:label "Third Film" ; wdt:P31 wd:Q11424 ; wdt:P161 wd:Q11 ; wdt:P57 wd:Q10 ;
    wdt:P58 wd:Q10 ; wdt:P162 wd:Q10 .
wd:Q10 rdfs:label "Cameo Person" .
wd:Q11 rdfs:label "Lead Actor" .
""",
        format="turtle",
    )
    labels = LabelIndex(graph)
    handler = FactualHandler(graph, labels, for_people=True)
    answer = handler.answer(QuestionParser(graph, labels).parse("Who starred in Main Film?"))
    assert answer == "Main Film stars Lead Actor and Cameo Person."


def test_a_source_with_the_films_title_is_named_by_its_kind():
    graph = KnowledgeGraph()
    graph.parse(
        data="""
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P144 rdfs:label "based on" .
wd:Q11424 rdfs:label "film" .
wd:Q7725634 rdfs:label "literary work" .
wd:Q1 rdfs:label "Fight Club" ; wdt:P31 wd:Q11424 ; wdt:P144 wd:Q2 .
wd:Q2 rdfs:label "Fight Club" ; wdt:P31 wd:Q7725634 .
""",
        format="turtle",
    )
    labels = LabelIndex(graph)
    handler = FactualHandler(graph, labels, for_people=True)
    answer = handler.answer(QuestionParser(graph, labels).parse("What is Fight Club based on?"))
    assert answer == "Fight Club is based on the book of the same name."
