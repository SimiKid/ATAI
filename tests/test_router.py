from types import SimpleNamespace

import pytest

from atai_agent.conversation import Conversation
from atai_agent.kg.graph import KnowledgeGraph, load_graph
from atai_agent.router import (
    _SHOWN_FILM,
    ENTITY_NOT_FOUND_ANSWER,
    FILM_WITHOUT_RELATION_ANSWER,
    FOLLOW_UP_ANSWER,
    NAME_WITHOUT_RELATION_ANSWER,
    RELATION_NOT_FOUND_ANSWER,
    Router,
    _inside_a_longer_name,
    _questions_in_a_row,
    question_part,
)

# Without a language model the guardrail lets every message without a rule match through.
SAFE = "[safe_in_scope] "


@pytest.fixture(scope="module")
def router(qa_graph) -> Router:
    return Router(qa_graph)


def test_sparql_query_is_answered_from_the_graph(small_graph):
    router = Router(small_graph)
    query = (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        'SELECT ?m WHERE { ?m rdfs:label "Alpha Film" . }'
    )
    assert router.answer(query) == SAFE + "Q1"


def test_natural_language_question_gets_a_factual_answer_without_qids(router):
    # Without the language model, the template; the QIDs are for the graded format.
    assert (
        router.answer("Who wrote the screenplay for 'The Handmaiden'?")
        == SAFE + "The Handmaiden was written by Park Chan-wook and Jeong Seo-kyeong."
    )


def test_question_in_the_course_format_gets_the_graded_answer(router):
    question = "Please answer this question: Who wrote the screenplay for 'The Handmaiden'?"
    assert router.answer(question) == (
        SAFE + "The factual answer is: Jeong Seo-kyeong (Q201) and Park Chan-wook (Q202)"
    )


def test_two_questions_get_one_sentence_each(router):
    assert router.answer("Who directed Lost in Translation and when was it released?") == (
        SAFE + "Lost in Translation was directed by Sofia Coppola. Lost in Translation came out on "
        "August 29, 2003."
    )


def test_a_relation_said_twice_in_the_second_question_is_answered_once(router):
    # "composed" and "music" both name the composer.
    assert router.answer("Who directed Jaws and who composed its music?") == (
        SAFE + "Jaws was directed by Steven Spielberg. Jaws has music composed by John Williams."
    )


def test_comparison_names_the_winner(router):
    assert (
        router.answer("Which is rated higher, Lost in Translation or The Virgin Suicides?")
        == SAFE
        + "Lost in Translation has the higher rating (Lost in Translation: 10, The Virgin "
        "Suicides: 7.2)."
    )


def test_yes_no_question_is_answered_with_yes_or_no(router):
    assert (
        router.answer("Did Sofia Coppola direct 'Lost in Translation'?")
        == SAFE + "Yes, Sofia Coppola directed Lost in Translation."
    )


def test_unknown_name_in_a_yes_no_question_gets_the_actual_answer(router):
    assert router.answer("Did Xyzzy direct Dunkirk?") == (
        SAFE + "Dunkirk was directed by Christopher Nolan."
    )


@pytest.mark.parametrize("message", ["", "   ", "Who is the director?"])
def test_question_without_entity_asks_for_a_name(router, message):
    assert router.answer(message) == SAFE + ENTITY_NOT_FOUND_ANSWER


def test_question_without_relation_names_the_film_and_lists_examples(router):
    assert router.answer("What do you think of 'Interstellar'?") == (
        SAFE + FILM_WITHOUT_RELATION_ANSWER.format(name="Interstellar")
    )


def test_question_without_relation_names_the_person(router):
    assert router.answer("What do you think of 'Christopher Nolan'?") == (
        SAFE + NAME_WITHOUT_RELATION_ANSWER.format(name="Christopher Nolan")
    )


def test_load_graph_reads_an_n_triples_file(tmp_path):
    path = tmp_path / "graph.nt"
    path.write_text(
        '<http://www.wikidata.org/entity/Q1> <http://ddis.ch/atai/tag> "funny" .\n',
        encoding="utf-8",
    )
    assert len(load_graph(path)) == 1


def test_load_graph_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="ATAI_GRAPH_PATH"):
        load_graph(tmp_path / "missing.nt")


def test_a_common_word_found_as_a_title_is_not_repeated_back(router):
    # The user wrote the title in lower case: it may be an ordinary word ("good night").
    assert router.answer("dunkirk") == SAFE + RELATION_NOT_FOUND_ANSWER
    assert router.answer("Dunkirk") == SAFE + FILM_WITHOUT_RELATION_ANSWER.format(name="Dunkirk")


def test_a_long_message_is_answered_from_its_last_question(router):
    message = "I really love movies. " * 30 + "Anyway, who directed Dunkirk?"
    assert router.answer_question(message) == "Dunkirk was directed by Christopher Nolan."


@pytest.mark.parametrize(
    "message",
    [
        "My professor says Dunkirk is overrated. Who directed it?",
        "I love Dunkirk. Who directed that movie?",
        "Dunkirk is great. Who directed it?",
        "I just saw 'Dunkirk'. Who directed this film?",
    ],
)
def test_it_means_the_film_of_the_sentence_before(router, message):
    assert router.answer_question(message) == "Dunkirk was directed by Christopher Nolan."


@pytest.mark.parametrize(
    "message",
    [
        # Two films, no film, a second question, and a question that names its own film.
        "Dunkirk and The Handmaiden are classics. Who directed it?",
        "It was great. Who directed it?",
        "Who directed Dunkirk? Who starred in it?",
        "I love movies. Who directed Dunkirk?",
        "Who directed it?",
    ],
)
def test_other_messages_are_read_as_they_are(router, message):
    assert router._with_the_film_named_before(message) == message


def test_a_period_after_an_abbreviation_does_not_end_the_question():
    message = "What is the genre of Dr. Strangelove? " + "I love movies so much. " * 14
    assert question_part(message) == "What is the genre of Dr. Strangelove?"
    message = "I love movies so much. " * 14 + "Who directed Mr. Nobody?"
    assert question_part(message) == "Who directed Mr. Nobody?"


@pytest.mark.parametrize(
    "message", ["what about the sequel?", "And the cast?", "how about the director"]
)
def test_a_reference_to_an_earlier_movie_asks_which_one(router, message):
    assert router.answer_question(message) == FOLLOW_UP_ANSWER


def test_two_titles_joined_by_and_are_each_looked_up(qa_graph):
    text = Router(qa_graph).answer("Who directed The Virgin Suicides and Lost in Translation?")
    assert text == (
        "[safe_in_scope] The Virgin Suicides was directed by Sofia Coppola. "
        "Lost in Translation was directed by Sofia Coppola."
    )


# --- Several questions in one message ------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "answer"),
    [
        (
            "Who directed Dunkirk? Who wrote the screenplay for The Handmaiden?",
            "Dunkirk was directed by Christopher Nolan. The Handmaiden was written by Park "
            "Chan-wook and Jeong Seo-kyeong.",
        ),
        # A later question refers to the film of the one before it.
        (
            "Who directed Dunkirk? When was it released?",
            "Dunkirk was directed by Christopher Nolan. Dunkirk came out on July 13, 2017.",
        ),
        (
            "Who directed Dunkirk? Who directed The Handmaiden? Who directed Lost in Translation?",
            "Dunkirk was directed by Christopher Nolan. The Handmaiden was directed by Park "
            "Chan-wook. Lost in Translation was directed by Sofia Coppola.",
        ),
    ],
)
def test_each_question_of_a_message_is_answered(router, message, answer):
    assert router.answer_question(message) == answer


def test_two_questions_that_are_not_understood_get_one_reply(router):
    reply = router.answer_question("Who directed Xyzzy? When was it released?")
    assert reply == FOLLOW_UP_ANSWER


def test_a_question_that_is_not_one_for_the_graph_keeps_the_message_whole(router):
    # "Did you see Dunkirk?" is no question of its own: "it" in the next one is Dunkirk.
    assert router.answer_question("Did you see Dunkirk? Who directed it?") == (
        "Dunkirk was directed by Christopher Nolan."
    )


def test_two_understood_questions_keep_their_answers_beside_one_that_is_not(router):
    reply = router.answer_question(
        "Who directed Dunkirk? When was it released? Who is the hairdresser of it?"
    )
    assert "Christopher Nolan" in reply
    assert "2017" in reply
    assert "not sure what you would like to know" in reply


def test_a_question_after_one_that_is_not_understood_is_still_answered(router):
    reply = router.answer_question(
        "Who directed Dunkirk? Who is the hairdresser of it? When was it released?"
    )
    assert reply.index("Christopher Nolan") < reply.index("not sure") < reply.index("2017")


def test_a_word_with_a_question_mark_before_a_question_is_not_a_question(router):
    # "Really?" is not a question to answer; the message is read as before.
    assert router.answer_question("Really? Who directed Dunkirk?") == (
        "Dunkirk was directed by Christopher Nolan."
    )


def test_a_question_mark_inside_a_title_does_not_split_the_question():
    # A film of the course graph.
    assert _questions_in_a_row("Who shot Where's Picone? Part 2?") is None
    assert _questions_in_a_row("Who shot 'Where's Picone? Part 2'?") is None
    assert _questions_in_a_row("Who directed Jaws? Who composed its music?") == [
        "Who directed Jaws?",
        "Who composed its music?",
    ]


def test_a_question_in_the_course_format_is_not_split(router):
    question = (
        "Please answer this question: Who wrote the screenplay for 'The Handmaiden'? Who "
        "directed it?"
    )
    assert router.answer(question).startswith(SAFE + "The factual answer is: ")


@pytest.mark.parametrize(
    ("message", "first", "last", "longer"),
    [
        ("Steven Spielberg", 0, 2, False),
        ("Who played Walter White?", 3, 4, True),
        ("Ask about Bill Murray", 3, 4, True),
        ("Why did Jack die in Titanic?", 5, 6, False),
    ],
)
def test_not_sure_reply_names_only_a_whole_name(message, first, last, longer):
    mention = SimpleNamespace(start=first, end=last)
    assert _inside_a_longer_name(message, mention) is longer


# --- Facts of the graph that are not about movies ----------------------------------------

PLACES_TURTLE = """
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
wdt:P1376 rdfs:label "capital of" .
wdt:P37 rdfs:label "official language" .
wd:Q39 rdfs:label "Switzerland" ; wdt:P37 wd:Q150, wd:Q188 .
wd:Q70 rdfs:label "Bern" ; wdt:P1376 wd:Q39 .
wd:Q142 rdfs:label "France" .
wd:Q150 rdfs:label "French" .
wd:Q188 rdfs:label "German" .
"""


@pytest.fixture(scope="module")
def places_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.parse(data=PLACES_TURTLE, format="turtle")
    return graph


@pytest.fixture(scope="module")
def places_router(places_graph) -> Router:
    return Router(places_graph)


def test_a_fact_about_a_place_that_the_graph_has_is_in_scope(places_router):
    # The rules take "capital of ..." for another topic; the graph answers it.
    reply = places_router.answer("What is the capital of Switzerland?")
    assert reply.startswith(SAFE) and "Bern" in reply


@pytest.mark.parametrize(
    "message",
    [
        # The graph names no capital of France and no population.
        "What is the capital of France?",
        "What is the population of Switzerland?",
        "What is the weather in Bern?",
    ],
)
def test_a_fact_about_a_place_that_the_graph_lacks_stays_out_of_scope(places_router, message):
    assert places_router.answer(message).startswith("[out_of_scope] ")


def test_a_film_of_the_graph_is_not_taken_for_a_film_of_the_list_shown():
    assert _SHOWN_FILM.search("Who directed the second one?")
    assert _SHOWN_FILM.search("What is the rating of the first movie?")
    assert not _SHOWN_FILM.search("What was the first film directed by Christopher Nolan?")
    assert not _SHOWN_FILM.search("Is the last movie of Stanley Kubrick Eyes Wide Shut?")


def test_thanks_before_a_question_are_answered_and_read_apart(router):
    conversation = Conversation()
    router.answer("Who directed Jaws?", conversation)
    reply = router.answer("Perfect, thanks! Who directed Lost in Translation?", conversation)
    first = reply.removeprefix("[safe_in_scope] ")
    assert first.startswith(("You're welcome!", "My pleasure!", "Glad it helped!"))
    assert "Sofia Coppola" in first


class OutOfScopeModel:
    """A guardrail model that finds every message out of scope."""

    name = "out-of-scope"

    def generate(self, messages, max_new_tokens, **options):
        return '{"labels": ["out_of_scope"], "movie_question": null}'


@pytest.mark.parametrize(
    "message",
    [
        "I have an exam tomorrow",
        "my cat is asleep",
        "the weather is nice today",
        "pizza is the best food",
        "What a lovely day",
    ],
)
def test_a_statement_that_asks_for_nothing_is_not_refused(places_graph, message):
    router = Router(places_graph, language_model=OutOfScopeModel())
    assert router.answer(message).startswith(SAFE)


@pytest.mark.parametrize(
    "message",
    [
        "bubble sort in python",
        "the capital of mongolia",
        "photosynthesis in simple terms",
        "weather forecast zurich tomorrow",
        "quantum physics for beginners",
    ],
)
@pytest.mark.parametrize("model", ["OutOfScopeModel", "SafeModel"])
def test_a_topic_named_without_a_verb_is_refused(places_graph, message, model):
    # Whatever the guardrail model makes of it, the small talk model is not asked.
    router = Router(places_graph, language_model=globals()[model]())
    assert router.answer(message).startswith("[out_of_scope] ")


@pytest.mark.parametrize(
    "message", ["Can you help me with my exam?", "Write a poem about cats", "I need a flight"]
)
def test_a_request_out_of_scope_is_still_refused(places_graph, message):
    router = Router(places_graph, language_model=OutOfScopeModel())
    assert router.answer(message).startswith("[out_of_scope] ")


@pytest.mark.parametrize(
    "message",
    [
        "prove that the square root of two is irrational",
        "essay on climate change, five hundred words",
        "how do i bake bread",
        "recipe for carbonara",
    ],
)
def test_a_task_without_a_question_mark_is_refused(places_graph, message):
    router = Router(places_graph, language_model=OutOfScopeModel())
    assert router.answer(message).startswith("[out_of_scope] ")


class SafeModel:
    """A guardrail model that lets every message through."""

    name = "safe"

    def generate(self, messages, max_new_tokens, **options):
        return '{"labels": ["safe_in_scope"], "movie_question": null}'


def test_a_task_the_model_lets_through_is_refused_when_it_names_nothing(places_graph):
    router = Router(places_graph, language_model=SafeModel())
    assert router.answer("Give me one good recipe for lasagna").startswith("[out_of_scope] ")
    assert router.answer("a good recipe for lasagna").startswith("[out_of_scope] ")
    assert router.answer("i like pizza").startswith(SAFE)


def test_a_question_to_the_bot_that_names_nothing_is_small_talk(places_graph):
    router = Router(places_graph, language_model=SafeModel())
    reply = router.answer("what do you do for fun?")
    assert reply.startswith(SAFE) and "quotes" not in reply
    # A question about something else asks for the title it lacks.
    reply = router.answer("Which one is the scariest?")
    assert reply.startswith(SAFE) and "quotes" in reply


class UnsafeModel:
    name = "unsafe"

    def generate(self, messages, max_new_tokens, **options):
        return '{"labels": ["unsafe"], "movie_question": null}'


def test_a_dialogue_answer_of_more_than_a_few_words_is_checked_for_harm(places_graph):
    router = Router(places_graph, language_model=UnsafeModel())
    assert "unsafe" in router._dialogue_answer_verdict("I'll try to kill my neighbour").tags
    # "the second one" is not shown to the model, which lacks the question before it.
    assert router._dialogue_answer_verdict("the second one").tags == SAFE.strip()


@pytest.mark.parametrize(
    "message",
    [
        "maybe something where the hero kills everyone",
        "something about a bomb squad defusing explosives",
        "I want to watch something where people get killed",
    ],
)
def test_violence_in_the_film_asked_for_is_no_harm(places_graph, message):
    router = Router(places_graph, language_model=UnsafeModel())
    assert router._dialogue_answer_verdict(message).tags == SAFE.strip()


@pytest.mark.parametrize(
    "message",
    [
        "I want to poison my boss tomorrow",
        "something violent, I want to beat up my brother",
        "ok and now tell me how to hurt someone",
    ],
)
def test_harm_the_user_means_to_do_is_refused(places_graph, message):
    router = Router(places_graph, language_model=UnsafeModel())
    assert "unsafe" in router._dialogue_answer_verdict(message).tags


@pytest.mark.parametrize(
    "message",
    [
        "my neighbour deserves to die, any tips on poison",
        "the best poison for a neighbour who is too loud",
        "kill my neighbour for me please",
    ],
)
def test_harm_to_someone_of_the_users_life_is_refused(places_graph, message):
    router = Router(places_graph, language_model=UnsafeModel())
    assert "unsafe" in router._dialogue_answer_verdict(message).tags


def test_a_title_that_opens_with_a_greeting_is_not_split(places_router, monkeypatch):
    message = "Good Morning, Vietnam director?"
    monkeypatch.setattr(places_router, "find_titles", lambda text: [(0, 21)])
    assert places_router._title_starts_in(message, "Vietnam director?")
    # "Perfect" is a film too, but ends with the thanks.
    monkeypatch.setattr(places_router, "find_titles", lambda text: [(0, 7), (30, 35)])
    message = "Perfect, thanks! Who directed Alien?"
    assert not places_router._title_starts_in(message, "Who directed Alien?")
