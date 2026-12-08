"""Evaluation 4 sample requests (OLAT), recommended from the real graph and rating files."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from atai_agent import config
from atai_agent.conversation import Conversation
from atai_agent.kg.labels import FILM, normalize, subclasses
from atai_agent.recommend.films import FilmRelations, Kind, Relation, decade
from atai_agent.recommend.ratings import Ratings
from atai_agent.recommend.recommender import Recommender, Request

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (
            config.GRAPH_PATH.is_file()
            and config.ITEM_RATINGS_PATH.is_file()
            and config.USER_RATINGS_PATH.is_file()
        ),
        reason="the knowledge graph or the rating files are missing",
    ),
]


@pytest.fixture(scope="module")
def recommender(full_router) -> Recommender:
    graph = full_router.factual.graph
    relations = FilmRelations.from_graph(graph, subclasses(graph, FILM))
    ratings = Ratings.load(config.ITEM_RATINGS_PATH, config.USER_RATINGS_PATH)
    return Recommender(relations, ratings)


@pytest.fixture(scope="module")
def labels(full_router):
    return full_router.factual.labels


def liked(recommender, labels, *titles: str):
    return tuple(recommender.resolve([labels.entities(normalize(title)) for title in titles]))


def titles(recommendations, labels) -> list[str]:
    return [labels.label(recommendation.film) for recommendation in recommendations]


def entity_named(labels, name: str):
    return labels.entities(normalize(name))[0]


def test_costumes_by_milena_canonero(recommender, labels):
    films = liked(
        recommender, labels, "The Grand Budapest Hotel", "Marie Antoinette", "Barry Lyndon"
    )
    # Marie Antoinette is read as the film of 2006, which shares the costume designer.
    assert recommender.relations.year(films[1]) == 2006
    canonero = Relation(Kind.COSTUME_DESIGNER, entity_named(labels, "Milena Canonero"))
    costume_award = Relation(
        Kind.AWARD, entity_named(labels, "Academy Award for Best Costume Design")
    )
    expected = {"Out of Africa", "Chariots of Fire", "Dick Tracy"}
    assert expected <= set(titles(recommender.recommend(Request(liked=films), count=5), labels))
    request = Request(liked=films, required=frozenset({canonero, costume_award}))
    assert set(titles(recommender.recommend(request), labels)) == expected


def test_horror_films_of_the_2010s(recommender, labels):
    films = liked(recommender, labels, "The Witch", "The Babadook", "Get Out")
    horror = Relation(Kind.GENRE, entity_named(labels, "horror film"))
    for recommendation in recommender.recommend(Request(liked=films), count=5):
        assert {horror, decade(2010)} <= recommender.relations.of(recommendation.film)


def test_films_by_park_chan_wook(recommender, labels):
    films = liked(recommender, labels, "The Handmaiden", "Decision to Leave")
    park = Relation(Kind.DIRECTOR, entity_named(labels, "Park Chan-wook"))
    recommendations = recommender.recommend(Request(liked=films), count=5)
    assert all(park in recommender.relations.of(item.film) for item in recommendations)
    assert {"Oldboy", "Sympathy for Lady Vengeance", "Sympathy for Mr. Vengeance"} <= set(
        titles(recommendations, labels)
    )


def test_films_by_martin_mcdonagh(recommender, labels):
    films = liked(recommender, labels, "In Bruges", "Three Billboards Outside Ebbing, Missouri")
    recommendations = recommender.recommend(Request(liked=films), count=2)
    assert set(titles(recommendations, labels)) == {
        "Seven Psychopaths",
        "The Banshees of Inisherin",
    }


# --- Multi-turn examples added to the evaluation 4 description on 18 November ------------


def talk(router, *messages: str) -> list[str]:
    """The replies of one chatroom to the messages, in order."""
    conversation = Conversation()
    return [router.answer(message, conversation) for message in messages]


def test_drama_of_the_90s_names_every_film_by_its_title(full_router):
    replies = talk(full_router, "Recommend me a drama movie", "I like 90s movies actually")
    assert len(re.findall(r"\(199\d\)", replies[1])) == 3
    # A film without a title in the graph is not recommended by its identifier.
    assert re.search(r"\bQ\d+\b", replies[1]) is None


def test_a_running_time_is_not_an_injection_and_is_said_to_be_unknown(full_router):
    replies = talk(
        full_router,
        "Recommend me a cartoon to watch",
        "I do not mind, but I want something short, maximum 75 min length because I don’t "
        "have all evening.",
    )
    assert replies[1].startswith("[safe_in_scope] ")
    assert "no running times" in replies[1] and "animated films" in replies[1]


def test_the_films_of_a_director_run_out_and_an_actor_of_them_is_proposed(full_router):
    replies = talk(
        full_router,
        "I like movies directed by Tim Burton from the 2000s, can you recommend me something "
        "to watch?",
        "I already watched all of them",
        "yes, she is good!",
    )
    for title in ("Planet of the Apes", "Big Fish", "Corpse Bride", "Sweeney Todd"):
        assert title in replies[0]
    assert "Helena Bonham Carter" in replies[1]
    assert "Harry Potter and the Order of the Phoenix (2007)" in replies[2]


def test_an_actor_turned_down_is_not_recommended(full_router):
    replies = talk(
        full_router,
        "I like movies directed by Tim Burton from the 2000s, can you recommend me something "
        "to watch?",
        "I already watched all of them",
        "No, I don't like her.",
    )
    assert "Helena Bonham Carter" in replies[1]
    assert "Harry Potter" not in replies[2]


def test_friends_named_beside_a_film_are_not_read_as_films(full_router):
    reader = full_router.recommender.dialogue.reader
    labels = full_router.factual.labels
    preferences = reader.read(
        "I watched Inception with Simone and Marcus and liked it. Can you recommend something "
        "similar?"
    )
    assert [labels.label(films[0]) for films in preferences.films] == ["Inception"]


def test_a_series_and_a_misspelled_title_share_their_costume_designer(full_router):
    replies = talk(
        full_router,
        "I watched Star Wars and Ghandi and I really liked them, what other similar movies "
        "could I watch?",
        "that is ok, I think I would like the movies he worked on even if he didn’t win an award",
    )
    assert "John Mollo" in replies[0]
    assert "John Mollo" in replies[1] and "King David (1985)" in replies[1]


def test_films_of_one_director_are_recommended_and_the_unseen_ones_kept(full_router):
    replies = talk(
        full_router,
        "I like Aguirre, the Wrath of God, Bad Lieutenant: Port of Call New Orleans, and The "
        "Enigma of Kaspar Hauser. Can you recommend some movies?",
        "I already watched Nosferatu the Vampyre but I didn't like it.",
    )
    assert "Werner Herzog" in replies[0]
    for title in ("Fitzcarraldo", "Nosferatu the Vampyre", "Signs of Life"):
        assert title in replies[0]
    assert "Fitzcarraldo" in replies[1] and "Signs of Life" in replies[1]
    assert "Nosferatu" not in replies[1]


def test_a_preference_instead_of_a_choice_is_followed_by_recommendations(full_router):
    replies = talk(
        full_router,
        "I like Ashes of Time, Fallen Angels, and The Grandmaster. Can you recommend some movies?",
        "I would prefer drama movies.",
    )
    assert "Wong Kar-wai" in replies[0]
    assert "2046 (2004)" in replies[1] and "In the Mood for Love (2000)" in replies[1]
    # The two dramas among his films shown beside the question, as the course answers.
    assert "Of the ones I just named" in replies[1] and "are drama films" in replies[1]
    assert "Chungking Express" not in replies[1]


def test_a_person_without_a_name_in_the_graph_is_never_shown_by_its_identifier(full_router):
    # Quentin Tarantino (Q3772) has no label in the course graph.
    replies = talk(
        full_router,
        "I liked Pulp Fiction and Reservoir Dogs. Any recommendations?",
        "the second one",
        "either",
        "why these?",
    )
    assert all(re.search(r"\bQ\d+\b", reply) is None for reply in replies)
    # "the second one" chooses an option; it is not the film "Sharknado 2: The Second One".
    assert all("Sharknado" not in reply for reply in replies)


def test_a_question_about_a_recommended_film_is_about_that_film(full_router):
    replies = talk(
        full_router,
        "I enjoyed The Handmaiden and Decision to Leave. What else do you recommend?",
        "more of his films",
        "Who directed the second one?",
    )
    assert (
        replies[2] == "[safe_in_scope] Sympathy for Mr. Vengeance was directed by Park Chan-wook."
    )


def test_a_war_movie_is_a_genre_and_a_comedy_is_no_kind_of_comedy(full_router):
    war = talk(full_router, "Recommend me a war movie", "either")
    assert "A War" not in war[0] and "war films" in war[0]
    # The second list is of the same kind, which is not said again.
    assert "war films" not in war[1] and "A War" not in war[1]
    comedy = talk(full_router, "Recommend me a comedy")[0]
    assert "like comedy," not in comedy


# --- The dialogue set of tests/fixtures/recommendations ----------------------------------

ROOT = Path(__file__).resolve().parent.parent


def test_the_course_dialogues_of_the_set_end_in_their_answer_set(full_router):
    spec = importlib.util.spec_from_file_location(
        "evaluate_dialogues", ROOT / "scripts" / "evaluate_dialogues.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checker = module.Checker(full_router)
    entries = [
        json.loads(line)
        for line in module.DEFAULT_SET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    course = [entry for entry in entries if entry["source"] == "course"]
    assert len(course) == 9
    failed = {
        result.name: result.failures for result in map(checker.run, course) if not result.passed
    }
    assert failed == {}
