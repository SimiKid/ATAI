"""Evaluation 4 sample requests (OLAT), recommended from the real graph and rating files."""

import pytest

from atai_agent import config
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
