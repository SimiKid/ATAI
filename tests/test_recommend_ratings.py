import logging

import pytest
from rdflib import URIRef

from atai_agent.kg.graph import ENTITY_NAMESPACE
from atai_agent.recommend.ratings import FilmRating, Ratings


def entity(qid: str) -> URIRef:
    return URIRef(ENTITY_NAMESPACE + qid)


@pytest.fixture
def rating_files(tmp_path):
    items = tmp_path / "item_ratings.csv"
    items.write_text(
        "item_id,rating\n"
        f"{ENTITY_NAMESPACE}Q1,4.5\n"
        f"{ENTITY_NAMESPACE}Q2,5.0\n"
        f"{ENTITY_NAMESPACE}Q3,not a number\n"
    )
    users = tmp_path / "user_ratings.csv"
    users.write_text(
        "user_id,item_id,rating\n"
        f"U1,{ENTITY_NAMESPACE}Q1,4.0\n"
        f"U2,{ENTITY_NAMESPACE}Q1,5.0\n"
        f"U1,{ENTITY_NAMESPACE}Q2,5.0\n"
        f"U2,{ENTITY_NAMESPACE}Q4,2.0\n"
        "U3\n"
    )
    return items, users


def test_load_both_files(rating_files):
    ratings = Ratings.load(*rating_files)
    # The published average wins over the users' ratings; the number of users counts.
    assert ratings.get(entity("Q1")) == FilmRating(4.5, 2)
    assert ratings.get(entity("Q2")) == FilmRating(5.0, 1)
    # A film only in the user ratings gets the average of its ratings.
    assert ratings.get(entity("Q4")) == FilmRating(2.0, 1)
    assert entity("Q3") not in ratings
    assert len(ratings) == 3


def test_malformed_rows_are_skipped_with_a_warning(rating_files, caplog):
    with caplog.at_level(logging.WARNING):
        Ratings.load(*rating_files)
    assert "Skipped 1 malformed rows" in caplog.text


def test_missing_files_give_no_ratings(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        ratings = Ratings.load(tmp_path / "items.csv", tmp_path / "users.csv")
    assert len(ratings) == 0
    assert ratings.damped(entity("Q1")) is None
    assert "Ratings file not found" in caplog.text


def test_damped_average_favours_many_ratings():
    ratings = Ratings(
        {
            entity("Q1"): FilmRating(5.0, 1),
            entity("Q2"): FilmRating(4.6, 200),
            entity("Q3"): FilmRating(3.5, 1000),
        },
        prior_ratings=10,
    )
    assert ratings.damped(entity("Q2")) > ratings.damped(entity("Q1"))


def test_damped_average_is_halfway_after_prior_ratings():
    ratings = Ratings(
        {entity("Q1"): FilmRating(5.0, 10), entity("Q2"): FilmRating(3.0, 10)},
        prior_ratings=10,
    )
    assert ratings.overall_average == 4.0
    assert ratings.damped(entity("Q1")) == pytest.approx(4.5)
    assert ratings.damped(entity("Q3")) is None


def test_quality_is_the_percentile_rank():
    ratings = Ratings(
        {
            entity("Q1"): FilmRating(2.0, 100),
            entity("Q2"): FilmRating(3.0, 100),
            entity("Q3"): FilmRating(4.0, 100),
            entity("Q4"): FilmRating(5.0, 100),
        },
        prior_ratings=0,
    )
    assert [ratings.quality(entity(qid)) for qid in ("Q1", "Q2", "Q3", "Q4")] == [
        0.125,
        0.375,
        0.625,
        0.875,
    ]
    # Without ratings, a film sits at the overall average of 3.5.
    assert ratings.quality(entity("Q9")) == 0.5


def test_quality_without_any_ratings():
    assert Ratings({}).quality(entity("Q1")) == 0.5
