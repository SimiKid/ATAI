import pytest
from rdflib import URIRef

from atai_agent.kg.graph import ENTITY_NAMESPACE
from atai_agent.recommend.films import FilmRelations, Kind, Relation, decade
from atai_agent.recommend.ratings import FilmRating, Ratings
from atai_agent.recommend.recommender import Recommender, Request


def entity(qid: str) -> URIRef:
    return URIRef(ENTITY_NAMESPACE + qid)


HORROR = Relation(Kind.GENRE, entity("Q20"))
COMEDY = Relation(Kind.GENRE, entity("Q21"))
DRAMA = Relation(Kind.GENRE, entity("Q22"))
DIRECTOR = Relation(Kind.DIRECTOR, entity("Q50"))
OTHER_DIRECTOR = Relation(Kind.DIRECTOR, entity("Q51"))
COUNTRY = Relation(Kind.COUNTRY, entity("Q60"))
ACTOR = Relation(Kind.CAST, entity("Q70"))

# Two liked horror films of the 2010s by one director, one of them with an actor; films
# that share more or less with them; and a title, "Twin", that is two films.
FILMS = {
    "Q1": ({HORROR, DIRECTOR, ACTOR}, 2014),
    "Q2": ({HORROR, DIRECTOR}, 2016),
    "Q3": ({HORROR, DIRECTOR}, 2018),
    "Q4": ({HORROR, OTHER_DIRECTOR}, 2015),
    "Q5": ({DRAMA, DIRECTOR}, 1995),
    "Q6": ({COMEDY, OTHER_DIRECTOR}, 2012),
    "Q7": ({HORROR, OTHER_DIRECTOR, ACTOR}, 1988),
    "Q8": ({COMEDY, COUNTRY}, 1938),
    "Q9": ({HORROR, DIRECTOR}, 2015),
    "Q10": ({DRAMA, COUNTRY}, 1938),
    "Q11": ({COMEDY, OTHER_DIRECTOR, COUNTRY}, 2001),
}


@pytest.fixture
def relations() -> FilmRelations:
    return FilmRelations(
        {entity(qid): frozenset({*shared, decade(year)}) for qid, (shared, year) in FILMS.items()},
        {entity(qid): year for qid, (_, year) in FILMS.items()},
    )


@pytest.fixture
def recommender(relations) -> Recommender:
    # Q9 is rated far better than Q3, which otherwise matches the liked films alike; the
    # other films are rated about average, and Q1, Q2 and Q11 not at all.
    average = {entity(qid): FilmRating(3.0, 50) for qid in ("Q4", "Q5", "Q6", "Q7", "Q8")}
    ratings = Ratings(
        {entity("Q3"): FilmRating(2.0, 50), entity("Q9"): FilmRating(4.8, 50), **average},
        prior_ratings=10,
    )
    return Recommender(relations, ratings, max_share=1.0)


def liked(*qids: str) -> tuple[URIRef, ...]:
    return tuple(entity(qid) for qid in qids)


def films(recommendations) -> tuple[URIRef, ...]:
    return tuple(recommendation.film for recommendation in recommendations)


def test_shared_relations_need_two_liked_films(recommender):
    shared = {item.relation: item.count for item in recommender.shared(liked("Q1", "Q2"))}
    assert shared == {HORROR: 2, DIRECTOR: 2, decade(2010): 2}


def test_a_single_liked_film_shares_all_its_relations(recommender):
    shared = {item.relation for item in recommender.shared(liked("Q1"))}
    assert shared == {HORROR, DIRECTOR, ACTOR, decade(2010)}


def test_rarer_relations_weigh_more(recommender):
    weights = {item.relation: item.weight for item in recommender.shared(liked("Q1", "Q2"))}
    # Six films are horror films, five are by the director.
    assert weights[DIRECTOR] > weights[HORROR]


def test_what_all_liked_films_share_counts_more_than_what_some_share(recommender):
    weights = {item.relation: item.weight for item in recommender.shared(liked("Q1", "Q2", "Q7"))}
    # The actor is in Q1 and Q7, horror in all three: same rarity class, a third less shared.
    assert weights[ACTOR] < recommender.weight(ACTOR)
    assert weights[HORROR] == pytest.approx(recommender.weight(HORROR))


def test_too_common_relations_are_left_out(relations):
    recommender = Recommender(relations, Ratings({}), max_share=0.5)
    shared = {item.relation for item in recommender.shared(liked("Q1", "Q2"))}
    # Horror (6 of 11 films) is too common at this limit; the director (5 of 11) is not.
    assert HORROR not in shared
    assert DIRECTOR in shared


def test_recommend_films_that_share_most_then_the_better_rated(recommender):
    recommendations = recommender.recommend(Request(liked=liked("Q1", "Q2")), count=4)
    assert films(recommendations) == liked("Q9", "Q3", "Q4", "Q5")
    # The director is the rarest; horror and the decade (six of eleven films each) tie.
    assert recommendations[0].reasons[0] == DIRECTOR
    assert set(recommendations[0].reasons) == {DIRECTOR, HORROR, decade(2010)}


def test_liked_and_seen_films_are_not_recommended(recommender):
    request = Request(liked=liked("Q1", "Q2"), seen=frozenset(liked("Q9")))
    assert entity("Q9") not in films(recommender.recommend(request, count=10))
    assert not {entity("Q1"), entity("Q2")} & set(films(recommender.recommend(request, count=10)))


def test_required_and_excluded_relations(recommender):
    request = Request(liked=liked("Q1", "Q2"), required=frozenset({OTHER_DIRECTOR}))
    # Q4 shares horror and the decade, Q7 and Q6 one of them each, Q11 neither.
    found = films(recommender.recommend(request, count=10))
    assert found[0] == entity("Q4") and found[-1] == entity("Q11")
    assert set(found) == set(liked("Q4", "Q6", "Q7", "Q11"))
    request = Request(liked=liked("Q1", "Q2"), excluded=frozenset({HORROR}))
    # Q11 is not a horror film, but it shares nothing with the liked films either.
    assert films(recommender.recommend(request, count=10)) == liked("Q5", "Q6")


def test_required_relations_come_first_in_the_reasons(recommender):
    request = Request(liked=liked("Q1", "Q2"), required=frozenset({OTHER_DIRECTOR}))
    reasons = recommender.recommend(request, count=1)[0].reasons
    assert reasons[0] == OTHER_DIRECTOR
    assert set(reasons) == {OTHER_DIRECTOR, HORROR, decade(2010)}


def test_period(recommender):
    request = Request(liked=liked("Q1", "Q2"), from_year=2015, to_year=2017)
    assert films(recommender.recommend(request, count=10)) == liked("Q9", "Q4")
    request = Request(liked=liked("Q1", "Q2"), to_year=2000)
    assert films(recommender.recommend(request, count=10)) == liked("Q5", "Q7")


def test_without_liked_films_the_best_rated_with_the_required_relations(recommender):
    request = Request(required=frozenset({HORROR, DIRECTOR}))
    assert films(recommender.recommend(request, count=3)) == liked("Q9", "Q1", "Q2")


def test_nothing_to_go_on_recommends_the_best_rated(recommender):
    # "Surprise me", "something from the 2000s": every film fits, the best rated first.
    recommendations = recommender.recommend(Request(), count=3)
    qualities = [recommender.ratings.quality(item.film) for item in recommendations]
    assert len(recommendations) == 3 and qualities == sorted(qualities, reverse=True)
    best = max(recommender.relations.films, key=recommender.ratings.quality)
    assert recommender.ratings.quality(recommendations[0].film) == recommender.ratings.quality(best)


def test_fitting_counts_the_allowed_films(recommender):
    request = Request(
        liked=liked("Q1", "Q2"), required=frozenset({HORROR}), seen=frozenset(liked("Q3"))
    )
    assert recommender.fitting(request) == frozenset(liked("Q4", "Q7", "Q9"))


def test_an_ambiguous_title_is_read_as_the_film_that_fits_the_others(recommender):
    # "Twin" is Q8, a comedy of 1938, or Q11, a comedy by the other director; next to
    # Q6, a comedy by that director, it is Q11.
    assert recommender.resolve([liked("Q6"), liked("Q8", "Q11")]) == [*liked("Q6", "Q11")]
    # Alone, the first reading is kept.
    assert recommender.resolve([liked("Q8", "Q11")]) == [*liked("Q8")]


def test_titles_that_are_not_films_are_dropped(recommender):
    assert recommender.resolve([liked("Q99"), liked("Q1"), liked("Q1")]) == [*liked("Q1")]


def test_ignored_relations_no_longer_count(recommender):
    # Without the director, Q4 (horror, 2010s) matches as well as Q9 and Q3 and is rated
    # better than Q3.
    request = Request(liked=liked("Q1", "Q2"), ignored=frozenset({DIRECTOR}))
    assert films(recommender.recommend(request, count=3)) == liked("Q9", "Q4", "Q3")
    assert DIRECTOR not in recommender.recommend(request, count=1)[0].reasons


def test_liked_films_that_share_nothing_count_one_by_one(recommender):
    # Q5 (drama, 1990s, the director) and Q8 (comedy, country, 1930s) have nothing in
    # common: each of their relations counts, from either film.
    shared = {item.relation: item.count for item in recommender.shared(liked("Q5", "Q8"))}
    assert shared == {
        DRAMA: 1,
        DIRECTOR: 1,
        decade(1990): 1,
        COMEDY: 1,
        COUNTRY: 1,
        decade(1930): 1,
    }
