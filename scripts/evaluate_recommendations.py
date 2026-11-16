"""Measure the recommender on the course examples and by leave-one-out on the ratings.

Usage:
    python scripts/evaluate_recommendations.py
    python scripts/evaluate_recommendations.py --trials 20 --top 10 --markdown results.md

Course examples: the evaluation 4 requests of OLAT and the final-evaluation example,
with the films the course calls adequate. The script reports how many of those are
among the first 3, 5 and 10 recommendations, and how many of the first 5 have the
strongest relation that all the liked films share (the TAs judge an answer by the
relations the liked films share).

Leave-one-out (Week 7 slides, quality metrics without explicit relevance): for each
user of user_ratings.csv, the films they rated 4.5 or more count as liked. A trial
picks three of them, hides one and recommends from the other two; it is a hit when the
hidden film is among the first N. Reported per method: the hit rate (recall at N, with
one relevant film per trial), precision at N (hits over N) and the average reciprocal
hit rank (ARHR). Methods:

- relations: the bot's recommender (shared relations, then rating), with the rating
  weight of the bot (0.3) and, for comparison, without the rating (0) and with a
  rating that counts as much as the match (1),
- collaborative: item-based KNN as in tutorial 07, with the adjusted cosine (ratings
  centred on each user's mean), scoring a film by its mean similarity to the liked ones,
- rating: the best damped average rating alone,
- random: the expected hit rate of a random list.

In every trial, the ratings of the user under test are left out of the data of every
method, so that no method sees the rating it is meant to predict.
"""

import argparse
import csv
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdflib import URIRef

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent import config  # noqa: E402
from atai_agent.kg.graph import load_graph  # noqa: E402
from atai_agent.kg.labels import FILM, LabelIndex, normalize, subclasses  # noqa: E402
from atai_agent.recommend.films import FilmRelations  # noqa: E402
from atai_agent.recommend.ratings import PRIOR_RATINGS, FilmRating, Ratings  # noqa: E402
from atai_agent.recommend.recommender import RATING_WEIGHT, Recommender, Request  # noqa: E402

# Requests of the course with the films it calls adequate (OLAT, evaluation 4 and the
# final evaluation).
EXAMPLES = [
    (
        ["The Grand Budapest Hotel", "Marie Antoinette", "Barry Lyndon"],
        ["Out of Africa", "Chariots of Fire", "Dick Tracy"],
    ),
    (
        ["The Witch", "The Babadook", "Get Out"],
        ["A Quiet Place", "The Conjuring", "It Follows", "Don't Breathe"],
    ),
    (
        ["The Handmaiden", "Decision to Leave"],
        ["Oldboy", "Sympathy for Lady Vengeance", "Sympathy for Mr. Vengeance"],
    ),
    (
        ["In Bruges", "Three Billboards Outside Ebbing, Missouri"],
        ["Seven Psychopaths", "The Banshees of Inisherin"],
    ),
]

# A user's rating from which a film counts as liked.
LIKED_RATING = 4.5
# The rating weights of the relations method: the bot's, none, and as much as the match.
RATING_WEIGHTS = (RATING_WEIGHT, 0.0, 1.0)
METHODS = (
    *(f"relations, rating weight {weight}" for weight in RATING_WEIGHTS),
    "collaborative",
    "rating",
    "random",
)


@dataclass
class Score:
    """Hits and reciprocal ranks of one method over all trials."""

    trials: int = 0
    hits: int = 0
    reciprocal_ranks: float = 0.0

    def add(self, rank: int | None) -> None:
        self.trials += 1
        if rank is not None:
            self.hits += 1
            self.reciprocal_ranks += 1 / rank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20, help="trials per user")
    parser.add_argument("--top", type=int, default=10, help="length of a recommendation list")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--markdown", type=Path, help="also write the results to this file")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    started = time.perf_counter()
    graph = load_graph(config.GRAPH_PATH)
    labels = LabelIndex(graph)
    relations = FilmRelations.from_graph(graph, subclasses(graph, FILM))
    ratings = Ratings.load(config.ITEM_RATINGS_PATH, config.USER_RATINGS_PATH)
    print(f"Loaded in {time.perf_counter() - started:.0f}s", file=sys.stderr)

    lines = ["# Recommendation evaluation", ""]
    lines += course_examples(Recommender(relations, ratings), labels)
    lines += [""]
    lines += leave_one_out(relations, arguments.trials, arguments.top, arguments.seed)
    report = "\n".join(lines)
    print(report)
    if arguments.markdown is not None:
        arguments.markdown.write_text(report + "\n", encoding="utf-8")


def course_examples(recommender: Recommender, labels: LabelIndex) -> list[str]:
    lines = [
        "## Course examples",
        "",
        "| Liked films | Expected in top 3 | top 5 | top 10 "
        "| Top 5 with the strongest relation all liked films share |",
        "|---|---|---|---|---|",
    ]
    for liked_titles, expected_titles in EXAMPLES:
        liked = recommender.resolve([labels.entities(normalize(title)) for title in liked_titles])
        expected = {normalize(title) for title in expected_titles}
        found = recommender.recommend(Request(liked=tuple(liked)), count=10)
        names = [normalize(labels.label(item.film) or "") for item in found]
        strongest = next(
            item.relation for item in recommender.shared(liked) if item.count == len(liked)
        )
        complete = sum(1 for item in found[:5] if strongest in recommender.relations.of(item.film))
        name = labels.label(strongest.value) if isinstance(strongest.value, URIRef) else None
        counts = [len(expected & set(names[:n])) for n in (3, 5, 10)]
        lines.append(
            f"| {', '.join(liked_titles)} | "
            + " | ".join(f"{count}/{len(expected)}" for count in counts)
            + f" | {complete}/5 ({strongest.kind.value} {name or strongest.value}) |"
        )
    return lines


def leave_one_out(relations: FilmRelations, trials: int, top: int, seed: int) -> list[str]:
    rows = _user_ratings(config.USER_RATINGS_PATH, relations)
    users = sorted({user for user, _, _ in rows})
    films = sorted({film for _, film, _ in rows})
    film_index = {film: i for i, film in enumerate(films)}
    user_index = {user: i for i, user in enumerate(users)}
    matrix = np.zeros((len(films), len(users)))
    rated = np.zeros_like(matrix)
    for user, film, rating in rows:
        matrix[film_index[film], user_index[user]] = rating
        rated[film_index[film], user_index[user]] = 1
    # Adjusted cosine: each rating minus the mean of its user, as the tutorial's
    # normalization h(r) of the slides.
    means = matrix.sum(axis=0) / rated.sum(axis=0)
    centred = (matrix - means) * rated
    squared_norms = (centred**2).sum(axis=1)
    sums, counts = matrix.sum(axis=1), rated.sum(axis=1)

    rng = random.Random(seed)
    scores = {method: Score() for method in METHODS}
    started = time.perf_counter()
    for user in users:
        u = user_index[user]
        liked = [films[i] for i in np.flatnonzero(matrix[:, u] >= LIKED_RATING)]
        if len(liked) < 3:
            continue
        # The data without this user: averages and the recommender's ratings.
        other_sums, other_counts = sums - matrix[:, u], counts - rated[:, u]
        overall = other_sums.sum() / other_counts.sum()
        damped = (other_sums + PRIOR_RATINGS * overall) / (other_counts + PRIOR_RATINGS)
        without_user = Ratings(
            {
                film: FilmRating(other_sums[i] / other_counts[i], int(other_counts[i]))
                for film, i in film_index.items()
                if other_counts[i] > 0
            }
        )
        recommenders = {
            weight: Recommender(relations, without_user, rating_weight=weight)
            for weight in RATING_WEIGHTS
        }
        norms = np.sqrt(np.maximum(squared_norms - centred[:, u] ** 2, 1e-12))
        for _ in range(trials):
            first, second, hidden = rng.sample(liked, 3)
            given = [film_index[first], film_index[second]]
            target = film_index[hidden]

            for weight, recommender in recommenders.items():
                found = recommender.recommend(Request(liked=(first, second)), count=top)
                ranked = [film_index.get(item.film) for item in found]
                scores[f"relations, rating weight {weight}"].add(_rank(ranked, target))

            dots = centred @ centred[given].T - np.outer(centred[:, u], centred[given, u])
            similarity = (dots / (norms[:, None] * norms[given][None, :])).mean(axis=1)
            similarity[given] = -np.inf
            scores["collaborative"].add(_rank(_best(similarity, top), target))

            by_rating = damped.copy()
            by_rating[given] = -np.inf
            scores["rating"].add(_rank(_best(by_rating, top), target))
    random_rate = top / (len(films) - 2)
    print(f"Leave-one-out in {time.perf_counter() - started:.0f}s", file=sys.stderr)

    total = scores["collaborative"].trials
    lines = [
        "## Leave-one-out on user_ratings.csv",
        "",
        f"{len(users)} users, {total} trials (two liked films given, one hidden), "
        f"lists of {top} films out of {len(films)}. A film counts as liked from a "
        f"rating of {LIKED_RATING}.",
        "",
        f"| Method | Hit rate (recall@{top}) | Precision@{top} | ARHR |",
        "|---|---|---|---|",
    ]
    for method in METHODS:
        if method == "random":
            hit_rate, arhr = random_rate, None
        else:
            score = scores[method]
            hit_rate, arhr = score.hits / score.trials, score.reciprocal_ranks / score.trials
        arhr_text = "-" if arhr is None else f"{arhr:.3f}"
        lines.append(f"| {method} | {hit_rate:.3f} | {hit_rate / top:.4f} | {arhr_text} |")
    return lines


def _user_ratings(path: Path, relations: FilmRelations) -> list[tuple[str, URIRef, float]]:
    """The ratings of films the graph knows, as (user, film, rating)."""
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            film = URIRef(row["item_id"].strip())
            if film in relations.films:
                rows.append((row["user_id"], film, float(row["rating"])))
    return rows


def _best(scores: np.ndarray, top: int) -> list[int]:
    best = np.argpartition(-scores, top)[:top]
    return [int(i) for i in best[np.argsort(-scores[best])]]


def _rank(ranked: list[int | None], target: int) -> int | None:
    """The 1-based position of the target in a list, or None when it is not there."""
    return ranked.index(target) + 1 if target in ranked else None


if __name__ == "__main__":
    main()
