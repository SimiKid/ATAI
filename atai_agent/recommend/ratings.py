"""
The film ratings of the course dataset, as a quality signal for recommendations.

item_ratings.csv gives the average rating of each film out of 5, and user_ratings.csv
the single ratings of each user; the TAs confirmed that both come from the same dataset.
The rating in the graph (ddis:rating) is not used: the TAs added it at random.

Films are compared by a damped average, which mixes the average of a film with a number
of ratings at the average of all films. A film rated 5.0 by one user then does not rank
above a film rated 4.6 by two hundred.
"""

import bisect
import csv
import logging
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rdflib import URIRef

logger = logging.getLogger(__name__)

# How many ratings at the overall average are mixed into each film's average: a film
# with this many ratings of its own sits halfway between its average and the overall one.
PRIOR_RATINGS = 10


@dataclass(frozen=True)
class FilmRating:
    """The average rating of a film, out of 5, and the number of ratings behind it."""

    average: float
    count: int


class Ratings:
    """The ratings of the films, by film, with their damped averages."""

    def __init__(self, ratings: dict[URIRef, FilmRating], prior_ratings: int = PRIOR_RATINGS):
        self._ratings = ratings
        self.prior_ratings = prior_ratings
        total = sum(rating.count for rating in ratings.values())
        self.overall_average = (
            sum(rating.average * rating.count for rating in ratings.values()) / total
            if total
            else 0.0
        )
        self._ranked = sorted(self.damped(film) for film in ratings)

    @classmethod
    def load(cls, item_path: Path, user_path: Path) -> "Ratings":
        """
        The ratings of both files. A file that is missing or unreadable is left out, with
        a warning: without ratings, recommendations rest on the graph alone.
        """
        started = time.perf_counter()
        averages = _read(item_path)
        counts: Counter[URIRef] = Counter()
        sums: Counter[URIRef] = Counter()
        for film, rating in _read(user_path):
            counts[film] += 1
            sums[film] += rating
        ratings = {film: FilmRating(sums[film] / count, count) for film, count in counts.items()}
        for film, average in averages:
            # The published average wins; a film nobody rated individually counts once.
            ratings[film] = FilmRating(average, max(counts[film], 1))
        loaded = cls(ratings)
        logger.info(
            "Ratings loaded: %d films, %d user ratings in %.1fs",
            len(loaded),
            counts.total(),
            time.perf_counter() - started,
        )
        return loaded

    def __len__(self) -> int:
        return len(self._ratings)

    def __contains__(self, film: object) -> bool:
        return film in self._ratings

    def get(self, film: URIRef) -> FilmRating | None:
        return self._ratings.get(film)

    def damped(self, film: URIRef) -> float | None:
        """The damped average rating of a film, or None for a film without ratings."""
        rating = self._ratings.get(film)
        if rating is None:
            return None
        prior = self.prior_ratings
        return (rating.average * rating.count + self.overall_average * prior) / (
            rating.count + prior
        )

    def quality(self, film: URIRef) -> float:
        """
        How well a film is rated compared with the others, between 0 and 1: its
        percentile rank among the damped averages, films with the same average counting
        half below it. A film without ratings sits where the overall average does, as a
        film with no ratings of its own would.
        """
        if not self._ranked:
            return 0.5
        damped = self.damped(film)
        value = self.overall_average if damped is None else damped
        below = bisect.bisect_left(self._ranked, value)
        up_to = bisect.bisect_right(self._ranked, value)
        return (below + up_to) / 2 / len(self._ranked)


def _read(path: Path) -> list[tuple[URIRef, float]]:
    """
    The film and rating of each row of a ratings file (both files have the columns
    item_id and rating). Malformed rows are counted and skipped.
    """
    if not path.is_file():
        logger.warning("Ratings file not found: %s", path)
        return []
    rows, skipped = [], 0
    try:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                try:
                    rows.append((URIRef(row["item_id"].strip()), float(row["rating"])))
                except (AttributeError, KeyError, TypeError, ValueError):
                    skipped += 1
    except (OSError, UnicodeDecodeError, csv.Error):
        logger.exception("Could not read the ratings file %s", path)
        return []
    if skipped:
        logger.warning("Skipped %d malformed rows of %s", skipped, path)
    return rows
