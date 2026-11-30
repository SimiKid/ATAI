"""
Recommendations from what the films a user liked have in common, ranked by rating.

The TAs judge a recommendation by the relations that the films a user names share (OLAT
forum, evaluation 4): "The Handmaiden" and "Decision to Leave" are both by Park
Chan-wook, so his other films are adequate answers. In the terms of the course (Week 7)
this is a content-based method: each film is described by its relations in the graph,
the user by the relations their liked films share, and a film's match is how much of
that description it has. Among films that match alike, the better rated come first.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rdflib import URIRef

from atai_agent.recommend.films import FilmRelations, Kind, Relation
from atai_agent.recommend.ratings import Ratings

# A relation that more than this share of all films have says nothing about a taste:
# United States, English, drama film.
MAX_SHARE = 0.2

# How much a relation of each kind counts, on top of its rarity. What a film is (genre,
# series) and the people who shape its style count most; crew whose names few viewers
# know counts least. A single cast member counts half: the course altered the cast (an
# unknown actor plays in 21 films), and most actors appear in very different films.
KIND_WEIGHTS: dict[Kind, float] = {
    Kind.GENRE: 1.0,
    Kind.SERIES: 1.0,
    Kind.DIRECTOR: 1.0,
    Kind.DECADE: 1.0,
    Kind.SCREENWRITER: 0.8,
    Kind.COSTUME_DESIGNER: 0.8,
    Kind.SOURCE: 0.6,
    Kind.SUBJECT: 0.6,
    Kind.CAST: 0.5,
    Kind.COMPOSER: 0.5,
    Kind.CINEMATOGRAPHER: 0.5,
    Kind.AWARD: 0.5,
    Kind.COUNTRY: 0.5,
    Kind.LANGUAGE: 0.4,
    Kind.SETTING: 0.4,
    Kind.EDITOR: 0.3,
    Kind.PRODUCER: 0.3,
    Kind.COMPANY: 0.3,
}

# Weight of the rating next to the match, which lies between 0 and 1: enough to order
# films that match alike, too little to lift a film that shares clearly less.
RATING_WEIGHT = 0.3


@dataclass(frozen=True)
class Shared:
    """A relation of the liked films: how many of them have it, and how much it counts."""

    relation: Relation
    count: int
    weight: float


@dataclass(frozen=True)
class Request:
    """
    What to recommend for: the films the user liked, and what the dialogue settled.

    Every recommended film has all ``required`` relations and none of the ``excluded``
    ones, came out between ``from_year`` and ``to_year`` when they are set, and is
    neither a liked film nor one of ``seen`` (films the user has seen, or was already
    recommended). Relations of the liked films that the user said do not matter are
    ``ignored``: they no longer make a film match better.
    """

    liked: tuple[URIRef, ...] = ()
    required: frozenset[Relation] = frozenset()
    excluded: frozenset[Relation] = frozenset()
    ignored: frozenset[Relation] = frozenset()
    seen: frozenset[URIRef] = frozenset()
    from_year: int | None = None
    to_year: int | None = None


@dataclass(frozen=True)
class Recommendation:
    """A recommended film, its score, and the relations that make it fit, strongest first."""

    film: URIRef
    score: float
    reasons: tuple[Relation, ...]


class Recommender:
    """Finds what liked films share and the best-rated films that share it too."""

    def __init__(
        self,
        relations: FilmRelations,
        ratings: Ratings,
        max_share: float = MAX_SHARE,
        rating_weight: float = RATING_WEIGHT,
    ) -> None:
        self.relations = relations
        self.ratings = ratings
        self.max_share = max_share
        self.rating_weight = rating_weight

    def resolve(self, readings: Sequence[Sequence[URIRef]]) -> list[URIRef]:
        """
        One film for each title a user named, from the possible readings of each.

        "Marie Antoinette" is a film of 1938 and one of 2006; next to "The Grand Budapest
        Hotel" and "Barry Lyndon" it is the 2006 film, which shares their costume
        designer. A title is read as the film that shares most with the readings of the
        other titles; when nothing tells its readings apart, the first one (the most
        prominent, in the order of the label index) is kept.
        """
        chosen: list[URIRef] = []
        for position, options in enumerate(readings):
            films = [film for film in options if film in self.relations.films]
            if not films:
                continue
            others: set[Relation] = set()
            for other, other_options in enumerate(readings):
                if other != position:
                    for film in other_options:
                        others |= self.relations.of(film)
            # max() keeps the first of equal readings.
            best = max(films, key=lambda film: self._overlap(film, others))
            if best not in chosen:
                chosen.append(best)
        return chosen

    def shared(self, liked: Sequence[URIRef]) -> list[Shared]:
        """
        The relations of the liked films that can explain a taste, strongest first.

        With two liked films or more, a relation counts when at least two of them have
        it; with a single film, or when the liked films share nothing, each relation of
        each film counts. Relations of more than
        ``max_share`` of all films are left out. A relation weighs its kind
        (KIND_WEIGHTS), its rarity (inverse document frequency, the log of all films over
        the films that have it) and the square of the share of the liked films that have
        it: what all of them share counts most, what two of three share counts less than
        half as much.

        Two corrections keep one kind from drowning the others. A broader genre that adds
        nothing is left out: "mystery fiction" next to "mystery film", which every mystery
        film also has. And the relations of a kind share their weight: the seven writers
        of "Toy Story" count as much together as about three relations, not seven, so that
        a film by the same writers does not outweigh one of the same series.
        """
        films = [film for film in dict.fromkeys(liked) if film in self.relations.films]
        if not films:
            return []
        counts = Counter(relation for film in films for relation in self.relations.of(film))
        specific = [
            relation
            for relation, count in counts.items()
            if self.relations.share(relation) <= self.max_share
        ]
        relations = [relation for relation in specific if counts[relation] >= 2]
        if len(films) == 1 or not relations:
            relations = specific
        relations = [
            relation
            for relation in relations
            if not self._implied_genre(relation, relations, counts)
        ]
        # The share of the liked films with each relation, squared, and its sum per kind:
        # the number of relations of that kind, counting one shared by two of three films
        # as less than half of one.
        strength = {relation: (counts[relation] / len(films)) ** 2 for relation in relations}
        per_kind: dict[Kind, float] = defaultdict(float)
        for relation in relations:
            per_kind[relation.kind] += strength[relation]
        shared = [
            Shared(
                relation,
                counts[relation],
                self.weight(relation) * strength[relation] / math.sqrt(per_kind[relation.kind]),
            )
            for relation in relations
        ]
        return sorted(shared, key=lambda item: (-item.weight, str(item.relation.value)))

    def weight(self, relation: Relation) -> float:
        """How much a relation says about a taste: its kind's weight times its rarity."""
        return KIND_WEIGHTS.get(relation.kind, 0.5) * self._rarity(relation)

    def fitting(self, request: Request) -> frozenset[URIRef]:
        """
        The films a request allows before any ranking: all the films with every required
        relation, without the excluded ones, in the period, not liked and not seen. With
        nothing required, the films that have at least one relation the liked films share,
        or every film when no film was liked ("something from the 2000s").
        """
        if request.required:
            ordered = sorted(request.required, key=self.relations.frequency)
            films = set(self.relations.films_with(ordered[0]))
            for relation in ordered[1:]:
                films &= self.relations.films_with(relation)
        elif not request.liked:
            films = set(self.relations.films)
        else:
            films = set()
            for item in self._shared(request):
                films |= self.relations.films_with(item.relation)
        return frozenset(film for film in films if self._allowed(film, request))

    def recommend(self, request: Request, count: int = 3) -> list[Recommendation]:
        """
        The best films for a request, at most ``count`` of them.

        A film's match is the weight of the shared relations it has over the weight of
        all of them, between 0 and 1, and its score adds ``rating_weight`` times how well it
        is rated (Ratings.quality). When the liked films share nothing, the best-rated
        films with the required relations come first.
        """
        shared = self._shared(request)
        total = sum(item.weight for item in shared)
        match: dict[URIRef, float] = defaultdict(float)
        for item in shared if total > 0 else ():
            for film in self.relations.films_with(item.relation):
                match[film] += item.weight / total
        scored = sorted(
            (
                (match[film] + self.rating_weight * self.ratings.quality(film), film)
                for film in self.fitting(request)
            ),
            key=lambda pair: (-pair[0], str(pair[1])),
        )
        return [
            Recommendation(film, score, self._reasons(film, request, shared))
            for score, film in scored[:count]
        ]

    def _shared(self, request: Request) -> list[Shared]:
        return [item for item in self.shared(request.liked) if item.relation not in request.ignored]

    def _reasons(
        self, film: URIRef, request: Request, shared: list[Shared]
    ) -> tuple[Relation, ...]:
        """What the user asked for first, then the shared relations the film has."""
        relations = self.relations.of(film)
        required = sorted(request.required & relations, key=lambda relation: -self.weight(relation))
        found = [item.relation for item in shared if item.relation in relations]
        return tuple(dict.fromkeys([*required, *found]))

    def _allowed(self, film: URIRef, request: Request) -> bool:
        if film in request.liked or film in request.seen:
            return False
        if request.excluded & self.relations.of(film):
            return False
        if request.from_year is None and request.to_year is None:
            return True
        year = self.relations.year(film)
        if year is None:
            return False
        return (request.from_year is None or year >= request.from_year) and (
            request.to_year is None or year <= request.to_year
        )

    def _implied_genre(
        self, relation: Relation, relations: list[Relation], counts: Counter[Relation]
    ) -> bool:
        """
        Whether a genre is a broader genre of another one that as many liked films have:
        every film of the narrower genre then has it too, so it adds nothing.
        """
        if relation.kind is not Kind.GENRE:
            return False
        films = self.relations.films_with(relation)
        return any(
            other.kind is Kind.GENRE
            and other != relation
            and counts[other] == counts[relation]
            and self.relations.films_with(other) < films
            for other in relations
        )

    def _rarity(self, relation: Relation) -> float:
        return math.log(len(self.relations) / max(self.relations.frequency(relation), 1))

    def _overlap(self, film: URIRef, relations: set[Relation]) -> float:
        """How much a film shares with a set of relations, telling readings of a title apart."""
        return sum(
            self._rarity(relation)
            for relation in self.relations.of(film) & relations
            if self.relations.share(relation) <= self.max_share
        )
