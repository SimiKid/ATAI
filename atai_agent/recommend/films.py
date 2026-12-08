"""
The relations of every film in the knowledge graph, to find what liked films share.

The course judges a recommendation by the relations that the films a user names have in
common (OLAT forum, evaluation 4): the same director, costume designer or genre, the same
decade. This module collects those relations once at startup and indexes the films by
each of them, so that the films with a given set of relations are found by intersecting
a few sets.
"""

import logging
import re
import time
from collections import defaultdict
from enum import StrEnum
from typing import NamedTuple

from rdflib import RDFS, URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import INSTANCE_OF, PREDICATE_NAMESPACE, SUBCLASS_OF

logger = logging.getLogger(__name__)

PUBLICATION_DATE = URIRef(PREDICATE_NAMESPACE + "P577")
SEX_OR_GENDER = URIRef(PREDICATE_NAMESPACE + "P21")
# The values of "sex or gender" that give a person's pronouns in a reply.
_GENDERS = {
    URIRef("http://www.wikidata.org/entity/Q6581097"): "male",
    URIRef("http://www.wikidata.org/entity/Q6581072"): "female",
}

# The year at the start of a date literal: "2016-11-10", "1999-12-08T00:00:00".
_YEAR = re.compile(r"^(\d{4})-")


class Kind(StrEnum):
    """What a relation links a film to."""

    GENRE = "genre"
    DIRECTOR = "director"
    SCREENWRITER = "screenwriter"
    CAST = "cast"
    COMPOSER = "composer"
    CINEMATOGRAPHER = "cinematographer"
    COSTUME_DESIGNER = "costume designer"
    EDITOR = "editor"
    PRODUCER = "producer"
    COMPANY = "production company"
    COUNTRY = "country"
    LANGUAGE = "language"
    SUBJECT = "main subject"
    SETTING = "setting"
    SERIES = "series"
    SOURCE = "based on"
    AWARD = "award"
    DECADE = "decade"


# The predicates behind each kind. Awards received and nominations are one kind, as the
# course's first example asks for films that "won or were nominated for" an award. The
# distributor is left out: the course altered it, and "Netflix" distributes half of the
# films.
_PREDICATES: dict[Kind, tuple[str, ...]] = {
    Kind.GENRE: ("P136",),
    Kind.DIRECTOR: ("P57",),
    Kind.SCREENWRITER: ("P58",),
    Kind.CAST: ("P161",),
    Kind.COMPOSER: ("P86",),
    Kind.CINEMATOGRAPHER: ("P344",),
    Kind.COSTUME_DESIGNER: ("P2515",),
    Kind.EDITOR: ("P1040",),
    Kind.PRODUCER: ("P162",),
    Kind.COMPANY: ("P272",),
    Kind.COUNTRY: ("P495",),
    Kind.LANGUAGE: ("P364",),
    Kind.SUBJECT: ("P921",),
    Kind.SETTING: ("P840",),
    Kind.SERIES: ("P179",),
    Kind.SOURCE: ("P144",),
    Kind.AWARD: ("P166", "P1411"),
}


# The kinds whose value is a person, who may be named by a pronoun.
PEOPLE = frozenset(
    {
        Kind.DIRECTOR,
        Kind.SCREENWRITER,
        Kind.CAST,
        Kind.COMPOSER,
        Kind.CINEMATOGRAPHER,
        Kind.COSTUME_DESIGNER,
        Kind.EDITOR,
        Kind.PRODUCER,
    }
)


class Relation(NamedTuple):
    """
    One thing a film is linked to, with the kind of link: its director Park Chan-wook,
    its genre horror film, its decade "2010s".
    """

    kind: Kind
    value: URIRef | str


def decade(year: int) -> Relation:
    """The decade relation of a year: "2010s" for 2014."""
    return Relation(Kind.DECADE, f"{year // 10 * 10}s")


class FilmRelations:
    """
    The relations of each film, and the films that have each relation.

    A film's genres include their broader genres, so that a psychological horror film is
    also a horror film. Only broader genres that are the genre of some film themselves
    are added: the classes above them ("fiction", "work of art") are not what a user
    asks for. A film's year is that of its earliest publication date, and gives its
    decade.
    """

    def __init__(
        self,
        relations: dict[URIRef, frozenset[Relation]],
        years: dict[URIRef, int] | None = None,
        genders: dict[URIRef, str] | None = None,
    ) -> None:
        self._relations = relations
        self._years = years or {}
        # "male" or "female" for the people of the relations whose gender the graph gives.
        self.genders = genders or {}
        self.films = frozenset(relations)
        films_with: dict[Relation, set[URIRef]] = defaultdict(set)
        for film, film_relations in relations.items():
            for relation in film_relations:
                films_with[relation].add(film)
        self._films_with = {relation: frozenset(films) for relation, films in films_with.items()}

    @classmethod
    def from_graph(cls, graph: KnowledgeGraph, film_classes: frozenset[URIRef]) -> "FilmRelations":
        """
        The relations of the films of ``graph``, the instances of ``film_classes``.

        For recommendations these are film and its subclasses, without film series: a
        series is not something to watch.
        """
        started = time.perf_counter()
        found: dict[URIRef, set[Relation]] = {
            film: set()
            for film, kind in graph.subject_objects(INSTANCE_OF)
            if kind in film_classes and isinstance(film, URIRef)
        }
        # A film without a title cannot be named in a recommendation (11 in the course
        # graph, such as the Titanic of 1997).
        found = {
            film: relations
            for film, relations in found.items()
            if next(graph.objects(film, RDFS.label), None) is not None
        }
        # One object per distinct relation, shared by all the films that have it.
        interned: dict[Relation, Relation] = {}

        def add(film: URIRef, relation: Relation) -> None:
            found[film].add(interned.setdefault(relation, relation))

        for kind, codes in _PREDICATES.items():
            for code in codes:
                for film, value in graph.subject_objects(URIRef(PREDICATE_NAMESPACE + code)):
                    if film in found and isinstance(value, URIRef):
                        add(film, Relation(kind, value))

        genres = {relation.value for relation in interned if relation.kind is Kind.GENRE}
        broader = _broader_genres(graph, genres)
        for film, relations in found.items():
            for relation in [relation for relation in relations if relation.kind is Kind.GENRE]:
                for genre in broader[relation.value]:
                    add(film, Relation(Kind.GENRE, genre))

        years: dict[URIRef, int] = {}
        for film, date in graph.subject_objects(PUBLICATION_DATE):
            year = _YEAR.match(str(date))
            if film in found and year is not None:
                years[film] = min(int(year[1]), years.get(film, int(year[1])))
        for film, year in years.items():
            add(film, decade(year))

        people = {relation.value for relation in interned if relation.kind in PEOPLE}
        genders = {
            person: _GENDERS[gender]
            for person, gender in graph.subject_objects(SEX_OR_GENDER)
            if person in people and gender in _GENDERS
        }
        index = cls(
            {film: frozenset(relations) for film, relations in found.items()}, years, genders
        )
        logger.info(
            "Film relations indexed: %d films, %d distinct relations in %.1fs",
            len(index.films),
            len(interned),
            time.perf_counter() - started,
        )
        return index

    def __len__(self) -> int:
        return len(self.films)

    def of(self, film: URIRef) -> frozenset[Relation]:
        """The relations of a film; none for anything that is not a film."""
        return self._relations.get(film, frozenset())

    def year(self, film: URIRef) -> int | None:
        """The year a film came out, or None when the graph has no date for it."""
        return self._years.get(film)

    def films_with(self, relation: Relation) -> frozenset[URIRef]:
        """The films that have a relation."""
        return self._films_with.get(relation, frozenset())

    def frequency(self, relation: Relation) -> int:
        """How many films have a relation."""
        return len(self.films_with(relation))

    def share(self, relation: Relation) -> float:
        """The share of all films that have a relation, between 0 and 1."""
        return self.frequency(relation) / len(self.films) if self.films else 0.0


def _broader_genres(graph: KnowledgeGraph, genres: set[URIRef]) -> dict[URIRef, frozenset[URIRef]]:
    """For each genre, the genres among ``genres`` above it through "subclass of" (P279)."""
    broader = {}
    for genre in genres:
        above: set[URIRef] = set()
        frontier = [genre]
        while frontier:
            for parent in graph.objects(frontier.pop(), SUBCLASS_OF):
                if isinstance(parent, URIRef) and parent not in above:
                    above.add(parent)
                    frontier.append(parent)
        broader[genre] = frozenset((above & genres) - {genre})
    return broader
