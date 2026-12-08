"""
Words for films and relations in the replies of the recommendation dialogue.

A recommendation is explained by the relations its films share with the liked ones, so
every kind of relation needs a phrase: "directed by Park Chan-wook", "horror films from
the 2010s", "with costumes by Milena Canonero".
"""

import re
from collections.abc import Iterable, Sequence
from itertools import groupby

from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex
from atai_agent.recommend.films import FilmRelations, Kind, Relation

# What a group of films is, after the noun: "films directed by X", "films from the 2010s".
_AFTER_NOUN = {
    Kind.DIRECTOR: "directed by {}",
    Kind.SCREENWRITER: "written by {}",
    Kind.CAST: "with {}",
    Kind.COMPOSER: "with music by {}",
    Kind.CINEMATOGRAPHER: "shot by {}",
    Kind.COSTUME_DESIGNER: "with costumes by {}",
    Kind.EDITOR: "edited by {}",
    Kind.PRODUCER: "produced by {}",
    Kind.COMPANY: "made by {}",
    Kind.COUNTRY: "from {}",
    Kind.LANGUAGE: "in {}",
    Kind.SUBJECT: "about {}",
    Kind.SETTING: "set in {}",
    Kind.SERIES: "from the {} series",
    Kind.SOURCE: "based on {}",
    Kind.DECADE: "from the {}",
}
# The same as a verb phrase, in the plural and the singular: "both were directed by X".
_VERB = {
    Kind.DIRECTOR: ("were directed by {}", "was directed by {}"),
    Kind.SCREENWRITER: ("were written by {}", "was written by {}"),
    Kind.CAST: ("star {}", "stars {}"),
    Kind.COMPOSER: ("have music by {}", "has music by {}"),
    Kind.CINEMATOGRAPHER: ("were shot by {}", "was shot by {}"),
    Kind.COSTUME_DESIGNER: ("have costumes by {}", "has costumes by {}"),
    Kind.EDITOR: ("were edited by {}", "was edited by {}"),
    Kind.PRODUCER: ("were produced by {}", "was produced by {}"),
    Kind.COMPANY: ("were made by {}", "was made by {}"),
    Kind.AWARD: ("won or were nominated for the {}", "won or was nominated for the {}"),
}
# The order of the phrases after the noun.
_ORDER = (
    Kind.DIRECTOR,
    Kind.SCREENWRITER,
    Kind.CAST,
    Kind.COSTUME_DESIGNER,
    Kind.COMPOSER,
    Kind.CINEMATOGRAPHER,
    Kind.EDITOR,
    Kind.PRODUCER,
    Kind.COMPANY,
    Kind.SERIES,
    Kind.SOURCE,
    Kind.SUBJECT,
    Kind.SETTING,
    Kind.COUNTRY,
    Kind.LANGUAGE,
    Kind.DECADE,
    Kind.AWARD,
)
NUMBERS = {2: "both", 3: "all three", 4: "all four", 5: "all five"}
# More films of a person, by a pronoun once the reply has named them: "more of his films".
# {0} is the possessive pronoun, {1} the object pronoun.
_MORE_OF_PERSON = {
    Kind.DIRECTOR: "more of {0} films",
    Kind.SCREENWRITER: "more films written by {1}",
    Kind.CAST: "more films with {1}",
    Kind.COMPOSER: "more films with {0} music",
    Kind.CINEMATOGRAPHER: "more films shot by {1}",
    Kind.COSTUME_DESIGNER: "more films with {0} costumes",
    Kind.EDITOR: "more films edited by {1}",
    Kind.PRODUCER: "more films produced by {1}",
}
_PRONOUNS = {"male": ("his", "him"), "female": ("her", "her")}


class Phrasing:
    """Names of films and phrases for relations, from the labels of the graph."""

    def __init__(self, labels: LabelIndex, relations: FilmRelations) -> None:
        self.labels = labels
        self.relations = relations

    def name(self, term: URIRef | str) -> str:
        if isinstance(term, URIRef):
            return self.labels.label(term) or str(term).rsplit("/", 1)[-1]
        return str(term)

    def film(self, film: URIRef) -> str:
        """A film with its year: "Oldboy (2003)"."""
        year = self.relations.year(film)
        return f"{self.name(film)} ({year})" if year is not None else self.name(film)

    def films(self, films: Sequence[URIRef]) -> str:
        return join([self.film(film) for film in films])

    def group(self, relations: Iterable[Relation]) -> str:
        """
        Films with all the given relations, as a noun phrase: "horror films from the
        2010s", "films with costumes by Milena Canonero that won or were nominated for
        the Academy Award for Best Costume Design".
        """
        relations = _without_redundant_language(list(dict.fromkeys(relations)))
        genres = [relation for relation in relations if relation.kind is Kind.GENRE]
        noun = _genre_noun([genre_plural(self.name(genre.value)) for genre in genres[:2]])
        phrases = []
        named: list[str] = []
        for kind, same_kind in groupby(self._ordered(relations), key=lambda r: r.kind):
            if kind not in _AFTER_NOUN:
                continue
            names = []
            for relation in same_kind:
                name = self.name(relation.value)
                if name in named:
                    # The director who also wrote the film is named once.
                    continue
                named.append(name)
                names.append(with_article(name) if kind is Kind.COUNTRY else name)
            if names:
                # Two directors share one phrase: "directed by Joel Coen and Ethan Coen".
                phrases.append(_AFTER_NOUN[kind].format(join(names)))
        awards = [relation for relation in relations if relation.kind is Kind.AWARD]
        if awards:
            phrases.append(
                "that won or were nominated for the "
                + join([self.name(award.value) for award in awards], "or the")
            )
        return " ".join([noun, *phrases])

    def statement(self, relations: Sequence[Relation], count: int) -> str:
        """
        What ``count`` liked films have in common, as a sentence without its subject:
        "are horror films from the 2010s", "were directed by Park Chan-wook".
        """
        plural = count != 1
        has_verb = any(relation.kind in _VERB for relation in relations)
        if not plural and not has_verb:
            genres = [relation for relation in relations if relation.kind is Kind.GENRE]
            if genres:
                label = self.name(genres[0].value)
                label = label if label.endswith("film") else f"{label} film"
                article = "an" if label[:1].lower() in "aeiou" else "a"
                return f"is {article} {label}"
        if plural and any(relation.kind is Kind.GENRE for relation in relations):
            return f"are {self.group(relations)}"
        if plural and not has_verb:
            # "are from Japan" rather than "are films from Japan", as in the singular.
            return "are " + self.group(relations).removeprefix("films ")
        parts = []
        rest = [relation for relation in relations if relation.kind not in _VERB]
        for kind, same_kind in groupby(self._ordered(relations), key=lambda r: r.kind):
            if kind in _VERB:
                plural_form, singular_form = _VERB[kind]
                form = plural_form if plural else singular_form
                names = list(dict.fromkeys(self.name(relation.value) for relation in same_kind))
                parts.append(form.format(join(names, "and the" if kind is Kind.AWARD else "and")))
        if rest:
            parts.append(("are " if plural else "is ") + self.group(rest).removeprefix("films "))
        return join(parts)

    def other_films_of(self, person: Relation) -> str:
        """
        The other films of a person, named once: "Martin McDonagh's other films", "other
        films with music by Clint Mansell".
        """
        name = self.name(person.value)
        if person.kind is Kind.DIRECTOR:
            return f"{name}'s other films" if not name.endswith("s") else f"{name}' other films"
        return f"other {self.group([person])}"

    def more_of(self, person: Relation) -> str:
        """
        More films of a person already named in the reply, by a pronoun: "more of his
        films", "more films with her". The name itself when the graph gives no gender.
        """
        pattern = _MORE_OF_PERSON.get(person.kind)
        gender = self.relations.genders.get(person.value)
        if pattern is None or gender not in _PRONOUNS:
            return f"more {self.group([person])}"
        return pattern.format(*_PRONOUNS[gender])

    def subject(self, count: int, first: URIRef | None = None) -> str:
        """The subject of a statement on the liked films: "Both", "All three", "Heat"."""
        if count == 1 and first is not None:
            return self.name(first)
        return NUMBERS.get(count, f"all {count}").capitalize()

    def split(
        self, relations: Sequence[Relation], said: str = "", count: int = 0
    ) -> tuple[list[Relation], list[Relation], bool]:
        """
        The relations that describe a list of films, split to keep its noun phrase
        short, and whether the reply already says the first part.

        The first part, the genres and one kind of relation, names the list: "films
        directed by Darren Aronofsky". The rest is said in a sentence of its own ("All
        three have music by Clint Mansell too") rather than as a chain of phrases after
        the noun. ``said`` is what the reply says before the list about the ``count``
        liked films ("Both have costumes by Mary Zophres."): the kind of relation it
        names comes first, and when it says the whole first part, the list needs no
        name of its own ("Here are three more").
        """
        relations = _without_redundant_language(list(dict.fromkeys(relations)))

        def is_said(part: list[Relation]) -> bool:
            # A whole statement, so that "are horror films" is not taken as said by
            # "All three are horror films from the 2010s".
            statement = f" {self.statement(part, count)}" if part and count else None
            return statement is not None and any(statement + end in said for end in ".,")

        kinds = [r.kind for r in self._ordered(relations) if r.kind is not Kind.AWARD]
        first = next(
            (kind for kind in kinds if is_said([r for r in relations if r.kind is kind])),
            kinds[0] if kinds else None,
        )
        head = [relation for relation in relations if relation.kind in (Kind.GENRE, first)]
        named = {self.name(relation.value) for relation in head}
        # The director who also wrote the films is named once, as in a group.
        rest = [
            relation
            for relation in relations
            if relation not in head and self.name(relation.value) not in named
        ]
        return head, rest, is_said(head)

    def addition(self, relations: Sequence[Relation], count: int, after_group: bool) -> str:
        """
        What all ``count`` films of a list also have, as a sentence: "All three have
        music by Clint Mansell too." ``after_group`` tells that the list was already
        described, which the sentence adds to.
        """
        subject = "It" if count == 1 else self.subject(count)
        too = " too" if after_group else ""
        return f"{subject} {self.statement(relations, count)}{too}."

    def _ordered(self, relations: Iterable[Relation]) -> list[Relation]:
        return sorted(
            (relation for relation in relations if relation.kind in _ORDER),
            key=lambda relation: _ORDER.index(relation.kind),
        )


def genre_plural(label: str) -> str:
    """
    A genre as the plural noun for its films: "horror film" gives "horror films", "film
    based on literature" "films based on literature", "film adaptation" "film
    adaptations", "thriller" "thriller films".
    """
    if label.endswith(" film"):
        return label + "s"
    words = label.split()
    if words[0] == "film" and len(words) > 1:
        if words[1] in ("based", "about", "set", "with", "of", "in"):
            return "films " + " ".join(words[1:])
        return label + "s"
    return f"{label} films"


def _genre_noun(plurals: list[str]) -> str:
    """
    The noun for films of up to two genres: "horror films", "horror and mystery films",
    "films" without a genre. Two genres of the same name are named once.
    """
    plurals = list(dict.fromkeys(plurals))
    if len(plurals) == 2 and all(
        plural.endswith(" films") and not plural.startswith("films ") for plural in plurals
    ):
        return f"{plurals[0].removesuffix(' films')} and {plurals[1]}"
    return join(plurals, "and") or "films"


def _without_redundant_language(relations: list[Relation]) -> list[Relation]:
    """The relations without the language when a country is named."""
    if any(relation.kind is Kind.COUNTRY for relation in relations):
        # "from South Korea" already says "in Korean" for most of its films.
        return [relation for relation in relations if relation.kind is not Kind.LANGUAGE]
    return relations


def genre_name(label: str) -> str:
    """A genre as an answer would name it: "horror" for "horror film"."""
    return label.removesuffix(" film")


# Countries whose name takes "the": "from the United Kingdom".
_WITH_ARTICLE = re.compile(r"^(?:United|Czech Republic|Netherlands|Philippines|Soviet Union)\b")


def with_article(country: str) -> str:
    return f"the {country}" if _WITH_ARTICLE.match(country) else country


def join(items: Sequence[str], word: str = "and") -> str:
    """ "A", "A and B", "A, B and C"."""
    items = [item for item in items if item]
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"
