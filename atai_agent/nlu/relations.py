"""Relation detection: finds the graph predicates a question asks about."""

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from rdflib import URIRef

from atai_agent.kg.labels import PREDICATE_NAMESPACE, LabelIndex

DDIS_NAMESPACE = "http://ddis.ch/atai/"


@dataclass(frozen=True)
class RelationMatch:
    """
    Words of a question that refer to a relation, as a token range [start, end).

    A phrase can stand for several predicates, e.g. "country" is the country of
    origin of a film but the citizenship of a person. They are listed in order of
    preference; the parser keeps the first one the entity actually has.
    """

    predicates: tuple[URIRef, ...]
    start: int
    end: int
    # The words do not name the relation; the question implies it ("Which X movie...").
    implied: bool = False
    # Whether the subject of the triple is named before the phrase, as with the verb in
    # "X is based on Y", or after it, as with the noun in "the remakes of X". None when
    # the phrase does not say.
    subject_before: bool | None = None


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern
    predicates: tuple[URIRef, ...]
    # The rule only applies if this also occurs in the question, e.g. "where" for "born".
    context: re.Pattern | None = None
    subject_before: bool | None = None


def _rule(
    pattern: str,
    *predicates: str,
    context: str | None = None,
    subject_before: bool | None = None,
) -> _Rule:
    return _Rule(
        pattern=re.compile(rf"\b(?:{pattern})\b"),
        predicates=tuple(_predicate(name) for name in predicates),
        context=re.compile(rf"\b(?:{context})\b") if context else None,
        subject_before=subject_before,
    )


def _predicate(name: str) -> URIRef:
    if name.startswith("ddis:"):
        return URIRef(DDIS_NAMESPACE + name.removeprefix("ddis:"))
    return URIRef(PREDICATE_NAMESPACE + name)


# The roles in which a person or a company "made" a film: director, screenwriter,
# production company (before producer: "Pixar movies" are the films it produced as a
# company, not the two that credit it as a producer), producer, cast.
_MADE_FILM_NAMES = ("P57", "P58", "P272", "P162", "P161")
MADE_FILM = tuple(_predicate(name) for name in _MADE_FILM_NAMES)


# Phrasings of the relations that questions about movies and people commonly use, matched
# on normalized text. The order matters: specific phrases come before the general ones
# they contain ("director of photography" before "director", "executive producer" before
# "producer"), and the parser tries matches in this order.
_RULES = (
    _rule(r"director of photography|cinematograph\w*|camera operator", "P344"),
    _rule(r"executive producers?", "P1431"),
    _rule(r"distribut(?:or|ors|ed|ion)", "P750"),
    _rule(r"production compan(?:y|ies)|compan(?:y|ies)|studios?", "P272"),
    _rule(r"production design(?:er|ers)?", "P2554"),
    _rule(r"costume design(?:er|ers)?|costumes?", "P2515"),
    _rule(r"film editor|edit(?:or|ors|ed|ing)", "P1040"),
    _rule(r"screen ?plays?|screen ?writ(?:er|ers|ten)|script ?writ(?:er|ers)|scripts?", "P58"),
    # "Who wrote the music for Star Wars?" asks for the composer.
    _rule(r"(?:wr[io]te|written) (?:the )?(?:music|score|soundtrack|songs?)", "P86"),
    _rule(r"wr[io]te|written|writ(?:er|ers)", "P58", "P50"),
    _rule(r"direct(?:ed|or|ors|s)?", "P57"),
    _rule(r"compos(?:er|ers|ed)|music|film score|scored|soundtrack", "P86"),
    _rule(r"voice actors?|voice(?:d|s)?", "P725"),
    # A bare "act" is the verb ("did she act in it?"), not the noun of "the AI Act".
    _rule(
        r"cast(?: members?)?|act(?:s|or|ors|ress|resses|ed|ing)|(?<!the )(?<!ai )(?<!an )act"
        r"|star(?:s|red|ring)?|play(?:s|ed)? in|appear(?:s|ed)? in",
        "P161",
    ),
    _rule(r"(?:is|are|was|were) in", "P161", context="who"),
    _rule(r"genres?|(?:kind|type) of (?:movie|film)", "P136"),
    _rule(r"countr(?:y|ies) of (?:origin|production)", "P495"),
    _rule(r"citizenship|nationality", "P27"),
    _rule(r"countr(?:y|ies)", "P495", "P27", "P17"),
    _rule(r"original language", "P364"),
    _rule(r"languages?|speaks?", "P364", "P407", "P1412"),
    _rule(
        r"(?:release|publication|premiere) date|released?|c[oa]me out|premiered?|published"
        r"|years?",
        "P577",
    ),
    _rule(r"nominat(?:ed|ion|ions)", "P1411"),
    _rule(r"awards?|prizes?|honou?rs?|won|wins?|receiv(?:e|ed)", "P166"),
    # "the IMDb rating" is the user rating, not the IMDb identifier.
    _rule(r"imdb (?:user )?(?:ratings?|scores?)", "ddis:rating"),
    _rule(r"imdb(?! (?:user )?(?:ratings?|scores?))(?: ids?| identifiers?| codes?)?", "P345"),
    _rule(r"produced|made|from", "P495", "P27", context="where"),
    _rule(r"produc(?:er|ers|ed)", "P162", "P272"),
    _rule(r"filming locations?", "P915"),
    _rule(r"shot|filmed", "P344", context="who"),
    _rule(r"filmed|shot", "P915", context="where"),
    _rule(r"set in|takes? place|narrative location", "P840"),
    _rule(r"set", "P840", context="where"),
    # These relations often link a film to other films in both directions, so the word
    # order decides which end is asked for: "What is X based on?" against "Which movies
    # are based on X?". A remake is a derivative work of the original: "the remakes of
    # X" are the tail of X, "X was remade as Y" names X first.
    _rule(r"based on|adapt(?:ed|ation) (?:of|from)", "P144", subject_before=True),
    _rule(r"remakes?", "P4969", subject_before=False),
    _rule(r"remade", "P4969", subject_before=True),
    _rule(r"box office|gross(?:ed)?|earn(?:ed)?", "P2142"),
    _rule(r"money|make|made", "P2142", context="how much"),
    _rule(r"made", "P577", context="when"),
    _rule(r"mpaa?(?: film)? rating|age rating|rated", "P1657", "ddis:rating"),
    _rule(r"(?:user )?ratings?", "ddis:rating"),
    _rule(r"(?:user )?tags?|keywords?", "ddis:tag"),
    _rule(r"sequels?", "P156", subject_before=False),
    _rule(r"followed by", "P156", subject_before=True),
    _rule(r"prequels?", "P155", subject_before=False),
    _rule(r"follows|preceded by", "P155", subject_before=True),
    _rule(r"series|franchise", "P179", "P8345"),
    _rule(r"characters?", "P674"),
    _rule(r"born", "P19", context="where"),
    _rule(r"born", "P569", context="when"),
    _rule(r"place of birth|birth ?place", "P19"),
    _rule(r"date of birth|birth ?date|birthday", "P569"),
    _rule(r"died", "P20", context="where"),
    _rule(r"died", "P509", context="how"),
    _rule(r"place of death", "P20"),
    _rule(r"cause of death", "P509"),
    _rule(r"spouses?|married|wife|husband", "P26"),
    _rule(r"children|child|sons?|daughters?", "P40"),
    _rule(r"father", "P22"),
    _rule(r"mother", "P25"),
    _rule(r"siblings?|brothers?|sisters?", "P3373"),
    _rule(r"occupations?|professions?|jobs?", "P106"),
    _rule(r"educated|studied|alma mater", "P69"),
    _rule(r"gender|sex", "P21"),
    # Who "made" a film is its director, unless an earlier rule gave the word another
    # sense: where (country), when (release date) or how much (box office).
    _rule(r"helm(?:ed|s)?|made|makes?|making", "P57"),
    # Not the "about" of "what about the sequel?", which refers to an earlier message.
    _rule(r"main subject|subject|topic|(?<!what )(?<!how )about", "P921"),
    # "movies by Sofia Coppola", "the film of Sofia Coppola": the person made the film
    # in some role. A bare "by" is left to the verb before it ("directed by").
    _rule(r"(?:movies?|films?) (?:by|of)", *_MADE_FILM_NAMES),
)


class RelationDetector:
    """
    Finds relation phrases in a question.

    Two sources are combined. The rules cover the phrasings people use ("When did
    it come out?" never mentions "publication date"). The labels of the graph's own
    predicates cover every other relation by name, e.g. "MPA film rating".
    """

    def __init__(self, labels: LabelIndex) -> None:
        self._label_predicates = labels.predicates()
        # Longest labels first, so that "country of origin" wins over "country".
        alternatives = sorted(self._label_predicates, key=len, reverse=True)
        self._label_pattern = (
            re.compile(rf"\b(?P<label>{'|'.join(map(re.escape, alternatives))})(?:e?s)?\b")
            if alternatives
            else None
        )

    def find(self, words: list[str]) -> list[RelationMatch]:
        """All relation phrases in the normalized words of a question, rules first."""
        text = " ".join(words)
        starts = word_starts(words)
        matches: list[RelationMatch] = []

        for rule in _RULES:
            if rule.context and not rule.context.search(text):
                continue
            for found in rule.pattern.finditer(text):
                start, end = word_range(starts, found.start(), found.end())
                matches.append(
                    RelationMatch(rule.predicates, start, end, subject_before=rule.subject_before)
                )

        if self._label_pattern:
            for found in self._label_pattern.finditer(text):
                predicate = self._label_predicates[found.group("label")]
                start, end = word_range(starts, found.start(), found.end())
                matches.append(RelationMatch((predicate,), start, end))
        return matches


def word_starts(words: list[str]) -> list[int]:
    """Character offset of each word in the words joined by single spaces."""
    starts, position = [], 0
    for word in words:
        starts.append(position)
        position += len(word) + 1
    return starts


def word_range(starts: list[int], char_start: int, char_end: int) -> tuple[int, int]:
    """Convert a character range of the joined words into a word range."""
    return bisect_right(starts, char_start) - 1, bisect_left(starts, char_end)
