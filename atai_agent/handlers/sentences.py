"""
Fixed sentences for answers written for a person, per relation of the graph.

They are used whenever the language model's wording is not available: before the model
has loaded, when it is slow, when the grounding check rejects its sentence, and for
yes/no answers, which never go to the model. They state the graph's answers and
nothing else, so they are always correct; the course's graded format ("The factual
answer is: Label (QID)") is not built here.
"""

import re
from dataclasses import dataclass

from rdflib import URIRef

from atai_agent.kg.labels import PREDICATE_NAMESPACE
from atai_agent.nlu.relations import DDIS_NAMESPACE


@dataclass(frozen=True)
class Phrase:
    """
    How a relation reads in a sentence.

    ``tail`` links the entity to its answers ("Jaws" "was directed by" "Steven
    Spielberg"); ``head`` links a person to the works ("Steven Spielberg" "directed"
    "Jaws"), when the relation has such a reading.
    """

    tail: str
    head: str | None = None


def _predicate(name: str) -> URIRef:
    if name.startswith("ddis:"):
        return URIRef(DDIS_NAMESPACE + name.removeprefix("ddis:"))
    return URIRef(PREDICATE_NAMESPACE + name)


PHRASES = {
    _predicate(name): phrase
    for name, phrase in {
        "P57": Phrase("was directed by", "directed"),
        "P58": Phrase("was written by", "wrote"),
        "P86": Phrase("has music composed by", "composed the music for"),
        "P161": Phrase("stars", "starred in"),
        "P725": Phrase("has the voices of", "voiced a role in"),
        "P162": Phrase("was produced by", "produced"),
        "P1431": Phrase("had as executive producer", "was an executive producer of"),
        "P272": Phrase("was produced by", "produced"),
        "P750": Phrase("was distributed by", "distributed"),
        "P344": Phrase("was shot by", "shot"),
        "P1040": Phrase("was edited by", "edited"),
        "P2554": Phrase("had its production design by", "designed the production of"),
        "P2515": Phrase("had its costumes designed by", "designed the costumes of"),
        "P166": Phrase("received"),
        "P1411": Phrase("was nominated for"),
        "P136": Phrase("is classified as"),
        "P495": Phrase("is from"),
        "P364": Phrase("is in"),
        "P407": Phrase("is in"),
        "P915": Phrase("was filmed in"),
        "P840": Phrase("is set in"),
        "P144": Phrase("is based on"),
        "P156": Phrase("is followed by"),
        "P155": Phrase("follows"),
        "P179": Phrase("is part of"),
        "P674": Phrase("has the characters"),
        "P921": Phrase("is about"),
        "P1441": Phrase("appears in"),
        "P800": Phrase("is known for"),
        "P19": Phrase("was born in"),
        "P20": Phrase("died in"),
        "P27": Phrase("is a citizen of"),
        "P1412": Phrase("speaks"),
        "P106": Phrase("works as"),
        "P345": Phrase("has the IMDb identifier"),
        # Places, which the graph describes next to its films.
        "P36": Phrase("has as its capital"),
        "P1376": Phrase("is the capital of", "has as its capital"),
        "P37": Phrase("has as official language"),
        "P38": Phrase("uses the currency"),
        "P35": Phrase("has as head of state"),
        "P6": Phrase("has as head of government"),
        "P30": Phrase("is located in"),
        "P17": Phrase("is in"),
        "P47": Phrase("shares a border with"),
        "ddis:rating": Phrase("has a rating of"),
        "ddis:tag": Phrase("is tagged"),
    }.items()
}
# When a yes/no question names no relation ("Is Tom Hanks in Forrest Gump?"), the link
# to report among several, the most telling first.
LINK_PREFERENCE = tuple(
    _predicate(name) for name in ("P161", "P57", "P58", "P86", "P162", "P272", "P344", "P1040")
)
RELEASE_DATE = _predicate("P577")
BIRTH_DATE = _predicate("P569")
DEATH_DATE = _predicate("P570")
BOX_OFFICE = _predicate("P2142")

# Readable names of relations whose graph label is missing or reads oddly in a
# sentence ("publication date", "award received").
RELATION_NAMES = {
    _predicate(name): text
    for name, text in {
        "P577": "release date",
        "P569": "date of birth",
        "P570": "date of death",
        "P19": "place of birth",
        "P20": "place of death",
        "P166": "award",
        "P1411": "nomination",
        "P161": "cast member",
        "P2142": "box office",
        "P1441": "work it appears in",
        "P800": "notable work",
        "P1657": "MPA rating",
        "P156": "sequel",
        "P155": "prequel",
        "P144": "source",
        "ddis:rating": "rating",
        "ddis:tag": "tag",
    }.items()
}

_MONTHS = (
    "January February March April May June July August September October November December"
).split()
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def spoken_date(value: str) -> str:
    """ "in 1975" for a year, "on March 15, 1972" for a full date, as the value reads."""
    date = _ISO_DATE.fullmatch(value)
    if date is None:
        return f"in {value}"
    year, month, day = date[1], int(date[2]), int(date[3])
    return f"on {_MONTHS[month - 1]} {day}, {year}"


def tail_sentence(predicate: URIRef, entity: str, answers: str, single_value: str = "") -> str:
    """
    The entity and its answers in one sentence ("Jaws was directed by Steven Spielberg.").

    ``single_value`` is the one answer as written, for dates and amounts.
    """
    if predicate == RELEASE_DATE and single_value:
        return f"{entity} came out {spoken_date(single_value)}."
    if predicate == BIRTH_DATE and single_value:
        return f"{entity} was born {spoken_date(single_value)}."
    if predicate == DEATH_DATE and single_value:
        return f"{entity} died {spoken_date(single_value)}."
    if predicate == BOX_OFFICE and single_value:
        return f"{entity} made {single_value} at the box office."
    phrase = PHRASES.get(predicate)
    if phrase is not None:
        return f"{entity} {phrase.tail} {answers}."
    return ""


def head_sentence(predicate: URIRef, person: str, works: str) -> str:
    """A person and the works of the relation ("Steven Spielberg directed Jaws."), if any."""
    phrase = PHRASES.get(predicate)
    if phrase is None or phrase.head is None:
        return ""
    return f"{person} {phrase.head} {works}."
