"""Label index of the knowledge graph used to find entities and relations by name."""

import logging
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rapidfuzz import fuzz, process
from rdflib import RDFS, URIRef

from atai_agent.kg.graph import ENTITY_NAMESPACE, KnowledgeGraph

logger = logging.getLogger(__name__)

PREDICATE_NAMESPACE = "http://www.wikidata.org/prop/direct/"
INSTANCE_OF = URIRef(PREDICATE_NAMESPACE + "P31")
SUBCLASS_OF = URIRef(PREDICATE_NAMESPACE + "P279")
GENRE = URIRef(PREDICATE_NAMESPACE + "P136")
FILM = URIRef(ENTITY_NAMESPACE + "Q11424")
FILM_SERIES = URIRef(ENTITY_NAMESPACE + "Q24856")
FILM_TRILOGY = URIRef(ENTITY_NAMESPACE + "Q13593818")
HUMAN = URIRef(ENTITY_NAMESPACE + "Q5")

_WORD = re.compile(r"\w+")
# Separator between a title and its subtitle: a colon, or a dash between spaces.
_SUBTITLE = re.compile(r"\s*:\s*|\s+[-\u2013\u2014]\s+")
# Subtitles that only number a work, such as "Part 2", and name nothing on their own.
_NUMBERING = re.compile(r"(?:part|volume|vol|chapter|episode|book|season)\s+\w+", re.IGNORECASE)
# Generational suffixes written after a family name: "Robert Downey Jr.".
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
# Shorter last words are mostly initials, as in "Ice-T".
_MIN_FAMILY_NAME_CHARACTERS = 3
# Many family names are also ordinary words, used far more often in titles than by
# people ("Best", "Love"). A family name is only indexed when its bearers make up at
# least this share of the entities whose label contains it; people who have it as a
# first name are not counted.
_MIN_FAMILY_NAME_SHARE = 0.25


@dataclass(frozen=True)
class Token:
    """A word of a text in normalized form, with its character offsets in that text."""

    text: str
    start: int
    end: int


def normalize(text: str) -> str:
    """
    Fold case and accents and reduce punctuation to word boundaries.

    Labels and questions go through the same function, so "Céline Sciamma" matches
    "celine sciamma" and "The Cat o' Nine Tails" matches "the cat o nine tails".
    """
    return " ".join(token.text for token in tokenize(text))


def tokenize(text: str) -> list[Token]:
    """Split a text into normalized words, keeping their offsets in the original text."""
    return [
        Token(_fold(match.group()), match.start(), match.end()) for match in _WORD.finditer(text)
    ]


def film_classes(graph: KnowledgeGraph) -> frozenset[URIRef]:
    """
    The classes that count as a movie in a question: film and all its subclasses, e.g.
    "animated film" or "short film", plus film series and film trilogy with theirs.

    Many films in the graph are only an instance of such a subclass, so a check for
    films has to accept the whole family. Television series and episodes stay out, as
    the course defines a movie (OLAT, "Stage 2 – clarification on what counts as a film").
    """
    return (
        subclasses(graph, FILM) | subclasses(graph, FILM_SERIES) | subclasses(graph, FILM_TRILOGY)
    )


def subclasses(graph: KnowledgeGraph, root: URIRef) -> frozenset[URIRef]:
    """The class and every class below it through "subclass of" (P279)."""
    classes, frontier = {root}, [root]
    while frontier:
        for child in graph.subjects(SUBCLASS_OF, frontier.pop()):
            if child not in classes:
                classes.add(child)
                frontier.append(child)
    return frozenset(classes)


def film_aliases(key: str, genre: bool) -> list[str]:
    """
    Other names of a normalized label ending in "film", the way questions say them.

    "horror film" is also found as "horror movie" and, being a genre, as "horror":
    "Which documentaries did Martin Scorsese direct?"
    """
    if not key.endswith(" film"):
        return []
    stem = key.removesuffix(" film")
    return [f"{stem} movie", stem] if genre else [f"{stem} movie"]


def subtitle_aliases(label: str) -> list[str]:
    """
    Shorter names under which a title with a subtitle is also known.

    "Star Wars: Episode IV – A New Hope" is also found as "Star Wars A New Hope" and
    "A New Hope", the way people usually write it. A subtitle is not used on its own
    when it is a single, often ordinary word ("Mission: Impossible") or only a number
    ("Mockingjay – Part 2").
    """
    parts = [part for part in _SUBTITLE.split(label) if part]
    if len(parts) < 2:
        return []
    aliases = [f"{parts[0]} {parts[-1]}"]
    if len(parts) > 2:
        # "Star Wars Episode IV": the title and its numbering, without the last part.
        aliases.append(f"{parts[0]} {parts[1]}")
    subtitle = parts[-1]
    if len(tokenize(subtitle)) > 1 and not _NUMBERING.fullmatch(subtitle):
        aliases.append(subtitle)
    return aliases


def family_name(label: str) -> str | None:
    """
    The normalized family name in a person's label: its last word, before a
    generational suffix ("Robert Downey Jr." gives "downey").

    A title after a comma is not part of the name ("Joseph II, Holy Roman Emperor"), and
    a name of a single word has no family name.
    """
    words = [token.text for token in tokenize(label.split(",")[0])]
    while len(words) > 2 and words[-1] in _NAME_SUFFIXES:
        words.pop()
    if len(words) < 2 or len(words[-1]) < _MIN_FAMILY_NAME_CHARACTERS:
        return None
    return words[-1]


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class LabelIndex:
    """
    Maps normalized labels to graph entities and predicates, and terms back to labels.

    Titles with a subtitle are also indexed under their shorter names (see
    "subtitle_aliases"), and labels ending in "film" also as questions say them (see
    "film_aliases"). Several entities can share a label (about 4,500 labels in the
    course graph). Their candidates are ordered so that films come first, then exact
    labels before shorter names, then the entities with the most statements, which is
    the most plausible reading for a movie agent.

    People are also indexed by their family name alone (see "family_name"), separately
    from the labels, as the parser only reads a word as a family name when nothing else
    in the question explains it.
    """

    def __init__(self, graph: KnowledgeGraph) -> None:
        started = time.perf_counter()
        self._labels: dict[URIRef, str] = {}
        entities: dict[str, list[URIRef]] = {}
        aliases: dict[str, list[URIRef]] = {}
        # Titles without their leading article ("Godfather" for The Godfather), which
        # compete with the exact labels on prominence (see "_rank").
        unarticled: dict[str, list[URIRef]] = {}
        self._predicates: dict[str, URIRef] = {}
        # Every entity some film is tagged with as its genre.
        self.genres = frozenset(graph.objects(None, GENRE))

        for term, label in graph.subject_objects(RDFS.label):
            if not isinstance(term, URIRef):
                continue
            self._labels.setdefault(term, str(label))
            key = normalize(str(label))
            if not key:
                continue
            if term.startswith(ENTITY_NAMESPACE):
                _add(entities, key, term)
                article, _, rest = key.partition(" ")
                if article in ("the", "a", "an") and rest:
                    _add(unarticled, rest, term)
                for alias in subtitle_aliases(str(label)):
                    _add(aliases, normalize(alias), term)
                for alias in film_aliases(key, term in self.genres):
                    _add(aliases, alias, term)
            elif term.startswith(PREDICATE_NAMESPACE):
                self._predicates.setdefault(key, term)

        self.film_classes = film_classes(graph)
        # Entities whose own label is the key, as opposed to a shorter name of theirs.
        self._own_label = {key: frozenset(terms) for key, terms in entities.items()}
        self._entities = {}
        # Insertion order rather than a set keeps fuzzy matching over the keys fast.
        keys = dict.fromkeys([*entities, *aliases, *unarticled])
        for key in keys:
            exact = entities.get(key, [])
            exact = exact + [term for term in unarticled.get(key, []) if term not in exact]
            shorter = [term for term in aliases.get(key, []) if term not in exact]
            candidates = exact + shorter
            if len(candidates) > 1:
                candidates = _rank(graph, candidates, set(shorter), self.film_classes)
            self._entities[key] = tuple(candidates)
        self._keys = list(self._entities)
        self.max_tokens = max((key.count(" ") + 1 for key in self._keys), default=0)
        self._family_names, self._first_names = _family_names(graph, self._labels)
        logger.info(
            "Label index built: %d entity labels, %d predicate labels, %d family names in %.1fs",
            len(self._entities),
            len(self._predicates),
            len(self._family_names),
            time.perf_counter() - started,
        )

    def entities(self, key: str) -> tuple[URIRef, ...]:
        """Entities named exactly "key" (normalized label or shorter name), most plausible first."""
        return self._entities.get(key, ())

    def labelled_exactly(self, key: str) -> frozenset[URIRef]:
        """Entities whose label is exactly "key": The Godfather is not one for "godfather"."""
        return self._own_label.get(key, frozenset())

    def people_named(self, family_name: str) -> tuple[URIRef, ...]:
        """People with this normalized family name, e.g. "nolan", most credited first."""
        return self._family_names.get(family_name, ())

    def mostly_first_name(self, word: str) -> bool:
        """
        Whether more people have ``word`` as their first name than as their family name.

        "steven" is the family name of the actor Carl Steven alone, and the first name
        of many directors.
        """
        return self._first_names[word] > len(self.people_named(word))

    def closest_entity_labels(
        self, text: str, min_score: float, limit: int = 3
    ) -> list[tuple[str, float]]:
        """
        Normalized entity labels most similar to "text", with their score (0 to 100).

        Used for misspelled names. The score is the normalized edit-distance similarity,
        so "interstelar" and "interstellar" score about 96.
        """
        matches = process.extract(
            normalize(text), self._keys, scorer=fuzz.ratio, score_cutoff=min_score, limit=limit
        )
        return [(key, score) for key, score, _ in matches]

    def predicates(self) -> dict[str, URIRef]:
        """Normalized predicate label to predicate, e.g. "director" to wdt:P57."""
        return dict(self._predicates)

    def label(self, term: URIRef) -> str | None:
        return self._labels.get(term)


def _add(index: dict[str, list[URIRef]], key: str, term: URIRef) -> None:
    candidates = index.setdefault(key, [])
    if term not in candidates:
        candidates.append(term)


def _rank(
    graph: KnowledgeGraph,
    candidates: list[URIRef],
    aliased: set[URIRef],
    film_classes: frozenset[URIRef],
) -> list[URIRef]:
    def key(entity: URIRef) -> tuple[bool, bool, int]:
        is_film = any(kind in film_classes for kind in graph.objects(entity, INSTANCE_OF))
        statements = sum(1 for _ in graph.predicate_objects(entity))
        return (not is_film, entity in aliased, -statements)

    return sorted(candidates, key=key)


def _family_names(
    graph: KnowledgeGraph, labels: dict[URIRef, str]
) -> tuple[dict[str, tuple[URIRef, ...]], Counter[str]]:
    """
    People by normalized family name, the most credited first, and how many people
    have each word as their first name.

    A person's credits are the statements that point to them, which in a movie graph
    are mostly films naming them as director, writer or cast member. "nolan" thus lists
    Christopher Nolan before Jonathan Nolan.
    """
    people = set(graph.subjects(INSTANCE_OF, HUMAN))
    bearers: dict[str, list[URIRef]] = {}
    other_labels: Counter[str] = Counter()
    first_names: Counter[str] = Counter()
    for term, label in labels.items():
        if not term.startswith(ENTITY_NAMESPACE):
            continue
        if term in people:
            name = family_name(label)
            if name:
                _add(bearers, name, term)
                first_names[tokenize(label)[0].text] += 1
        else:
            other_labels.update({token.text for token in tokenize(label)})

    def credited(person: URIRef) -> int:
        return sum(1 for _ in graph.subject_predicates(person))

    index = {}
    for name, named in bearers.items():
        if len(named) < _MIN_FAMILY_NAME_SHARE * (len(named) + other_labels[name]):
            continue
        index[name] = tuple(sorted(named, key=lambda person: (-credited(person), person)))
    return index, first_names
