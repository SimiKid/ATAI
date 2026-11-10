"""Entity recognition and linking: finds the graph entities a question mentions."""

import re
from dataclasses import dataclass

from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex, Token

_QUOTES = "'\"`‘’“”"
_OPENING_QUOTE = re.compile(rf"(?:^|(?<=[\s(\[]))[{_QUOTES}]")
_CLOSING_QUOTE = re.compile(rf"[{_QUOTES}](?=[\s?!.,;:)\]]|$)")
# Punctuation that may stand between the end of a title and its closing quote.
_TRAILING_PUNCTUATION = "?!.,;:"

# Words that do not form an entity mention on their own, although some of them are
# labels in the graph ("film", "who").
STOPWORDS = frozenset(
    """
    a an the of in on at by for to from with and or is are was were be been being
    did does do has have had who whom whose what which when where why how many much
    me tell please can could would you your i my it its this that these those there
    give show list know get got some any all other
    movie movies film films
    """.split()
)

# Fuzzy matching only considers word sequences up to this length and from this many
# characters, since very short strings resemble too many labels.
_MAX_FUZZY_WORDS = 10
_MIN_FUZZY_CHARACTERS = 4
# Similarity (0 to 100) a misspelled name needs to reach. 80 allows one wrong, missing,
# extra or swapped letter in a five-letter word ("Rmabo" for "Rambo").
MIN_FUZZY_SCORE = 80.0


@dataclass(frozen=True)
class EntityMention:
    """Words of a question that name an entity, as a token range [start, end)."""

    text: str
    start: int
    end: int
    candidates: tuple[URIRef, ...]
    quoted: bool = False
    fuzzy: bool = False
    # Found through the singular of its last word: "crime films" for "crime film".
    inflected: bool = False
    # A person named by the family name alone: "Nolan" for Christopher Nolan.
    family_name: bool = False

    def overlaps(self, start: int, end: int) -> bool:
        return self.start < end and start < self.end

    def contains(self, other: "EntityMention") -> bool:
        return self.start <= other.start and other.end <= self.end


class EntityLinker:
    """
    Finds entity mentions by looking up the words of a question in the label index.

    Every word sequence that is exactly the label of an entity is a mention. Quoted
    mentions come first, since the course questions quote titles, then longer ones,
    so that "The Father" is preferred to "Father". When nothing matches exactly, a
    fuzzy search tolerates misspellings, and a person may be named by the family name
    alone.
    """

    def __init__(
        self, labels: LabelIndex, min_fuzzy_score: float = MIN_FUZZY_SCORE, max_candidates: int = 10
    ) -> None:
        self.labels = labels
        self.min_fuzzy_score = min_fuzzy_score
        self.max_candidates = max_candidates

    def mentions(self, text: str, tokens: list[Token]) -> list[EntityMention]:
        """All exact mentions in text, most plausible first."""
        words = [token.text for token in tokens]
        found = []
        for start in range(len(words)):
            longest = min(len(words), start + self.labels.max_tokens)
            for end in range(longest, start, -1):
                candidates, inflected = self._lookup(words[start:end])
                if not candidates:
                    continue
                quoted = _is_quoted(text, tokens[start].start, tokens[end - 1].end)
                if not quoted and all(word in STOPWORDS for word in words[start:end]):
                    continue
                if quoted:
                    # A quoted title is meant as written: 'Godfather' is the film with
                    # that label, not The Godfather, which only wins on prominence.
                    own = self.labels.labelled_exactly(" ".join(words[start:end]))
                    candidates = tuple(sorted(candidates, key=lambda term: term not in own))
                found.append(
                    self._mention(
                        text, tokens, start, end, candidates, quoted=quoted, inflected=inflected
                    )
                )
        # Longest match: a mention inside a longer one is part of a bigger name, like
        # "Star" in "Star Wars", and is not considered separately.
        found = [
            mention
            for mention in found
            if not any(other is not mention and other.contains(mention) for other in found)
        ]
        found.sort(key=lambda mention: (not mention.quoted, mention.start - mention.end))
        return found

    def _lookup(self, words: list[str]) -> tuple[tuple[URIRef, ...], bool]:
        """
        Entities labelled with the words, or else with their singular: "crime films"
        names the genre "crime film". Only the last word is inflected, as in English
        plurals. The second value tells whether the singular was needed.
        """
        candidates = self.labels.entities(" ".join(words))
        if candidates:
            return candidates, False
        for singular in _singulars(words[-1]):
            candidates = self.labels.entities(" ".join([*words[:-1], singular]))
            if candidates:
                return candidates, True
        return (), False

    def fuzzy_mentions(
        self, text: str, tokens: list[Token], required: set[int] | None = None, limit: int = 5
    ) -> list[EntityMention]:
        """
        Entity labels closest to the quoted part of the text, or else to its other words.

        When required positions are given, each candidate sequence of words contains at
        least one of them: they are the words that no exact mention explains, where a
        misspelled name is likely to be. Several close labels are returned, so that the
        graph can decide between them ("Celan" is as close to "Clean" as to "Iceland").
        """
        quoted = quoted_range(text)
        if quoted is not None:
            if quoted[1] - quoted[0] < _MIN_FUZZY_CHARACTERS:
                # A short quoted title is taken as written: 'Us' is not respelled 'Gus'.
                return []
            inside = [i for i, token in enumerate(tokens) if quoted[0] <= token.start < quoted[1]]
            if not inside:
                return []
            spans = [(inside[0], inside[-1] + 1)]
        else:
            spans = self._fuzzy_spans(tokens)
            if required is not None:
                spans = [(start, end) for start, end in spans if required & set(range(start, end))]

        found: dict[str, tuple[float, int, int]] = {}
        for start, end in spans:
            phrase = text[tokens[start].start : tokens[end - 1].end]
            for key, score in self.labels.closest_entity_labels(phrase, self.min_fuzzy_score):
                if score == 100:
                    # Exact labels are already among the exact mentions.
                    continue
                previous = found.get(key)
                if previous is None or (score, end - start) > (
                    previous[0],
                    previous[2] - previous[1],
                ):
                    found[key] = (score, start, end)
        best = sorted(found.items(), key=lambda item: (-item[1][0], item[1][1] - item[1][2]))
        return [
            self._mention(
                text,
                tokens,
                start,
                end,
                self.labels.entities(key),
                quoted=quoted is not None,
                fuzzy=True,
            )
            for key, (_, start, end) in best[:limit]
        ]

    def family_name_mentions(
        self, text: str, tokens: list[Token], positions: set[int]
    ) -> list[EntityMention]:
        """
        People named by their family name alone at the given word positions: "Nolan".

        The positions are those of the words nothing else in the question explains. A
        word must also be written like a name, unless the message gives no clue: in
        "Did nolan direct Dunkirk?" the lower case "nolan" is not taken, in "did nolan
        direct dunkirk" it is.
        """
        case_tells = any(written_as_name(text, tokens, i) for i in range(len(tokens)))
        found = []
        for i in sorted(positions):
            if case_tells and not written_as_name(text, tokens, i):
                continue
            people = self.labels.people_named(tokens[i].text)
            if people:
                found.append(self._mention(text, tokens, i, i + 1, people, family_name=True))
        return found

    def _fuzzy_spans(self, tokens: list[Token]) -> list[tuple[int, int]]:
        spans = []
        for start in range(len(tokens)):
            for end in range(start + 1, min(len(tokens), start + _MAX_FUZZY_WORDS) + 1):
                words = [token.text for token in tokens[start:end]]
                if all(word in STOPWORDS for word in words):
                    continue
                if len(" ".join(words)) >= _MIN_FUZZY_CHARACTERS:
                    spans.append((start, end))
        return spans

    def _mention(
        self,
        text: str,
        tokens: list[Token],
        start: int,
        end: int,
        candidates: tuple[URIRef, ...],
        **flags: bool,
    ) -> EntityMention:
        return EntityMention(
            text=text[tokens[start].start : tokens[end - 1].end],
            start=start,
            end=end,
            candidates=candidates[: self.max_candidates],
            **flags,
        )


def written_as_name(text: str, tokens: list[Token], position: int) -> bool:
    """
    Whether the word at the position starts with a capital letter, as names do.

    The first word does not count, since every sentence starts with a capital.
    """
    return position > 0 and text[tokens[position].start].isupper()


def _singulars(word: str) -> list[str]:
    """Possible singulars of a plural: "films", "heroes" and "comedies" ("comedy")."""
    if len(word) < 4 or not word.endswith("s"):
        return []
    forms = [word[:-1]]
    if word.endswith("es"):
        forms.append(word[:-2])
    if word.endswith("ies"):
        forms.append(word[:-3] + "y")
    return forms


def _is_quoted(text: str, start: int, end: int) -> bool:
    """Whether the characters [start, end) are enclosed in quote marks."""
    while end < len(text) and text[end] in _TRAILING_PUNCTUATION:
        end += 1
    return start > 0 and text[start - 1] in _QUOTES and end < len(text) and text[end] in _QUOTES


def quoted_range(text: str) -> tuple[int, int] | None:
    """
    Character range between the first opening and the last closing quote mark.

    Taking the outermost pair keeps apostrophes inside a title, as in
    'The Cat o' Nine Tails'.
    """
    opening = _OPENING_QUOTE.search(text)
    if opening is None:
        return None
    closings = [match.start() for match in _CLOSING_QUOTE.finditer(text, opening.end())]
    if not closings or closings[-1] <= opening.end():
        return None
    return opening.end(), closings[-1]
