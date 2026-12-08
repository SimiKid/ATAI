"""
Reading what a user wants from a message of a recommendation dialogue.

"I enjoyed The Handmaiden and Decision to Leave", "something scary from the 90s, but no
slashers", "I've already seen Oldboy": a message names films the user liked, disliked or
has seen, genres, people, countries or languages they want or do not want, and a period.
Titles and names are found by the entity linker of the question parser; whether a film
was liked or not is read from the words before it in its clause ("didn't like", "not",
"seen").
"""

import re
from dataclasses import dataclass, field

from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex, normalize, tokenize
from atai_agent.nlu.entities import EntityLinker, EntityMention
from atai_agent.recommend.films import FilmRelations, Kind, Relation

# A genre, country or language must describe at least this many films to be offered as
# a preference: a label shared by two films is more likely a word that happens to be a
# genre's name.
MIN_FILMS = 3

# Kinds of relation a person can have to a film, in the order used when the films
# of a person are as many in two roles.
PERSON_KINDS = (
    Kind.DIRECTOR,
    Kind.CAST,
    Kind.SCREENWRITER,
    Kind.COMPOSER,
    Kind.COSTUME_DESIGNER,
    Kind.CINEMATOGRAPHER,
    Kind.PRODUCER,
    Kind.EDITOR,
)

# Words before a name that say which role is meant: "directed by Nolan", "with Tom Hanks".
_ROLE_CUES = (
    (re.compile(r"\b(?:directed by|director|by)\s*$"), Kind.DIRECTOR),
    (re.compile(r"\b(?:with|starring|actor|actress|stars?)\s*$"), Kind.CAST),
    (re.compile(r"\b(?:written by|writer|screenwriter)\s*$"), Kind.SCREENWRITER),
    (re.compile(r"\b(?:music by|composer|score by)\s*$"), Kind.COMPOSER),
    (re.compile(r"\b(?:costumes? by|costume designer)\s*$"), Kind.COSTUME_DESIGNER),
)

# Moods and common words for genres, by the label of the genre they stand for.
_MOOD_GENRES = {
    "scary": "horror film",
    "creepy": "horror film",
    "spooky": "horror film",
    "frightening": "horror film",
    "funny": "comedy film",
    "fun": "comedy film",
    "hilarious": "comedy film",
    "comedic": "comedy film",
    # "something to cheer me up", "a movie to make me laugh"
    "cheer": "comedy film",
    "laugh": "comedy film",
    # "something lighter maybe"
    "lighter": "comedy film",
    "uplifting": "comedy film",
    "sad movie": "drama film",
    "sad film": "drama film",
    "something sad": "drama film",
    "tearjerker": "drama film",
    "cry": "drama film",
    "emotional": "drama film",
    "exciting": "action film",
    "adrenaline": "action film",
    "intense": "thriller film",
    "mysterious": "mystery film",
    "war": "war film",
    "family": "family film",
    "children": "children's film",
    "kid": "children's film",
    "romcom": "romantic comedy",
    "rom com": "romantic comedy",
    "superhero": "superhero film",
    "christmas": "Christmas film",
    "heist": "heist film",
    "spy": "spy film",
    "zombie": "zombie film",
    "zombies": "zombie film",
    "light hearted": "comedy film",
    "lighthearted": "comedy film",
    "feel good": "comedy film",
    "romantic": "romance film",
    "love story": "romance film",
    "cartoon": "animated film",
    "cartoons": "animated film",
    "animation": "animated film",
    "sci fi": "science fiction film",
    "scifi": "science fiction film",
    "action packed": "action film",
    "suspenseful": "thriller film",
    "thrilling": "thriller film",
    "biopic": "biographical film",
    "true story": "biographical film",
    "kids": "children's film",
}

# Nationality words, which name a language in the graph ("French") but mean the country
# of a film in a request: "a French comedy" is a comedy from France, not any film with
# French dialogue. "in French" keeps the language.
_NATIONALITIES = {
    "american": "United States of America",
    "british": "United Kingdom",
    "french": "France",
    "german": "Germany",
    "italian": "Italy",
    "spanish": "Spain",
    "japanese": "Japan",
    "korean": "South Korea",
    "south korean": "South Korea",
    "chinese": "People's Republic of China",
    "indian": "India",
    "russian": "Russia",
    "swedish": "Sweden",
    "danish": "Denmark",
    "australian": "Australia",
    "canadian": "Canada",
    "mexican": "Mexico",
    "brazilian": "Brazil",
    "iranian": "Iran",
}
_IN_A_LANGUAGE = re.compile(r"\b(?:in|speaking|spoken|language)\s*$")

# Words before a title or a genre that say the user does not want it, or has seen it.
_NEGATIVE = re.compile(
    r"\b(?:not|no|never|nothing|without|except|hate[sd]?|dislike[sd]?|can ?t stand|avoid"
    r"|(?:didn|don|doesn) t (?:like|love|enjoy|want|care for)|other than|instead of"
    r"|rather than)\b"
)
_SEEN = re.compile(r"\b(?:seen|watched|saw|know)\b")
# A clause ends at a sentence mark or at "but"; "anything but" is a negation instead.
_CLAUSE_END = re.compile(r"[.;!?]|\bbut\b")
# An answer word that opens a clause and says nothing about what follows: "No, I liked X".
_ANSWER_WORD = re.compile(r"^\s*(?:no|nope|yes|yeah|yep|ok|okay|well|hmm)\s*[,!.]\s*")
# A verb right before a title in a message without capitals, "i liked heat", or before
# a list of titles, "i liked heat and collateral".
_LIKING = re.compile(
    r"\b(?:like|liked|love|loved|enjoy|enjoyed|adore|adored|seen|watched|saw|favou?rite)"
    r"(?:\s+(?:the\s+)?|\b.*(?:,|\band|\bor)\s*)$"
)
# Words that choose an option or a film shown: "the second one", "the last one".
_CHOICE_WORDS = frozenset(
    "the a first second third last other former latter 1st 2nd 3rd one ones".split()
)
# Words that make no title on their own in a message without capitals: "i am", "it is".
_FUNCTION_WORDS = frozenset(
    "i am you we he she it they me my is are was be do does did so go that this what who "
    "the a an and or but not no yes ok okay good".split()
)
# Nouns after a description of a film: "a war movie".
_FILM_NOUNS = frozenset("movie movies film films one".split())
# An article right before some words makes them a description: "a scary movie".
_ARTICLE_BEFORE = re.compile(r"\b(?:a|an|some|any|another)\s*$")
_ANYTHING_BUT = re.compile(r"\b(anything|everything|nothing)\s+but\b", re.IGNORECASE)
# "I watched Star Wars and Gandhi and I really liked them": the films were liked, not
# only seen.
_LIKED_THEM = re.compile(
    r"\b(?:liked|loved|enjoyed|adored)\s+(?:it|them|both|those|these|that|all)\b"
)
# A word of liking or watching before a word that may be a misspelled title.
_TASTE = re.compile(
    r"\b(?:like[sd]?|love[sd]?|enjoy(?:ed|s)?|adore[sd]?|seen|watched|saw|favou?rites?)\b"
)
# A misspelled title is only looked for in a word of at least this many letters.
MIN_MISSPELLED_LETTERS = 5
# Words that may stand between a word of liking and the titles it lists: "watched Star
# Wars and Ghandi", "liked both the movie Gandhi and ...".
_LIST_WORDS = frozenset("and or the a an both also too movie movies film films".split())
# A wish about the running time, which the graph does not have: "maximum 75 min".
_LENGTH = re.compile(
    r"\b\d+\s*(?:min|mins|minutes?|hours?|hrs?|h)\b|\b(?:running time|runtime|duration)\b"
)

# Periods: "the 90s", "1990s", "'80s", "the eighties", "after 2010", "before 1980",
# "between 1990 and 2000", "recent", "old".
_DECADE = re.compile(r"(?<![\w'])(?:the\s+)?(?:(?P<century>19|20)|')?(?P<tens>\d)0 ?'?s\b")
_DECADE_WORDS = {
    "twenties": 1920,
    "thirties": 1930,
    "forties": 1940,
    "fifties": 1950,
    "sixties": 1960,
    "seventies": 1970,
    "eighties": 1980,
    "nineties": 1990,
}
_BETWEEN = re.compile(r"\bbetween\s+(?P<start>(?:19|20)\d\d)\s+and\s+(?P<end>(?:19|20)\d\d)\b")
_AFTER = re.compile(
    r"\b(?:after|since|from|later than|newer than|post)\s+(?:the\s+year\s+)?"
    r"(?P<year>(?:19|20)\d\d)\b(?!\s*s\b)"
)
_BEFORE = re.compile(
    r"\b(?:before|until|till|older than|up to|pre)\s+(?:the\s+year\s+)?"
    r"(?P<year>(?:19|20)\d\d)\b(?!\s*s\b)"
)
_RECENT = re.compile(r"\b(?:recent|newer|newest|latest|modern)\b")
_OLD = re.compile(r"\b(?:old|older|oldies|classic|classics|vintage)\b")
# What "recent" and "old" mean, as years.
RECENT_FROM = 2015
OLD_UNTIL = 1980
# What "not too old" means.
NOT_OLD_FROM = 1990


@dataclass
class Preferences:
    """
    What one message says about the user's taste.

    Films are given with all their readings (a title may name several films), to be
    resolved together with the other titles (Recommender.resolve).
    """

    liked: list[tuple[URIRef, ...]] = field(default_factory=list)
    disliked: list[tuple[URIRef, ...]] = field(default_factory=list)
    seen: list[tuple[URIRef, ...]] = field(default_factory=list)
    wanted: list[Relation] = field(default_factory=list)
    unwanted: list[Relation] = field(default_factory=list)
    from_year: int | None = None
    to_year: int | None = None
    # The user asked for a running time, which cannot be checked.
    length: bool = False
    # Titles or names after a word of liking that the graph does not have: "Xyzabc".
    unknown: list[str] = field(default_factory=list)

    @property
    def films(self) -> list[tuple[URIRef, ...]]:
        return [*self.liked, *self.disliked, *self.seen]

    def __bool__(self) -> bool:
        return bool(
            self.films
            or self.wanted
            or self.unwanted
            or self.from_year is not None
            or self.to_year is not None
            or self.length
        )


class PreferenceReader:
    """Reads films, genres, people, places and periods from the messages of a dialogue."""

    def __init__(self, relations: FilmRelations, labels: LabelIndex, linker: EntityLinker):
        self.relations = relations
        self.labels = labels
        self.linker = linker
        self._moods = {
            key: genre
            for key, label in _MOOD_GENRES.items()
            if (genre := self._genre(labels.entities(normalize(label)))) is not None
        }

    def read(self, message: str) -> Preferences:
        message = _ANYTHING_BUT.sub(r"\1 except", message)
        preferences = Preferences()
        self._read_periods(message.lower(), preferences)
        tokens = tokenize(message)
        mentions = self.linker.mentions(message, tokens)
        taken: list[EntityMention] = []
        for mention in sorted(mentions, key=lambda mention: mention.start):
            if any(mention.overlaps(other.start, other.end) for other in taken):
                continue
            if self._read_mention(message, tokens, mention, mentions, preferences):
                taken.append(mention)
        self._read_misspelled(message, tokens, taken, preferences)
        self._read_moods(message, tokens, taken, preferences)
        if preferences.seen and not preferences.liked:
            liked = _LIKED_THEM.search(message.lower())
            # Only the words right before "liked" can negate it: the title "Much Ado
            # About Nothing" earlier in the clause does not.
            before = _clause_before(message, liked.start()).split()[-3:] if liked else []
            if liked and not _NEGATIVE.search(" ".join(before)):
                preferences.liked, preferences.seen = preferences.seen, []
        preferences.length = _LENGTH.search(message.lower()) is not None
        return preferences

    def genre_of(self, words: str) -> Relation | None:
        """The genre some words name ("horror", "sci-fi"), or None."""
        key = normalize(words)
        genre = self._moods.get(key) or self._genre(self.labels.entities(key))
        return Relation(Kind.GENRE, genre) if genre is not None else None

    def _read_mention(
        self,
        message: str,
        tokens,
        mention: EntityMention,
        mentions: list[EntityMention],
        preferences: Preferences,
    ) -> bool:
        before = _clause_before(message, tokens[mention.start].start)
        negative = _NEGATIVE.search(before) is not None
        films = tuple(film for film in mention.candidates if film in self.relations.films)
        if films and mention.quoted:
            return self._add_film(films, before, negative, preferences)
        relation = self._nationality(mention, before) or self._description(mention)
        if relation is not None:
            (preferences.unwanted if negative else preferences.wanted).append(relation)
            return True
        named = _written_as_name(message, tokens, mention)
        person = self._person(mention, before) if named else None
        if person is not None:
            (preferences.unwanted if negative else preferences.wanted).append(person)
            return True
        if not films and named:
            films = self._series_films(mention)
        if films and named and not self._modifies_next(mention, mentions):
            return self._add_film(films, before, negative, preferences)
        return False

    def _series_films(self, mention: EntityMention) -> tuple[URIRef, ...]:
        """
        The films of a series a mention names, earliest first: "Star Wars" is no film
        of the graph, but the series of "Star Wars: Episode IV – A New Hope".
        """
        for candidate in mention.candidates:
            films = self.relations.films_with(Relation(Kind.SERIES, candidate))
            if films:
                return tuple(sorted(films, key=lambda film: (self.relations.year(film) or 0, film)))
        return ()

    def _read_misspelled(
        self, message: str, tokens, taken: list[EntityMention], preferences: Preferences
    ) -> None:
        """
        Films named with a spelling mistake: "Ghandi" for Gandhi.

        Only a capitalized word inside a sentence that no title or name explains, in the
        titles listed after a word of liking or watching, is looked up: a fuzzy search on
        every word would find a film for most of them, and "watched Inception with Simone"
        names a friend, not the film Simon.
        """
        unknown_end = -1
        for position, token in enumerate(tokens):
            start = token.start
            if position == unknown_end and message[start].isupper():
                # The next word of an unknown title: "Xyzabc Qwerty".
                preferences.unknown[-1] += message[tokens[position - 1].end : token.end]
                unknown_end = position + 1
                continue
            if (
                position == 0
                or len(token.text) < MIN_MISSPELLED_LETTERS
                or not message[start].isupper()
                or message[:start].rstrip()[-1:] in ".!?"
                or any(other.overlaps(position, position + 1) for other in taken)
                or self.labels.entities(token.text)
            ):
                continue
            if not _listed_after_taste(tokens, position, taken):
                continue
            before = _clause_before(message, start)
            for mention in self.linker.fuzzy_mentions(
                message, tokens, required={position}, limit=3
            ):
                films = tuple(film for film in mention.candidates if film in self.relations.films)
                if films and not any(other.overlaps(mention.start, mention.end) for other in taken):
                    negative = _NEGATIVE.search(before) is not None
                    self._add_film(films, before, negative, preferences)
                    taken.append(mention)
                    break
            else:
                preferences.unknown.append(message[start : token.end])
                unknown_end = position + 1

    def _add_film(
        self, films: tuple[URIRef, ...], before: str, negative: bool, preferences: Preferences
    ) -> bool:
        if _SEEN.search(before) is not None and not negative:
            preferences.seen.append(films)
        elif negative:
            preferences.disliked.append(films)
        else:
            preferences.liked.append(films)
        return True

    def _description(self, mention: EntityMention) -> Relation | None:
        """The genre, country or language a mention names, if it describes enough films."""
        genre = self._genre(mention.candidates)
        if genre is not None:
            return Relation(Kind.GENRE, genre)
        for kind in (Kind.COUNTRY, Kind.LANGUAGE):
            for candidate in mention.candidates:
                if self.relations.frequency(Relation(kind, candidate)) >= MIN_FILMS:
                    return Relation(kind, candidate)
        return None

    def _nationality(self, mention: EntityMention, before: str) -> Relation | None:
        """The country a nationality word stands for ("French" for France), if it has films."""
        country = _NATIONALITIES.get(normalize(mention.text))
        if country is None or _IN_A_LANGUAGE.search(before) is not None:
            return None
        for candidate in self.labels.entities(normalize(country)):
            relation = Relation(Kind.COUNTRY, candidate)
            if self.relations.frequency(relation) >= MIN_FILMS:
                return relation
        return None

    def _genre(self, candidates) -> URIRef | None:
        """The genre among candidates that describes the most films."""
        counts = {
            candidate: self.relations.frequency(Relation(Kind.GENRE, candidate))
            for candidate in candidates
        }
        best = max(counts, key=counts.get, default=None)
        return best if best is not None and counts[best] >= MIN_FILMS else None

    def _person(self, mention: EntityMention, before: str) -> Relation | None:
        """The person a mention names, in the role the words before it give or their main one."""
        for candidate in mention.candidates:
            counts = {
                kind: self.relations.frequency(Relation(kind, candidate)) for kind in PERSON_KINDS
            }
            if not any(counts.values()):
                continue
            for cue, kind in _ROLE_CUES:
                if cue.search(before) is not None and counts[kind]:
                    return Relation(kind, candidate)
            return Relation(max(PERSON_KINDS, key=counts.get), candidate)
        return None

    def _modifies_next(self, mention: EntityMention, mentions: list[EntityMention]) -> bool:
        """
        Whether a one-word title is the first word of a description that follows it:
        "South" in "South Korean films" is not the film South.
        """
        if mention.end - mention.start > 1:
            return False
        return any(
            other.start == mention.end and self._description(other) is not None
            for other in mentions
        )

    def _read_moods(
        self, message: str, tokens, taken: list[EntityMention], preferences: Preferences
    ) -> None:
        words = [token.text for token in tokens]
        for size in (2, 1):
            for start in range(len(words) - size + 1):
                if any(other.overlaps(start, start + size) for other in taken):
                    continue
                genre = self._moods.get(" ".join(words[start : start + size]))
                if genre is None:
                    continue
                relation = Relation(Kind.GENRE, genre)
                if relation in preferences.wanted or relation in preferences.unwanted:
                    continue
                before = _clause_before(message, tokens[start].start)
                negative = _NEGATIVE.search(before) is not None
                (preferences.unwanted if negative else preferences.wanted).append(relation)

    def _read_periods(self, text: str, preferences: Preferences) -> None:
        between = _BETWEEN.search(text)
        if between is not None:
            preferences.from_year = int(between["start"])
            preferences.to_year = int(between["end"])
            return
        decade = _DECADE.search(text)
        if decade is not None:
            start = _decade_start(decade["century"], int(decade["tens"]))
            preferences.from_year, preferences.to_year = start, start + 9
        for word, start in _DECADE_WORDS.items():
            if re.search(rf"\b{word}\b", text):
                preferences.from_year, preferences.to_year = start, start + 9
        after, before = _AFTER.search(text), _BEFORE.search(text)
        if after is not None:
            preferences.from_year = int(after["year"])
        if before is not None:
            preferences.to_year = int(before["year"])
        if preferences.from_year is not None or preferences.to_year is not None:
            return
        old = _OLD.search(text)
        if old is not None:
            if _NEGATIVE.search(_clause_before(text, old.start())) is not None:
                preferences.from_year = NOT_OLD_FROM
            else:
                preferences.to_year = OLD_UNTIL
        elif _RECENT.search(text) is not None:
            preferences.from_year = RECENT_FROM


def _decade_start(century: str | None, tens: int) -> int:
    """The first year of a decade: "90s" is 1990, "10s" 2010, "1920s" 1920."""
    if century is not None:
        return int(century) * 100 + tens * 10
    # Without a century, the decades up to the current one are this century's.
    return (2000 if tens <= 2 else 1900) + tens * 10


def _listed_after_taste(tokens, position: int, taken: list[EntityMention]) -> bool:
    """
    Whether the word at ``position`` follows a word of liking or watching, directly or
    after titles already read and the words that join them: "Ghandi" in "I watched Star
    Wars and Ghandi", but not "Simone" in "I watched Inception with Simone".
    """
    index = position - 1
    while index >= 0:
        title = next((mention for mention in taken if mention.start <= index < mention.end), None)
        if title is not None:
            index = title.start - 1
            continue
        word = tokens[index].text
        if _TASTE.fullmatch(word):
            return True
        if word not in _LIST_WORDS:
            return False
        index -= 1
    return False


def _clause_before(message: str, position: int) -> str:
    """The lower-case words of the clause before a position: "i didn't like" for a title."""
    text = message[:position]
    ends = list(_CLAUSE_END.finditer(text.lower()))
    if ends:
        text = text[ends[-1].end() :]
    text = text.lower().replace("'", " ").replace("’", " ")
    return _ANSWER_WORD.sub("", text)


def _written_as_name(message: str, tokens, mention: EntityMention) -> bool:
    """
    Whether a mention is written like a title or a name.

    A capital letter tells, except at the start of the message, where every sentence
    has one: there only a title of several words counts ("No, I liked Heat" does not name
    the film "Nô"). In a message whose only capitals are its first letter and the word
    "I", the case tells nothing: a mention of several words counts, and a single word
    only right after "liked", "seen" or the like ("i like heat", but not "more of his
    films").
    """
    capitalized = [
        position
        for position, token in enumerate(tokens)
        if position > 0 and message[token.start].isupper() and token.text != "i"
    ]
    if not capitalized:
        words = [token.text for token in tokens[mention.start : mention.end]]
        if _FUNCTION_WORDS.issuperset(words):
            # "i am saying that is good" does not name the film "I Am".
            return False
        if _CHOICE_WORDS.issuperset(words):
            # "the second one" chooses an option; it does not name "Sharknado 2: The
            # Second One".
            return False
        before = message[: tokens[mention.start].start].lower()
        if _LIKING.search(before) is not None:
            return True
        if (
            tokens[mention.start].text in ("a", "an")
            and mention.end < len(tokens)
            and tokens[mention.end].text in _FILM_NOUNS
        ):
            # "recommend me a war movie" describes a film; it does not name "A War".
            return False
        # "suggest a scary movie" describes a film; it does not name "Scary Movie".
        return mention.end - mention.start > 1 and _ARTICLE_BEFORE.search(before) is None
    if mention.start == 0:
        return mention.end - mention.start > 1 and message[tokens[0].start].isupper()
    return message[tokens[mention.start].start].isupper()
