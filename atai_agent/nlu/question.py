"""
Parsing of single-hop questions into an entity, a relation and the missing end.

The steps follow the knowledge-graph question answering pipeline of the course:
entity recognition and linking, relation detection, and the choice of whether the
head or the tail of the triple is asked for. Building and running the query is left
to the factual and embedding handlers, which share this parser.
"""

import operator
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from rdflib import URIRef

from atai_agent.kg.graph import KnowledgeGraph
from atai_agent.kg.labels import (
    INSTANCE_OF,
    PREDICATE_NAMESPACE,
    LabelIndex,
    Token,
    normalize,
    tokenize,
)
from atai_agent.nlu.entities import (
    STOPWORDS,
    EntityLinker,
    EntityMention,
    quoted_range,
    written_as_name,
)
from atai_agent.nlu.relations import (
    MADE_FILM,
    RelationDetector,
    RelationMatch,
    word_range,
    word_starts,
)

PUBLICATION_DATE = URIRef(PREDICATE_NAMESPACE + "P577")
BOX_OFFICE = URIRef(PREDICATE_NAMESPACE + "P2142")
RATING = URIRef("http://ddis.ch/atai/rating")
DIRECTOR = URIRef(PREDICATE_NAMESPACE + "P57")
CAST_MEMBER = URIRef(PREDICATE_NAMESPACE + "P161")

# "Please answer this question with a factual approach: ..." as used in the evaluation.
_PREFIX = re.compile(
    r"^\s*(?:please\s+)?answer\s+(?:this|the\s+following)\s+question"
    r"(?:\s+(?:with|using)\s+(?:an?\s+)?(?:factual|embeddings?)\s+(?:approach|method))?"
    r"\s*:?\s*",
    re.IGNORECASE,
)
_APPROACH = re.compile(r"\b(factual|embeddings?)\s+(?:approach|method)\b", re.IGNORECASE)

# Chat around the question: greetings, thanks for an earlier answer and lead-ins before
# it, thanks after it. Only whole words are removed, so "Gravity" keeps its "ty". The
# words "question", "sorry", "now" and the thanks before a question also need
# punctuation after them, as a title can start with them ("Thank You for Smoking").
_SEPARATORS = r"[\s,;:!.\-]*"
_THANKS = (
    r"(?:thanks|thank\s+you|thx)(?:\s+(?:a\s+lot|so\s+much|very\s+much))?"
    r"(?:\s+for\s+(?:the|your|all\s+the|all\s+your)\s+(?:help|answers?|info(?:rmation)?))?"
)
_LEAD_IN = re.compile(
    rf"^{_SEPARATORS}"
    r"(?:(?:(?:hi|hello|hey|hiya|yo|greetings|good\s+(?:morning|afternoon|evening)|dear\s+bot)"
    r"\b(?:\s+there)?"
    rf"|(?:{_THANKS}|now|ok|okay)(?=\s*[,;:!.\-])){_SEPARATORS})*"
    r"(?:(?:(?:(?:a|one)\s+)?quick\s+question|i\s+have\s+a\s+question|i've\s+got\s+a\s+question"
    r"|excuse\s+me|(?:question|sorry)(?=\s*[,;:!.\-]))\b)?"
    rf"{_SEPARATORS}"
    r"(?:(?:please|pls|plz)\s+)?"
    r"(?:(?:(?:could|can|would)\s+you(?:\s+please)?(?:\s+tell\s+me)?|tell\s+me|do\s+you\s+know"
    rf"|i(?:'d|\s+would)\s+like\s+to\s+know|i\s+want\s+to\s+know|i\s+wonder)\b)?{_SEPARATORS}"
    r"(?:(?:please|pls|plz)\b[\s,]*)?",
    re.IGNORECASE,
)
_SIGN_OFF = re.compile(
    rf"{_SEPARATORS}"
    r"(?:\b(?:thanks(?:\s+(?:a\s+lot|so\s+much|in\s+advance))?"
    r"|thank\s+you(?:\s+(?:very|so)\s+much)?|thx|ty|cheers|please|pls|plz))?"
    rf"{_SEPARATORS}$",
    re.IGNORECASE,
)


def strip_chat(text: str) -> str:
    """
    Remove the chat around a question: "hi, quick question: who directed Arrival? thanks!"

    Only the edges are touched, so a title in the middle keeps every word. A question
    mark at the end stays, as the quotes around a title may rely on what follows them.
    """
    text = _LEAD_IN.sub("", text, count=1)
    return _SIGN_OFF.sub("", text, count=1)


_ASKS_FOR_FILMS = re.compile(r"\b(?:movies?|films?)\b")
_ASCENDING = frozenset({"earliest", "oldest", "first", "earlier", "older"})
_DESCENDING = frozenset({"latest", "newest", "recent", "recently", "last", "later", "newer"})
_SUPERLATIVES = _ASCENDING | _DESCENDING
_DATE_CONTEXT = frozenset(
    {"release", "released", "date", "came", "come", "year", "movie", "film", "older", "newer"}
)
# Superlatives and comparatives over a numeric value, matched on the normalized text.
# The course calls the rating a "user rating", so "user" may stand before it.
_VALUE_ORDERINGS = (
    (
        re.compile(
            r"\b(?:highest|best|top|most|higher|better)(?: user)? ?rated\b"
            r"|\brated (?:the )?(?:highest|best|higher|better)\b"
            r"|\b(?:highest|best|top|higher|better)(?: user)? ratings?\b"
        ),
        RATING,
        True,
    ),
    (
        re.compile(
            r"\b(?:lowest|worst|lower|worse)(?: user)? ?rated\b"
            r"|\brated (?:the )?(?:lowest|worst|lower|worse)\b"
            r"|\b(?:lowest|worst|lower|worse)(?: user)? ratings?\b"
        ),
        RATING,
        False,
    ),
    (
        re.compile(
            r"\b(?:highest|top|biggest|most|higher) ?grossing\b|\bmost (?:successful|money)\b"
            r"|\b(?:highest|biggest|largest|higher|bigger) box office\b"
            r"|\b(?:grossed|earned|made) (?:more|the most)\b|\bmore (?:successful|money)\b"
        ),
        BOX_OFFICE,
        True,
    ),
    (
        re.compile(
            r"\b(?:lowest|least|lower) ?grossing\b|\bleast (?:successful|money)\b"
            r"|\b(?:lowest|lower|smaller) box office\b"
            r"|\b(?:grossed|earned|made) (?:less|the least)\b|\bless (?:successful|money)\b"
        ),
        BOX_OFFICE,
        False,
    ),
)
_COUNT = re.compile(r"\bhow many\b|\bnumber of\b")
# A question opening with one of these asks whether something is the case.
_AUXILIARIES = frozenset({"did", "does", "do", "is", "are", "was", "were", "has", "have", "had"})
# "... and when was it released?": a second question about the same name.
_QUESTION_WORDS = _AUXILIARIES | frozenset(
    {"who", "whom", "whose", "what", "which", "when", "where", "how", "why"}
)
_NEGATIONS = frozenset({"not", "never", "without", "except", "excluding"})
# A four-digit number in the range of film history is a release year.
_YEAR = re.compile(r"^(?:18[89]\d|19\d\d|20[0-3]\d)$")
_DECADE = re.compile(r"^(?:(18[89]0|19\d0|20[0-3]0)|(\d0))s$")
_RANGE_WORDS = frozenset({"to", "until", "till", "through", "thru"})
_AFTER = frozenset({"after", "since", "following", "post"})
_BEFORE = frozenset({"before", "until", "till", "prior", "pre"})
_LATER = frozenset({"later", "newer", "more"})
_EARLIER = frozenset({"earlier", "older", "less"})
_FILM_WORDS = frozenset({"movie", "movies", "film", "films"})

# Bounds on a rating, matched on the text of the question: "a rating above 8", "rated
# at least 9.9", "a user rating that is not below 9", "a rating of 9 or more", "a
# higher rating than 8".
_GREATER = frozenset({"above", "over", "more", "higher", "greater", "better"})
_NUMBER = r"(?P<bound>\d+(?:[.,]\d+)?)\b"
_RATED = r"(?:user\s+)?(?:ratings?|rated)"
_RATING_THRESHOLDS = (
    re.compile(
        rf"\b{_RATED}(?:\s+(?:of|is|was|that\s+is|which\s+is|(?:isn|wasn)['’]?t))?"
        r"(?:\s+not)?\s+"
        r"(?P<comparison>above|over|(?:more|higher|greater|better|less|lower|worse)\s+than"
        rf"|below|under|at\s+least|at\s+most)\s+{_NUMBER}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_RATED}(?:\s+of)?\s+{_NUMBER}\s+or\s+"
        r"(?P<or_comparison>more|higher|above|better|greater|less|lower|below|worse)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?P<comparison>higher|better|greater|lower|worse)\s+(?:user\s+)?ratings?\s+than\s+"
        + _NUMBER,
        re.IGNORECASE,
    ),
)
# Words that may stand between a negation and the condition it reverses: "did not have
# a rating below 9.9", "was not released before 2000-01-01".
_CONDITION_LEAD = frozenset(
    {
        *("a", "an", "the", "any", "its", "their", "with", "that", "which"),
        *("have", "has", "had", "get", "gets", "got", "receive", "received"),
        *("do", "does", "did", "is", "are", "was", "were", "be", "been"),
        *("don", "doesn", "didn", "isn", "aren", "wasn", "weren", "haven", "hasn", "hadn"),
        *("released", "release", "come", "came", "out", "premiered", "published"),
    }
)

# Full dates, with the meaning of each group: 2027-03-01, 2027/03/01, 01.03.2027,
# March 1, 2027 and 1st of March 2027. Slashes with the year last are left out, as
# 03/01/2027 is the 3rd of January in one convention and the 1st of March in another.
_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORDINAL = r"(?:st|nd|rd|th)?"
_DATE_FORMATS = (
    (re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"), ("year", "month", "day")),
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), ("day", "month", "year")),
    (
        re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}}){_ORDINAL},?\s+(\d{{4}})\b", re.IGNORECASE),
        ("month", "day", "year"),
    ),
    (
        re.compile(
            rf"\b(\d{{1,2}}){_ORDINAL}\s+(?:of\s+)?({_MONTH})\.?,?\s+(\d{{4}})\b", re.IGNORECASE
        ),
        ("day", "month", "year"),
    ),
)
# The words before a date and the comparison they set, longest first.
_DATE_COMPARISONS = (
    (("on", "or", "after"), ">="),
    (("on", "or", "before"), "<="),
    (("prior", "to"), "<"),
    (("earlier", "than"), "<"),
    (("later", "than"), ">"),
    (("after",), ">"),
    (("following",), ">"),
    (("since",), ">="),
    (("from",), ">="),
    (("before",), "<"),
    (("until",), "<="),
    (("till",), "<="),
    (("on",), "="),
    (("in",), "="),
)


class Approach(Enum):
    """Answering approach requested by the question."""

    FACTUAL = "factual"
    EMBEDDINGS = "embeddings"
    ANY = "any"


class Target(Enum):
    """End of the triple the question asks for."""

    TAIL = "tail"  # The entity is the subject: "Who directed 'Arrival'?"
    HEAD = "head"  # The entity is the object: "Which movies did 'Sofia Coppola' direct?"


@dataclass(frozen=True)
class Ordering:
    """Sort order for superlative questions such as "the earliest release date"."""

    predicate: URIRef
    descending: bool
    # Numeric values are compared as numbers, dates as strings.
    numeric: bool = False


@dataclass(frozen=True)
class Filter:
    """
    A condition on the answers: a link to one of the candidate entities, through one
    of the predicates (any predicate when empty). Negated, the link must not exist:
    "Which movies by Sofia Coppola are not in Japanese?"
    """

    predicates: tuple[URIRef, ...]
    candidates: tuple[URIRef, ...]
    negated: bool


@dataclass(frozen=True)
class YearCondition:
    """
    A release year the films must match: "in 2016", "after 2010", "before 2000", or a
    range of years: "between 2000 and 2010", "in the 1990s".
    """

    year: int
    # "=", "<", ">", or "range" for the years from "year" to "last", both included.
    comparison: str
    last: int | None = None

    def holds(self, year: int) -> bool:
        if self.comparison == "range":
            return self.year <= year <= self.last
        if self.comparison == "<":
            return year < self.year
        if self.comparison == ">":
            return year > self.year
        return year == self.year


_COMPARE = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "=": operator.eq,
    "!=": operator.ne,
}
# The comparison a negation turns a comparison into: not below 9.9 is 9.9 or more.
_NEGATED = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}


@dataclass(frozen=True)
class ValueCondition:
    """
    A bound the answers' value of a predicate must respect: "a rating above 8", "not
    rated below 9.9", "released after 2027-03-01".

    A numeric bound compares numbers. A date bound is written "YYYY-MM-DD" and compares
    the day of each date, as these strings sort in the order of the dates they write.
    """

    predicate: URIRef
    # One of the keys of "_COMPARE".
    comparison: str
    bound: float | str

    def holds(self, value) -> bool:
        """Whether a value from the graph meets the bound; a value of another kind never does."""
        if isinstance(self.bound, str):
            return _COMPARE[self.comparison](str(value)[:10], self.bound)
        try:
            number = float(str(value))
        except ValueError:
            return False
        return _COMPARE[self.comparison](number, self.bound)

    def negated(self) -> "ValueCondition":
        return ValueCondition(self.predicate, _NEGATED[self.comparison], self.bound)


@dataclass(frozen=True)
class ParsedQuestion:
    approach: Approach
    text: str
    mention: str
    # None when the question names no entity and selects films by conditions alone.
    entity: URIRef | None
    predicate: URIRef
    target: Target
    # False when the graph has no triple of this shape.
    in_graph: bool
    ordering: Ordering | None = None
    # "How many ...": the number of answers is asked for.
    count: bool = False
    filters: tuple[Filter, ...] = ()
    # "Which movies ...": the answers are meant to be films.
    asks_for_films: bool = False
    year: YearCondition | None = None
    thresholds: tuple[ValueCondition, ...] = ()
    # Further questions about the same name: "Who directed X and when was it released?"
    followups: tuple["ParsedQuestion", ...] = ()
    # Normalized words that the reading leaves unexplained: neither the name, a relation
    # phrase, a stopword nor an auxiliary. "sofia" in "Did Sofia direct The Virgin
    # Suicides?", where only the film was recognized.
    left_over_words: tuple[str, ...] = ()
    # Asked in the course's question format (see graded_format).
    graded: bool = False
    # The user's words for the entity when they are not its label (see _named_as), and
    # how they differ: "closest" or "correction".
    named_as: str = ""
    name_change: str = ""


@dataclass(frozen=True)
class YesNoQuestion:
    """
    "Did Christopher Nolan direct Dunkirk?": whether a triple links two names.

    The predicates come from the relation phrases of the question; without any, every
    link between the two names counts. Without a second name, the question asks
    whether the first one has the relation at all ("Has Interstellar won an award?"),
    provided that no word of the question is left that could be a second name.
    """

    text: str
    subject: EntityMention
    object: EntityMention | None
    predicates: tuple[URIRef, ...]


@dataclass(frozen=True)
class Comparison:
    """ "Which came out first, Inception or Interstellar?": two names ranked by a value."""

    text: str
    ordering: Ordering
    mentions: tuple[EntityMention, EntityMention]
    # "Is Avatar newer than Titanic?": the first name is claimed to win, so the answer
    # is a yes or a no.
    claim: bool = False
    # "Is Avatar not newer than Titanic?": the claim is denied, which turns the answer.
    negated: bool = False


@dataclass(frozen=True)
class _Question:
    """The words of a question that readings are checked against."""

    words: list[str]
    relations: list[RelationMatch]
    # Positions of words that need no entity: stopwords, relation phrases, superlatives.
    explained: frozenset[int]
    # Exact entity mentions; a quoted one, if any, replaces all the others.
    names: list[EntityMention]
    asks_for_films: bool
    # Positions of negating words: "films by X that did NOT win an award".
    negations: frozenset[int] = frozenset()
    # Every exact mention, quoted or not: the further names a reading may leave over.
    all_names: list[EntityMention] = field(default_factory=list)
    year: YearCondition | None = None

    def left_over(self, mention: EntityMention) -> int:
        """Number of words that neither the mention nor the explained words account for."""
        covered = set(self.explained) | set(range(mention.start, mention.end))
        return len(self.words) - len(covered)

    def unexplained(self, mention: EntityMention | None) -> set[int]:
        """
        Positions of words that neither the mention nor another name accounts for.

        A name only found through its singular, or a family name standing alone, does
        not account for its words: the "Transformerss" of a misspelled title is more
        likely a typo than a plural, and "Mullan" more likely a misspelled "Mulan" than
        the actor Peter Mullan. The misspelling search must still get to see them.
        """
        covered = set(self.explained)
        for name in self.names:
            if name.inflected or name.family_name:
                continue
            if mention is None or not mention.overlaps(name.start, name.end):
                covered.update(range(name.start, name.end))
        if mention is not None and not (mention.inflected or mention.family_name):
            covered.update(range(mention.start, mention.end))
        return set(range(len(self.words))) - covered


@dataclass(frozen=True)
class _Reading:
    """One interpretation of a question: a mention linked to an entity, and a predicate."""

    mention: EntityMention
    relation: RelationMatch
    entity: URIRef
    predicate: URIRef
    target: Target
    in_graph: bool


class QuestionNotUnderstood(Exception):
    """Base class for questions that cannot be mapped onto the graph."""


class EntityNotFound(QuestionNotUnderstood):
    pass


class RelationNotFound(QuestionNotUnderstood):
    """A name was found but no relation to ask about; ``mention`` is the longest name."""

    def __init__(self, mention: EntityMention | None = None) -> None:
        super().__init__()
        self.mention = mention


_ARTICLES = frozenset({"the", "a", "an"})


def _named_as(
    text: str,
    tokens: list[Token],
    mention: EntityMention,
    question: _Question,
    label: str | None,
) -> tuple[str, str]:
    """
    The user's words for the entity when they name something else than its label.

    "closest" when the user's name goes on past the words that were matched: the graph
    has "Killers" but not "Killers of the Flower Moon", or a "Quentin" for "Quentin
    Tarantino". "correction" when the words were respelled to find the label, as
    "Breaking Bad" for Breaking Away. Otherwise both are empty. The answer then says
    which entity it is about instead of repeating the user's words.
    """
    if label is None:
        return "", ""
    quoted = quoted_range(text)
    start_char, end_char = tokens[mention.start].start, tokens[mention.end - 1].end
    if quoted is not None and quoted[0] <= start_char and end_char <= quoted[1]:
        inside = text[quoted[0] : quoted[1]].strip()
        # One quoted title, not quotes that span several sentences.
        single_title = not re.search(r"[?!]|\.\s", inside)
        if single_title and not _same_title(inside, label) and not mention.fuzzy:
            return inside, "closest"
    if mention.fuzzy:
        # A fuzzy mention can take in a word of the question ("Desperate Hours shot"):
        # the user wrote the label then, and nothing was respelled.
        written, matched = normalize(mention.text), normalize(label)
        number = written[len(matched) :].strip()
        if written.startswith(matched) and _SEQUEL_NUMBER.fullmatch(number):
            # "Killers 2" read as "Killers": the user means another film of a series.
            return mention.text, "closest"
        if matched in written:
            return "", ""
        return mention.text, "correction"
    # Words that no reading explains, right after the matched ones (stopwords such as
    # "of the" may come in between): the rest of the user's name.
    covered = set(question.explained) | set(range(mention.start, mention.end))
    end, extra = mention.end, 0
    position = mention.end
    while position < len(question.words):
        word = question.words[position]
        gap = text[tokens[position - 1].end : tokens[position].start]
        if re.search(r"[?!.;:\"'’”)]", gap):
            # A name does not go on past the end of a sentence or a closing quote.
            break
        if word == "and" and any(name.start == position + 1 for name in question.all_names):
            # "Inception and Interstellar": another name follows, not the rest of this one.
            break
        if word == "and" and _request_follows(text, tokens, question.words, position, mention):
            # "The Lego Movie and sort them alphabetically": the rest of the request.
            break
        if position not in covered:
            extra += 1
            end = position + 1
        elif word not in STOPWORDS:
            break
        position += 1
    # A number right after a title names another film of a series: "Avatar 7".
    sequel = (
        extra == 1
        and end == mention.end + 1
        and _SEQUEL_NUMBER.fullmatch(question.words[mention.end]) is not None
    )
    if extra >= 2 or (mention.family_name and extra >= 1) or sequel:
        start = mention.start
        if start > 0 and question.words[start - 1] in _ARTICLES:
            start -= 1
        written = text[tokens[start].start : tokens[end - 1].end]
        if not _same_title(written, label):
            return written, "closest"
    return "", ""


def _request_follows(
    text: str, tokens: list[Token], words: list[str], position: int, mention: EntityMention
) -> bool:
    """
    Whether the words after the "and" at ``position`` go on with the request, not the name.

    The name was written with capitals and the first word after "and" that is not a
    stopword is not: "The Lego Movie and sort them alphabetically", but not "Harry
    Potter and the Chamber of Secrets" nor "Pride and Prejudice".
    """
    if not any(char.isupper() for char in mention.text):
        return False
    for following in range(position + 1, len(words)):
        if words[following] not in STOPWORDS:
            return text[tokens[following].start].islower()
    return False


# The number of a film in a series, not a year: "2", "12", "iii".
_SEQUEL_NUMBER = re.compile(r"\d{1,2}|ii|iii|iv|vi|vii|viii|ix")

# A title and its subtitle: "Dr. Strangelove or: How I Learned to Stop Worrying...".
_SUBTITLE_START = re.compile(r"\s*(?::|-|–|—|,|\bor\b\s*:)")


def _same_title(written: str, label: str) -> bool:
    """Whether the user's words are the label, or the label followed by a subtitle."""
    if normalize(written) == normalize(label):
        return True
    at = written.casefold().find(label.casefold())
    return at >= 0 and bool(_SUBTITLE_START.match(written[at + len(label) :]))


def _left_over_words(mention: EntityMention, question: _Question) -> tuple[str, ...]:
    covered = set(question.explained) | set(range(mention.start, mention.end))
    return tuple(
        word
        for position, word in enumerate(question.words)
        if position not in covered and word not in _AUXILIARIES
    )


def graded_format(message: str) -> bool:
    """
    Whether a message is in the question format of the course's samples and tests.

    "Please answer this question: ..." and "... with a factual approach: ..." are the
    questions the course grades automatically, on answers in the form "The factual
    answer is: Label (QID)". Every other message is answered for the person who wrote it.
    """
    return _PREFIX.match(message) is not None or _APPROACH.search(message) is not None


def split_approach(message: str) -> tuple[Approach, str]:
    """Return the requested approach and the question without the instruction prefix."""
    found = _APPROACH.search(message)
    if found is None:
        approach = Approach.ANY
    elif found.group(1).lower() == "factual":
        approach = Approach.FACTUAL
    else:
        approach = Approach.EMBEDDINGS
    return approach, strip_chat(_PREFIX.sub("", message, count=1)).strip()


def detect_ordering(words: list[str]) -> Ordering | None:
    """Detect a superlative, e.g. "earliest", "most recent" or "highest rated"."""
    ordering, _ = find_ordering(words)
    return ordering


def find_ordering(
    words: list[str], exclude: set[int] | frozenset[int] = frozenset()
) -> tuple[Ordering | None, set[int]]:
    """
    The superlative of a question and the positions of the words that express it.

    Positions in "exclude" express something else and are not read as an ordering: the
    "last" of the title "The Last Samurai", or the "later" of "later than 2010".
    """
    text = " ".join(words)
    starts = word_starts(words)
    for pattern, predicate, descending in _VALUE_ORDERINGS:
        for found in pattern.finditer(text):
            start, end = word_range(starts, found.start(), found.end())
            positions = set(range(start, end))
            if not positions <= exclude:
                return Ordering(predicate, descending, numeric=True), positions
    if not set(words) & _DATE_CONTEXT:
        return None, set()
    positions = {i for i, word in enumerate(words) if word in _SUPERLATIVES and i not in exclude}
    vocabulary = {words[i] for i in positions}
    if vocabulary & _ASCENDING:
        return Ordering(PUBLICATION_DATE, descending=False), positions
    if vocabulary & _DESCENDING:
        return Ordering(PUBLICATION_DATE, descending=True), positions
    return None, set()


def find_year(words: list[str], exclude: set[int]) -> tuple[YearCondition | None, set[int]]:
    """
    The release year a question mentions, with the positions of the words expressing it.

    Positions in "exclude" belong to a name, like the "2001" of "2001: A Space Odyssey",
    and are not read as a year. The word before the year sets the comparison: "after
    2010", "before 2000", "later than 2010"; a bare year means that year. Two years
    make a range ("between 2000 and 2010", "from 2000 to 2010", "2000-2010", "after
    2000 and before 2010"), and so does a decade ("the 1990s", "the 90s").
    """
    years = [i for i, word in enumerate(words) if i not in exclude and _YEAR.match(word)]
    for i, word in enumerate(words):
        if i in exclude:
            continue
        decade = _decade(word)
        if decade is not None:
            return YearCondition(decade, "range", decade + 9), {i}
        if i not in years:
            continue
        later = [j for j in years if j > i]
        if later:
            span = _year_range(words, i, later[0])
            if span is not None:
                return span
        condition, positions = _single_year(words, i)
        if condition.comparison != "=" and later:
            other, other_positions = _single_year(words, later[0])
            if {condition.comparison, other.comparison} == {"<", ">"}:
                after, before = (
                    (condition, other) if condition.comparison == ">" else (other, condition)
                )
                return (
                    YearCondition(after.year + 1, "range", before.year - 1),
                    positions | other_positions,
                )
        return condition, positions
    return None, set()


def _single_year(words: list[str], i: int) -> tuple[YearCondition, set[int]]:
    """The condition set by the year at position i and the word or two before it."""
    year, positions, comparison = int(words[i]), {i}, "="
    previous = words[i - 1] if i > 0 else ""
    before_that = words[i - 2] if i > 1 else ""
    if previous in _AFTER or (previous == "than" and before_that in _LATER):
        comparison = ">"
    elif previous in _BEFORE or (previous == "than" and before_that in _EARLIER):
        comparison = "<"
    if comparison != "=":
        positions.add(i - 1)
        if previous == "than":
            positions.add(i - 2)
    return YearCondition(year, comparison), positions


def _year_range(words: list[str], first: int, second: int) -> tuple[YearCondition, set[int]] | None:
    """
    The range two years at positions "first" and "second" form, if the words say so.

    "and" only joins a range after "between": "in 2000 and 2010" may mean either year.
    The tokenizer drops the hyphen of "2000-2010", so the two years then follow each other.
    """
    between = words[first + 1 : second]
    previous = words[first - 1] if first > 0 else ""
    positions = {first, second, *range(first + 1, second)}
    if between == ["and"] and previous == "between":
        positions.add(first - 1)
    elif len(between) == 1 and between[0] in _RANGE_WORDS:
        if previous in ("from", "between"):
            positions.add(first - 1)
    elif between:
        return None
    low, high = sorted((int(words[first]), int(words[second])))
    return YearCondition(low, "range", high), positions


def _decade(word: str) -> int | None:
    """
    The first year of a decade written as "1990s" or "90s". Two digits stand for the
    twentieth century from the 30s on, and for the twenty-first before.
    """
    found = _DECADE.match(word)
    if found is None:
        return None
    if found.group(1):
        return int(found.group(1))
    two_digits = int(found.group(2))
    return (1900 if two_digits >= 30 else 2000) + two_digits


def negation_positions(words: list[str]) -> set[int]:
    """Positions of negating words, including the "t" of contractions like "didn't"."""
    return {
        i
        for i, word in enumerate(words)
        if word in _NEGATIONS or (word == "t" and i > 0 and words[i - 1].endswith("n"))
    }


def find_thresholds(
    text: str, tokens: list[Token], negations: set[int], exclude: set[int]
) -> tuple[list[ValueCondition], set[int], set[int]]:
    """
    The bounds a question sets on values, the positions of the words expressing them,
    and the positions of the negations that reverse them.

    The bounds are read from the text, since the tokenizer splits "9.9" and "2027-03-01"
    into several words; those words are the number or the date, and never a name, such
    as the film "9". A negation right before a bound, with only articles and verbs in
    between, reverses it: "did not have a user rating below 9.9" asks for a rating of
    9.9 or more. A range of dates is left as it is, as its reverse is not one bound.
    Positions in "exclude" belong to a quoted title and are left alone.
    """
    words = [token.text for token in tokens]
    conditions: list[ValueCondition] = []
    positions: set[int] = set()
    used: set[int] = set()
    for span, found in [*_rating_bounds(text, tokens), *_date_bounds(text, tokens, words)]:
        if not span or span & (positions | exclude):
            continue
        reversing = span & negations
        before = _negation_before(min(span), words, negations)
        if before is not None:
            reversing.add(before)
        if len(found) > 1:
            reversing = set()
        elif len(reversing) % 2:
            found = [found[0].negated()]
        conditions.extend(found)
        positions |= span
        used |= reversing
    return conditions, positions, used


def _rating_bounds(text: str, tokens: list[Token]) -> list[tuple[set[int], list[ValueCondition]]]:
    """The bounds on a rating, each with the positions of the words that express it."""
    bounds = []
    for pattern in _RATING_THRESHOLDS:
        for found in pattern.finditer(text):
            bound = float(found.group("bound").replace(",", "."))
            condition = ValueCondition(RATING, _rating_comparison(found), bound)
            bounds.append((_span(tokens, found.start(), found.end()), [condition]))
    return bounds


def _date_bounds(
    text: str, tokens: list[Token], words: list[str]
) -> list[tuple[set[int], list[ValueCondition]]]:
    """
    The bounds on the release date, each with the positions of the words expressing it.

    The words before a date set the comparison, as for a year: "after 2027-03-01",
    "on or before March 1, 2027"; a date alone means that day. Two dates joined by
    "between ... and" or "from ... to" bound a range, both days included.
    """
    dates = [(_span(tokens, start, end), day) for start, end, day in _dates(text)]
    dates = [(span, day) for span, day in dates if span]
    bounds = []
    k = 0
    while k < len(dates):
        span, day = dates[k]
        if k + 1 < len(dates) and _joins_range(words, span, dates[k + 1][0]):
            later, last_day = dates[k + 1]
            conditions = [
                ValueCondition(PUBLICATION_DATE, ">=", day),
                ValueCondition(PUBLICATION_DATE, "<=", last_day),
            ]
            bounds.append(({min(span) - 1, *range(min(span), max(later) + 1)}, conditions))
            k += 2
            continue
        comparison, lead = _date_comparison(words, min(span))
        bounds.append((span | lead, [ValueCondition(PUBLICATION_DATE, comparison, day)]))
        k += 1
    return bounds


def _joins_range(words: list[str], first: set[int], second: set[int]) -> bool:
    """Whether "between ... and" or "from ... to" make a range of two dates."""
    start = min(first)
    opener = words[start - 1] if start else ""
    between = words[max(first) + 1 : min(second)]
    if opener == "between":
        return between == ["and"]
    return opener == "from" and len(between) == 1 and between[0] in _RANGE_WORDS


def _date_comparison(words: list[str], first: int) -> tuple[str, set[int]]:
    """The comparison set by the words before a date at "first", with their positions."""
    # "before the 1st of March 2027": an article may stand before the date.
    start = first - 1 if first and words[first - 1] == "the" else first
    for before, comparison in _DATE_COMPARISONS:
        length = len(before)
        if start >= length and tuple(words[start - length : start]) == before:
            return comparison, set(range(start - length, first))
    return "=", set()


def _dates(text: str) -> list[tuple[int, int, str]]:
    """The valid dates written in the text: their character range and the day as YYYY-MM-DD."""
    found = []
    for pattern, order in _DATE_FORMATS:
        for match in pattern.finditer(text):
            parts = dict(zip(order, match.groups(), strict=True))
            month = parts["month"].lower().rstrip(".")
            try:
                day = date(
                    int(parts["year"]),
                    _MONTHS[month] if month in _MONTHS else int(month),
                    int(parts["day"]),
                )
            except ValueError:
                continue
            if not any(start < match.end() and match.start() < end for start, end, _ in found):
                found.append((match.start(), match.end(), day.isoformat()))
    return sorted(found)


def _span(tokens: list[Token], start: int, end: int) -> set[int]:
    """Positions of the tokens that lie within the character range [start, end)."""
    return {i for i, token in enumerate(tokens) if start <= token.start and token.end <= end}


def _rating_comparison(found: re.Match) -> str:
    """The comparison a bound on a rating expresses: "above 8" is ">", "8 or more" is ">="."""
    groups = found.groupdict()
    if groups.get("or_comparison"):
        return ">=" if groups["or_comparison"].lower() in _GREATER else "<="
    words = groups["comparison"].lower().split()
    if words[0] == "at":
        return ">=" if words[1] == "least" else "<="
    return ">" if words[0] in _GREATER else "<"


def _negation_before(start: int, words: list[str], negations: set[int]) -> int | None:
    """The negation that stands before position "start" with only lead words in between."""
    for i in range(start - 1, -1, -1):
        if i in negations:
            return i
        if words[i] not in _CONDITION_LEAD:
            return None
    return None


class QuestionParser:
    """
    Maps a question to an entity, a predicate and the end of the triple to find.

    Entity and relation are chosen together. Every entity mention and relation phrase
    that do not overlap form a possible reading, and the readings are ranked by:

    1. Consistency of the words. A reading is penalized if its relation phrase lies inside
       a longer name ("star" in "Star Wars"), or if its mention only consists of relation
       words ("the director", which is also a film title).
    2. Quotes, which mark the name the user means.
    3. Unexplained words. A reading that leaves a word unaccounted for has probably
       missed a misspelled name: "Blade Runnner" is not "Blade", the 1998 film. Such
       readings make the parser look for a fuzzy match that covers the word.
    4. Pairing of the leftovers. In "Which films by Sofia Coppola star Bill Murray?",
       "star" belongs to the name next to it, so a reading that pairs it with Coppola
       and leaves Bill Murray without a relation phrase is worse than one that takes
       "films by" and leaves "star Bill Murray" together.
    5. The graph: a reading with a matching triple beats one the graph does not confirm.
       In "Who is the composer of The Father?", "father" is part of the title and not the
       relation, because a film has a composer but no father.
    6. Longer mentions first, then the order of the relation rules.

    The parser only reads the graph and keeps no state, so one instance serves all chatrooms.
    """

    def __init__(self, graph: KnowledgeGraph, labels: LabelIndex) -> None:
        self.graph = graph
        self.linker = EntityLinker(labels)
        self.relations = RelationDetector(labels)

    def parse(self, message: str) -> ParsedQuestion:
        approach, text = split_approach(message)
        tokens = tokenize(text)
        words = [token.text for token in tokens]
        joined = " ".join(words)
        asks_for_films = bool(_ASKS_FOR_FILMS.search(joined))
        count = bool(_COUNT.search(joined))
        negations = negation_positions(words)

        all_mentions = self.linker.mentions(text, tokens)
        quoted = {i for m in all_mentions if m.quoted for i in range(m.start, m.end)}
        thresholds, threshold_words, threshold_negations = find_thresholds(
            text, tokens, negations, quoted
        )
        if threshold_words:
            all_mentions = [
                m for m in all_mentions if not threshold_words & set(range(m.start, m.end))
            ]
        # A year is a condition on the release date, unless it belongs to a title: part
        # of a longer one ("2001: A Space Odyssey"), quoted, named after "movie" or "film"
        # ("the movie 1917"), or the only name there is ("Who directed 2012?").
        in_titles = {
            i
            for mention in all_mentions
            if mention.end - mention.start > 1 or mention.quoted
            for i in range(mention.start, mention.end)
        }
        year, year_words = find_year(words, in_titles | threshold_words)
        if year is not None and self._year_is_title(year_words, words, all_mentions):
            year, year_words = None, set()
        if year is not None:
            others = [m for m in all_mentions if not year_words & set(range(m.start, m.end))]
            if others or asks_for_films:
                all_mentions = others
            else:
                year, year_words = None, set()

        ordering, ordering_words = find_ordering(
            words, _title_words(all_mentions, words) | year_words | threshold_words
        )
        # The relation words of a bound ("rating" in "a rating above 8") belong to it.
        found = [
            match
            for match in self.relations.find(words)
            if not threshold_words & set(range(match.start, match.end))
        ]
        explained = {i for i, word in enumerate(words) if word in STOPWORDS}
        explained.update(ordering_words, negations, year_words, threshold_words)
        explained.update(i for match in found for i in range(match.start, match.end))
        for match in _COUNT.finditer(joined):
            explained.update(range(*word_range(word_starts(words), match.start(), match.end())))
        # A negation that reverses a bound negates nothing else.
        negations -= threshold_negations
        # A word nothing else explains may be a person's family name on its own, as in
        # "Which Nolan films came out after 2010?". It has to be found before the year is
        # allowed to select the films alone.
        unknown = _unexplained_words(words, explained, all_mentions)
        family_names = self.linker.family_name_mentions(text, tokens, unknown)
        all_mentions = [*all_mentions, *family_names]
        unknown -= {mention.start for mention in family_names}

        # Implied relations come first, so that "Which Wes Anderson movies did Bill
        # Murray star in?" pairs "star" with Bill Murray rather than with Wes Anderson.
        found = [*_films_of_names(words, all_mentions), *found]
        relations = found
        # The ordering value, the year and the bounds only narrow the answers down;
        # another relation selects them.
        consumed = {ordering.predicate} if ordering else {PUBLICATION_DATE} if year else set()
        consumed |= {condition.predicate for condition in thresholds}
        if consumed:
            others = [match for match in found if not consumed.intersection(match.predicates)]
            if not others and asks_for_films and all_mentions:
                # "What was the first movie Wes Anderson released?": no phrase is left
                # to select the films, so they are the ones the person made.
                condition_words = ordering_words | year_words | threshold_words
                spans = [(match.start, match.end) for match in found] or [
                    (min(condition_words), max(condition_words) + 1)
                ]
                others = [
                    RelationMatch(MADE_FILM, start, end, implied=True) for start, end in spans
                ]
            relations = others or found

        named = any(written_as_name(text, tokens, i) for i in unknown)
        selecting = year is not None or bool(thresholds)
        if selecting and not all_mentions and asks_for_films and not named:
            # "Which movies came out in 2016?", "Which movies have a rating above 9?": the
            # conditions alone select the films. Not when a capitalized word is left
            # over, which is likely a name the graph does not know or a misspelled one:
            # listing every film of the year would ignore it. The films to check are
            # those with a value of the first bound, or else with a release date.
            return ParsedQuestion(
                approach=approach,
                text=text,
                mention="",
                entity=None,
                predicate=thresholds[0].predicate if thresholds else PUBLICATION_DATE,
                target=Target.HEAD,
                in_graph=True,
                ordering=ordering,
                count=count,
                asks_for_films=True,
                year=year,
                thresholds=tuple(thresholds),
            )

        mentions = all_mentions
        if any(mention.quoted for mention in mentions):
            mentions = [mention for mention in mentions if mention.quoted]
        question = _Question(
            words,
            relations,
            frozenset(explained),
            mentions,
            asks_for_films,
            frozenset(negations),
            all_names=all_mentions,
            year=year,
        )

        reading = self._best_reading(mentions, question)
        if relations and self._may_be_misspelled(reading, question):
            unexplained = question.unexplained(reading.mention if reading else None)
            fuzzy = self.linker.fuzzy_mentions(text, tokens, unexplained)
            if reading is not None and reading.in_graph:
                # A correction replaces a confirmed reading when it respells the same
                # name ("Blade Runnner") or accounts for more of the question, as when
                # the exact name is an incidental word ("Made" in "has X made"). It
                # may not trade the name for some other word it resembles.
                # A family name the graph confirms is only replaced by a correction that
                # accounts for more of the question, so "did Spielberg" does not become
                # David Spielberg.
                main = reading.mention
                left = question.left_over(main)
                fuzzy = [
                    mention
                    for mention in fuzzy
                    if (mention.overlaps(main.start, main.end) and not main.family_name)
                    or question.left_over(mention) < left
                ]
            if fuzzy:
                # A correction must be confirmed by the graph to replace an exact reading.
                corrected = self._best_reading(
                    [*mentions, *fuzzy], question, fuzzy_needs_graph=reading is not None
                )
                reading = corrected or reading
        if reading is None:
            if mentions and not relations:
                # The longest name, a film before a person or a word of the same length:
                # "Why did Jack die in Titanic?" is about Titanic.
                raise RelationNotFound(
                    max(
                        mentions,
                        key=lambda m: (
                            m.end - m.start,
                            bool(m.candidates) and self._is_film(m.candidates[0]),
                        ),
                    )
                )
            raise EntityNotFound

        def parsed(chosen: _Reading, followups: tuple[ParsedQuestion, ...] = ()) -> ParsedQuestion:
            named_as, name_change = _named_as(
                text, tokens, chosen.mention, question, self.linker.labels.label(chosen.entity)
            )
            return ParsedQuestion(
                approach=approach,
                text=text,
                mention=chosen.mention.text,
                entity=chosen.entity,
                predicate=chosen.predicate,
                target=chosen.target,
                in_graph=chosen.in_graph,
                ordering=ordering,
                count=count,
                filters=_filters(chosen, question),
                asks_for_films=asks_for_films,
                year=year,
                thresholds=tuple(thresholds),
                followups=followups,
                left_over_words=_left_over_words(chosen.mention, question),
                graded=graded_format(message),
                named_as=named_as,
                name_change=name_change,
            )

        simple = (
            ordering is None and not count and year is None and not negations and not thresholds
        )
        readings = (
            [reading, *self._followups(reading, question), *self._joined_names(reading, question)]
            if simple
            else [reading]
        )
        # The questions are answered in the order they are asked.
        readings.sort(key=lambda r: r.relation.start)
        return parsed(readings[0], tuple(parsed(other) for other in readings[1:]))

    def _followups(self, reading: _Reading, question: _Question) -> list[_Reading]:
        """
        Further relation phrases that ask something else about the same name.

        They follow an "and" and a question word ("and when was it released"), the
        graph confirms them, and the question leaves no other name over: a second
        name would make the phrase a condition instead.
        """
        names, spare = _leftovers(reading.mention, reading.relation, question)
        if names:
            return []
        followups = []
        # A relation said twice ("composed its music") is asked once.
        asked = {reading.predicate}
        for match in spare:
            if not _joined_question(reading.relation, match, question.words):
                continue
            other = self._reading(
                reading.mention,
                match,
                question.asks_for_films,
                preferred=_target_by_word_order(reading.mention, match, question.words),
            )
            if other.in_graph and other.predicate not in asked:
                asked.add(other.predicate)
                followups.append(other)
        return followups

    def _joined_names(self, reading: _Reading, question: _Question) -> list[_Reading]:
        """
        The same question about a second name joined by "and": "Who directed Inception
        and Interstellar?". Each name is looked up, so that no answer is claimed for a
        name that was not.
        """
        position = reading.mention.end
        if position >= len(question.words) or question.words[position] != "and":
            return []
        for mention in question.all_names:
            if mention.start != position + 1 or mention.end != len(question.words):
                continue
            other = self._reading(
                mention, reading.relation, question.asks_for_films, preferred=reading.target
            )
            if other.in_graph and other.target is reading.target and other.entity != reading.entity:
                return [other]
        return []

    def parse_comparison(self, message: str) -> Comparison | None:
        """
        Read a comparison of two names, or return None when the message is not one.

        The names stand on either side of "or", and the question carries a superlative
        or comparative that says which value to compare.
        """
        _, text = split_approach(message)
        tokens = tokenize(text)
        words = [token.text for token in tokens]
        if "or" not in words and "than" not in words:
            return None
        mentions = self.linker.mentions(text, tokens)
        ordering, _ = find_ordering(words, _title_words(mentions, words))
        if ordering is None:
            return None
        for position in (i for i, word in enumerate(words) if word == "or"):
            before = [m for m in mentions if m.end == position]
            after = [m for m in mentions if m.start == position + 1]
            if before and after:
                left = max(before, key=lambda m: m.end - m.start)
                right = max(after, key=lambda m: m.end - m.start)
                return Comparison(text, ordering, (left, right))
        if words[0] in _AUXILIARIES and "than" in words:
            # "Is Avatar newer than Titanic?": the name before the comparative, and the
            # name right after "than".
            position = words.index("than")
            before = [m for m in mentions if m.end < position and m.start > 0]
            after = [m for m in mentions if m.start == position + 1]
            if before and after:
                left = max(before, key=lambda m: (m.end, m.end - m.start))
                right = max(after, key=lambda m: m.end - m.start)
                negated = any(word in ("not", "never") for word in words[:position])
                return Comparison(text, ordering, (left, right), claim=True, negated=negated)
        return None

    def parse_yes_no(self, message: str) -> YesNoQuestion | None:
        """
        Read a yes/no question, or return None when the message is not one.

        The names are the exact mentions, and the family names standing alone, that do
        not merely repeat relation words; the first two by position are the two ends of
        the triple to check. A single name is only enough when every other word is
        explained. "Did Nolen direct Dunkirk?" is not answered from Dunkirk alone, whose
        director would make the answer "Yes" whatever name was written.
        """
        _, text = split_approach(message)
        tokens = tokenize(text)
        words = [token.text for token in tokens]
        if not words or words[0] not in _AUXILIARIES:
            return None
        relations = self.relations.find(words)
        mentions = self.linker.mentions(text, tokens)
        explained = {i for i, word in enumerate(words) if word in STOPWORDS}
        explained.update(i for match in relations for i in range(match.start, match.end))
        unknown = _unexplained_words(words, explained, mentions)
        # A word that is mostly a first name ("Did Steven direct Jaws?") is left to the
        # answer, which checks it against the names it finds (FactualHandler.answer).
        family_names = [
            mention
            for mention in self.linker.family_name_mentions(text, tokens, unknown)
            if not self.linker.labels.mostly_first_name(words[mention.start])
        ]
        unknown -= {mention.start for mention in family_names}
        names = [
            mention
            for mention in [*mentions, *family_names]
            if not _only_relation_words(mention, relations, words)
        ]
        chosen: list[EntityMention] = []
        for mention in sorted(names, key=lambda m: (m.start - m.end, m.start)):
            if not any(mention.overlaps(other.start, other.end) for other in chosen):
                chosen.append(mention)
        chosen.sort(key=lambda m: m.start)
        if not chosen:
            return None
        spare = [
            match
            for match in relations
            if not any(mention.overlaps(match.start, match.end) for mention in chosen)
        ]
        predicates = tuple(dict.fromkeys(p for match in spare for p in match.predicates))
        if len(chosen) < 2 and (unknown or not predicates):
            return None
        return YesNoQuestion(
            text=text,
            subject=chosen[0],
            object=chosen[1] if len(chosen) > 1 else None,
            predicates=predicates,
        )

    def _best_reading(
        self, mentions: list[EntityMention], question: _Question, fuzzy_needs_graph: bool = False
    ) -> _Reading | None:
        """Highest-ranked reading that pairs one of the mentions with a relation phrase."""
        best_key, best = None, None
        for mention in mentions:
            relation_words_only = not mention.quoted and _only_relation_words(
                mention, question.relations, question.words
            )
            unexplained = len(question.unexplained(mention))
            for rank, relation in enumerate(question.relations):
                if mention.overlaps(relation.start, relation.end):
                    continue
                if _films_word(relation, question.words) and not _adjacent(
                    relation, mention, question.words
                ):
                    # "movies" only says who made them about the name right before it.
                    continue
                reading = self._reading(
                    mention,
                    relation,
                    question.asks_for_films,
                    question.year,
                    preferred=_target_by_word_order(mention, relation, question.words),
                )
                if not reading.in_graph and (
                    relation_words_only or (mention.fuzzy and fuzzy_needs_graph)
                ):
                    # "the director" only counts as a title if the graph confirms the reading.
                    continue
                inside_name = any(_inside_longer_name(relation, other) for other in mentions)
                # A relation phrase after a negation is a condition on the answers,
                # not the relation asked for, when there is another one.
                negated = any(position < relation.start for position in question.negations)
                names, spare = _leftovers(mention, relation, question)
                key = (
                    relation_words_only + inside_name,
                    not mention.quoted,
                    unexplained,
                    negated,
                    _unpaired(names, spare, question.words),
                    not reading.in_graph,
                    mention.start - mention.end,
                    mention.start,
                    rank,
                )
                if best_key is None or key < best_key:
                    best_key, best = key, reading
        return best

    @staticmethod
    def _may_be_misspelled(reading: _Reading | None, question: _Question) -> bool:
        """Whether a fuzzy match could give a better reading than the exact mentions."""
        if reading is None or not reading.in_graph:
            return True
        return not reading.mention.quoted and bool(question.unexplained(reading.mention))

    def _reading(
        self,
        mention: EntityMention,
        relation: RelationMatch,
        asks_for_films: bool,
        year: YearCondition | None = None,
        preferred: Target | None = None,
    ) -> _Reading:
        """
        Link the mention and the relation phrase to a candidate entity and predicate.

        The first combination with a matching triple is taken. Without one, the most
        plausible combination is kept, as the embeddings may still answer it. A year
        in the question ("the 2017 Dunkirk") puts the candidates released that year first.
        The preferred target, read from the word order, settles which end is asked for
        when the graph links the entity both ways.
        """
        candidates = mention.candidates
        if year is not None and year.comparison == "=":
            candidates = sorted(candidates, key=lambda entity: not self._released_in(entity, year))
        for entity in candidates:
            predicates = relation.predicates
            if relation.implied:
                if self._is_film(entity):
                    # Only a person or company "made" films.
                    continue
                predicates = self._roles(entity, predicates)
            for predicate in predicates:
                target = self._target_in_graph(entity, predicate, asks_for_films, preferred)
                if target is not None:
                    return _Reading(mention, relation, entity, predicate, target, in_graph=True)
        entity = mention.candidates[0]
        films_wanted = asks_for_films and not self._is_film(entity)
        target = Target.HEAD if films_wanted else Target.TAIL
        return _Reading(mention, relation, entity, relation.predicates[0], target, in_graph=False)

    def _roles(self, person: URIRef, roles: tuple[URIRef, ...]) -> tuple[URIRef, ...]:
        """
        The roles in which a person "made" films, in the order to try them.

        Directing comes first: "Wes Anderson movies" are the films he directed. Someone
        credited as cast member in more than twice as many works as they directed is
        named for those instead: "Tom Hanks movies" are the films he starred in.
        """
        directed = sum(1 for _ in self.graph.subjects(DIRECTOR, person))
        acted = sum(1 for _ in self.graph.subjects(CAST_MEMBER, person))
        if CAST_MEMBER in roles and acted > 2 * directed:
            return (CAST_MEMBER, *(role for role in roles if role != CAST_MEMBER))
        return roles

    def _target_in_graph(
        self,
        entity: URIRef,
        predicate: URIRef,
        asks_for_films: bool,
        preferred: Target | None = None,
    ) -> Target | None:
        has_tail = _exists(self.graph.objects(entity, predicate))
        has_head = _exists(self.graph.subjects(predicate, entity))
        if has_tail and has_head:
            # E.g. "follows" links films both ways. The word order decides where it can;
            # otherwise a question asking for films about a person or company wants the
            # films that point to it.
            if preferred is not None:
                return preferred
            return Target.HEAD if asks_for_films and not self._is_film(entity) else Target.TAIL
        if has_tail:
            return Target.TAIL
        if has_head:
            return Target.HEAD
        return None

    def _is_film(self, entity: URIRef) -> bool:
        film_classes = self.linker.labels.film_classes
        return any(kind in film_classes for kind in self.graph.objects(entity, INSTANCE_OF))

    def _year_is_title(
        self, positions: set[int], words: list[str], mentions: list[EntityMention]
    ) -> bool:
        """Whether a bare year right after "movie" or "film" is the name of a film."""
        if len(positions) != 1:
            # "after 2010", "later than 2010": a comparison is always a condition.
            return False
        (position,) = positions
        if position == 0 or words[position - 1] not in _FILM_WORDS:
            return False
        film_classes = self.linker.labels.film_classes
        return any(
            mention.start == position
            and mention.end == position + 1
            and any(
                kind in film_classes
                for entity in mention.candidates
                for kind in self.graph.objects(entity, INSTANCE_OF)
            )
            for mention in mentions
        )

    def _released_in(self, entity: URIRef, year: YearCondition) -> bool:
        return any(
            year.holds(release_year(value))
            for value in self.graph.objects(entity, PUBLICATION_DATE)
        )


def release_year(value) -> int:
    """The year of a date literal, or 0 when it has none."""
    text = str(value)
    return int(text[:4]) if text[:4].isdigit() else 0


def _leftovers(
    mention: EntityMention, relation: RelationMatch, question: _Question
) -> tuple[list[EntityMention], list[RelationMatch]]:
    """
    The further names and relation phrases of the question that a reading leaves over.

    An unquoted name made only of words the question already accounts for, such as
    the film "Star!" in "star Bill Murray", is read as those words, not as a name.
    Where names overlap, the longest one is the name meant.
    """
    names = [
        other
        for other in question.all_names
        if not other.fuzzy
        and not other.overlaps(mention.start, mention.end)
        and not other.overlaps(relation.start, relation.end)
        and (other.quoted or not question.explained.issuperset(range(other.start, other.end)))
    ]
    chosen: list[EntityMention] = []
    for other in sorted(names, key=lambda m: (m.start - m.end, m.start)):
        if not any(other.overlaps(taken.start, taken.end) for taken in chosen):
            chosen.append(other)
    chosen.sort(key=lambda m: m.start)

    spare = [
        match
        for match in question.relations
        if match is not relation
        and not _overlap(match, relation.start, relation.end)
        and not _overlap(match, mention.start, mention.end)
        and not any(_overlap(match, other.start, other.end) for other in chosen)
    ]
    return chosen, spare


def _unpaired(names: list[EntityMention], spare: list[RelationMatch], words: list[str]) -> int:
    """
    Leftover names with no leftover relation phrase next to them.

    Counted over the names rather than the phrases, since a relation is often said
    twice ("composed the music for") without any name belonging to the repetition.
    """
    return sum(1 for name in names if not any(_adjacent(match, name, words) for match in spare))


def _adjacent(match: RelationMatch, name: EntityMention, words: list[str]) -> bool:
    """
    Whether only stopwords stand between the relation phrase and the name.

    An implied relation only belongs to the name right before it: in "the Wes
    Anderson movie Rushmore", "movie" pairs with Wes Anderson, not with Rushmore.
    """
    if match.implied:
        return name.end <= match.start and all(
            words[i] == "s" for i in range(name.end, match.start)
        )
    if match.end <= name.start:
        between = range(match.end, name.start)
    elif name.end <= match.start:
        between = range(name.end, match.start)
    else:
        return False
    return all(words[i] in STOPWORDS for i in between)


def _filters(reading: _Reading, question: _Question) -> tuple[Filter, ...]:
    """
    Conditions on the answers from the parts of the question the reading leaves over.

    Every further exact name becomes a filter, with the relation phrase just before it
    if there is one ("starring Bill Murray"), and negated if a negating word precedes
    it. A leftover relation phrase after a negation becomes a filter on its own ("did
    not win an award"). Whether a filter really belongs to the question is decided
    when it is applied: one that touches none of the answers is ignored.
    """
    names, spare = _leftovers(reading.mention, reading.relation, question)
    filters = []
    for mention in names:
        predicates: tuple[URIRef, ...] = ()
        preceding = [match for match in spare if match.end <= mention.start]
        if preceding:
            match = max(preceding, key=lambda m: m.end)
            predicates = match.predicates
            spare.remove(match)
        negated = any(position < mention.start for position in question.negations)
        filters.append(Filter(predicates, mention.candidates, negated))
    for match in spare:
        if any(position < match.start for position in question.negations):
            filters.append(Filter(match.predicates, (), negated=True))
    # "win an award" matches the award relation twice; one filter is enough.
    return tuple(dict.fromkeys(filters))


def _target_by_word_order(
    mention: EntityMention, relation: RelationMatch, words: list[str]
) -> Target | None:
    """
    The end of the triple asked for, as the position of the name around the phrase says.

    Only phrases that know on which side their subject stands give an answer (see
    "RelationMatch.subject_before"). A possessive counts as a name after a noun: "X's
    remakes" are "the remakes of X".
    """
    if relation.subject_before is None:
        return None
    possessive = words[mention.end : relation.start] == ["s"]
    named_before = mention.end <= relation.start and not possessive
    return Target.TAIL if named_before == relation.subject_before else Target.HEAD


def _films_of_names(words: list[str], mentions: list[EntityMention]) -> list[RelationMatch]:
    """
    The films a name stands before: "Which Wes Anderson movies", "Nolan's films".

    The word "movies" or "films" then implies the relation between the name and the
    answers: the person made them, in one of the roles of "MADE_FILM".
    """
    positions = set()
    for mention in mentions:
        position = mention.end
        if position < len(words) and words[position] == "s":
            position += 1
        if position < len(words) and words[position] in _FILM_WORDS:
            positions.add(position)
    return [RelationMatch(MADE_FILM, i, i + 1, implied=True) for i in sorted(positions)]


def _films_word(relation: RelationMatch, words: list[str]) -> bool:
    """Whether the relation is the one implied by "movies" after a name (see "_films_of_names")."""
    return (
        relation.implied
        and relation.end == relation.start + 1
        and words[relation.start] in _FILM_WORDS
    )


def _unexplained_words(
    words: list[str], explained: set[int], mentions: list[EntityMention]
) -> set[int]:
    """Positions of the words that neither the explained words nor a mention account for."""
    covered = set(explained)
    for mention in mentions:
        covered.update(range(mention.start, mention.end))
    return set(range(len(words))) - covered


def _overlap(match: RelationMatch, start: int, end: int) -> bool:
    return match.start < end and start < match.end


def _joined_question(first: RelationMatch, second: RelationMatch, words: list[str]) -> bool:
    """Whether "and" plus a question word stand between the two relation phrases."""
    earlier, later = sorted((first, second), key=lambda m: m.start)
    for i in range(earlier.end, later.start):
        if words[i] != "and":
            continue
        following = words[i + 1 : later.start + 1]
        if following and following[0] == "also":
            following = following[1:]
        if following and following[0] in _QUESTION_WORDS:
            return True
    return False


def _title_words(mentions: list[EntityMention], words: list[str]) -> set[int]:
    """
    Positions of the words that belong to a title, where a superlative is part of a name.

    These are quoted names, and names of several words with a word that is neither a
    stopword nor a superlative: "The Last Samurai" is a title, but "the last movie" is
    the question asking for the latest film, even if a film is called so.
    """
    positions = set()
    for mention in mentions:
        span = range(mention.start, mention.end)
        content = [i for i in span if words[i] not in STOPWORDS and words[i] not in _SUPERLATIVES]
        if mention.quoted or (len(span) > 1 and content):
            positions.update(span)
    return positions


def _only_relation_words(
    mention: EntityMention, relations: list[RelationMatch], words: list[str]
) -> bool:
    """Whether every word of the mention, apart from stopwords, is part of a relation phrase."""
    content = [i for i in range(mention.start, mention.end) if words[i] not in STOPWORDS]
    return bool(content) and all(
        any(match.start <= i < match.end for match in relations) for i in content
    )


def _inside_longer_name(relation: RelationMatch, mention: EntityMention) -> bool:
    return (
        mention.start <= relation.start
        and relation.end <= mention.end
        and relation.end - relation.start < mention.end - mention.start
    )


def _exists(iterator) -> bool:
    return next(iter(iterator), None) is not None
