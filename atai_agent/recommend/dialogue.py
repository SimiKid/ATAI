"""
The recommendation dialogue: what the bot asks, and when it recommends.

The course asks for recommendations that come out of a conversation (evaluation 4):
rather than recommending at once, the bot asks about the user's preferences first. The
dialogue here asks at least one question and at most two:

1. The first question comes from what the liked films share. When they share a person,
   the user chooses between more films of that person and other films of the same kind
   ("Both were directed by Park Chan-wook. More of his films, or other romance films
   from South Korea?"). When they share a genre and only some of them another one, the
   user chooses whether that one matters ("All three are horror films from the 2010s,
   and two are also mystery films...").
2. A second question follows only while many films still fit: a sub-genre or a period.

Then three films are recommended with the relations that explain them, and the dialogue
stays open for feedback: films already seen, "more", "something older", "more like the
second one".
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from rdflib import URIRef

from atai_agent.handlers.phrasing import choose
from atai_agent.kg.labels import normalize
from atai_agent.nlu.entities import STOPWORDS
from atai_agent.recommend.films import Kind, Relation
from atai_agent.recommend.phrasing import Phrasing, genre_name, join
from atai_agent.recommend.preferences import (
    OLD_UNTIL,
    PERSON_KINDS,
    RECENT_FROM,
    PreferenceReader,
    Preferences,
)
from atai_agent.recommend.recommender import Recommender, Request

# How many films are recommended at a time.
RECOMMENDATIONS = 3
# The most questions asked before recommending.
MAX_QUESTIONS = 2
# With more films than this still fitting after the first answer, a second question
# narrows them down.
MANY_FILMS = 30
# A choice offered in a question must leave at least this many films.
MIN_CHOICE_FILMS = 5
# A sub-genre offered in the second question must describe at least this many films.
MIN_SUBGENRE_FILMS = 5
# When the user asked for the films of a person and at most this many fit, all of them
# are listed at once ("Tim Burton from the 2000s": five films).
ALL_AT_ONCE = 5
# Said once when the user asked for a running time.
NO_LENGTHS = "My data has no running times, so I cannot check the length."

# Kinds of relation that say what kind of film it is, in the order they describe it in
# the second option of the first question.
_DESCRIPTIVE = (Kind.GENRE, Kind.COUNTRY, Kind.LANGUAGE, Kind.DECADE, Kind.AWARD, Kind.SUBJECT)

# Answers that leave the choice to the bot.
_NEUTRAL = frozenset(
    "either any anything whatever both matter care mind surprise pick choose decide preference "
    "best fine all".split()
)
# Words for the person a question named: "more of his films", "the movies he worked on".
_PRONOUNS = frozenset("he she him his her hers they them their same".split())
_YES = frozenset(
    "yes yeah yep yup sure ok okay good great nice love like please definitely".split()
)
# normalize() splits "don't" into "don" and "t".
_NO = frozenset("no nope nah not never don doesn didn".split())
# Words that turn down what follows them in an answer: "No, I don't like her".
_NEGATIONS = _NO | {"hate", "dislike"}
# "I don't mind", "it doesn't matter": a negation that leaves the choice to the bot.
_INDIFFERENT = frozenset("mind matter care".split())
# How many words after a negation it covers, up to a word of contrast ("not him, but
# his writer").
NEGATION_SCOPE = 3
_CONTRAST = frozenset("but rather instead though prefer".split())
_ORDINALS = {"first": 0, "1st": 0, "former": 0, "second": 1, "2nd": 1, "latter": 1}
_ORDINAL = re.compile(r"\b(first|1st|second|2nd|third|3rd|last|latter|former)\b")
_POSITIONS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}
_THANKS = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|great|perfect|awesome|cool|nice|sounds good|thanks?|thank you"
    r"|that s all|that is all|no thanks?|nope|i m good|bye|goodbye)\W*)+$"
)
_SEEN_SHOWN = re.compile(
    r"\b(?:seen|watched|saw|know)\s+(?:it|them|all|those|these|both|that one|this one)\b"
)
_SEEN = re.compile(r"\b(?:seen|watched|saw|know)\b")
_LIKE = re.compile(r"\b(?:like|similar to)\b")
_MORE = re.compile(
    r"\b(?:more|others?|another|else|different|next|new ones?|further)\b|^\W*(?:and|ok)\W*$"
)
_OLDER = re.compile(r"\b(?:older|earlier)\b")
# "more of his films" while a question waits: the user wants more of what was asked for.
_MORE_OF = re.compile(r"\bmore (?:of )?(?:his|her|their|them|those|these|that|the same)\b")
# A "why" about the dialogue itself: "why?", "why these?", "why did you recommend the first
# one?", "how come?". Any other "why" is a message of its own, for the whole guardrail:
# "Why is the sky blue?", "What makes a good poison?".
_WHY = re.compile(
    r"^(?:(?:but|and|so|ok|okay|hmm|wait) )*(?:why|how come)(?: (?:not|so|that|is that))?$"
    r"|\b(?:why|how come)\b.*\b(?:recommend(?:ed|ing)?|suggest(?:ed|ing)?|pick(?:ed)?|chose"
    r"|choose|ask(?:ed|ing)?|need to know|these|those|them|this one|that one)\b"
    r"|\b(?:why|how come)\b.*\b(?:first|second|third|last|1st|2nd|3rd)(?: (?:one|film|movie))?$"
    r"|\bwhat makes (?:you|them|these|those)\b"
)
# "Why Dunkirk?": a short "why" before the title of a recommended film.
_WHY_A_FILM = re.compile(r"^(?:(?:but|and|so|ok|okay) )*why (?:not )?(?:\S+ ?){1,6}$")
_WHY_QUESTION = re.compile(r"^(?:\S+ ){0,2}why (?:did|do|does|is|are|was|were|can|would|should)\b")
# How a question opens, for feedback that is no question ("I don't like violent films").
_QUESTION = re.compile(
    r"^(?:who|whom|whose|what|which|when|where|how|why|is|are|was|were|did|does|do|can|could)\b"
)
# Words of a wish about the films to recommend: "I don't like violent films", "something
# less dark", "not so long".
_WISH = re.compile(
    r"\b(?:i|me|my|we|something|anything|nothing|not|no|don|less|more|too|without|prefer"
    r"|rather|instead)\b"
)
NOT_UNDERSTOOD_FEEDBACK = (
    "Sorry, I can't tell that from my data. You can name a genre, an actor or a period, "
    "say which of these films you have seen, or ask for something older or newer."
)
_NEWER = re.compile(r"\b(?:newer|more recent|later|recent)\b")


@dataclass(frozen=True)
class Option:
    """One answer to a question, with what choosing it changes."""

    words: frozenset[str]
    required: frozenset[Relation] = frozenset()
    ignored: frozenset[Relation] = frozenset()
    # Relations that are no longer required once this answer is chosen.
    dropped: frozenset[Relation] = frozenset()
    from_year: int | None = None
    to_year: int | None = None


@dataclass
class State:
    """
    What the dialogue of one chatroom has settled so far.

    ``options`` are the answers to the question asked last: None when no question is
    waiting for an answer, empty for an open question that any preference answers.
    """

    liked: list[URIRef] = field(default_factory=list)
    required: set[Relation] = field(default_factory=set)
    excluded: set[Relation] = field(default_factory=set)
    ignored: set[Relation] = field(default_factory=set)
    seen: set[URIRef] = field(default_factory=set)
    from_year: int | None = None
    to_year: int | None = None
    asked: int = 0
    # The kinds of question asked so far: "shared", "subgenre", "period".
    topics: set[str] = field(default_factory=set)
    options: tuple[Option, ...] | None = None
    asked_again: bool = False
    shown: list[URIRef] = field(default_factory=list)
    recommended: set[URIRef] = field(default_factory=set)
    # Sentences said before the next question or recommendations, then forgotten.
    intro: str | None = None
    # The liked films leave nothing to ask about: recommend without a question.
    at_once: bool = False
    # The user leaves everything to the bot ("surprise me"): the best-rated films.
    anything: bool = False
    # Why each film shown was recommended, for "why did you recommend the first one?".
    reasons: dict[URIRef, tuple[Relation, ...]] = field(default_factory=dict)

    def say_first(self, sentence: str) -> None:
        """Say a sentence before the next question or recommendations."""
        self.intro = f"{self.intro} {sentence}" if self.intro else sentence

    def request(self) -> Request:
        return Request(
            liked=tuple(self.liked),
            required=frozenset(self.required),
            excluded=frozenset(self.excluded),
            ignored=frozenset(self.ignored),
            seen=frozenset(self.seen | self.recommended),
            from_year=self.from_year,
            to_year=self.to_year,
        )


@dataclass(frozen=True)
class Reply:
    """The text to send, and the state of the dialogue after it (None once it is over)."""

    text: str
    state: State | None


class Dialogue:
    """
    Leads the recommendation dialogue of a chatroom, one message at a time.

    ``is_question`` tells whether a message is a movie question for the factual handler
    ("Who directed Oldboy?"), which a dialogue in progress lets through.
    """

    def __init__(
        self,
        recommender: Recommender,
        reader: PreferenceReader,
        phrasing: Phrasing,
        is_question: Callable[[str], bool] = lambda message: False,
    ) -> None:
        self.recommender = recommender
        self.reader = reader
        self.phrasing = phrasing
        self.is_question = is_question

    def start(self, message: str) -> Reply:
        """The first reply to a request for recommendations."""
        state = State()
        self._apply(state, self.reader.read(message))
        return self._next(state)

    def recommend_at_once(self, message: str) -> str | None:
        """
        Recommendations for a message alone, without a dialogue: for callers that keep no
        conversation, such as the evaluation scripts. None when the message names nothing
        to go on.
        """
        state = State()
        self._apply(state, self.reader.read(message))
        if not (state.liked or state.required):
            return None
        return self._recommend(state)

    def answer(self, message: str, state: State) -> Reply | None:
        """
        The reply to a message of a dialogue in progress, or None when the message is
        not part of it (a movie question, or something the dialogue cannot read).
        """
        text = " ".join(normalize(message).split())
        if state.options is not None:
            return self._answer_question(message, text, state)
        if _THANKS.match(text) is not None:
            return Reply(
                choose(
                    (
                        "Enjoy the movie! Ask me anytime if you want more recommendations.",
                        "You're welcome, enjoy! I'm here if you want more ideas.",
                    ),
                    "recommendation-end",
                ),
                None,
            )
        if state.reasons and self._asks_why(message, text, state):
            return Reply(self._explanation(message, text, state), state)
        if self.is_question(message):
            return None
        kept = self._kept_after_seen(message, state)
        if kept is not None:
            return Reply(kept, state)
        if not self._read_feedback(message, text, state):
            if (
                not state.shown
                or _QUESTION.match(text)
                or message.rstrip().endswith("?")
                or not _WISH.search(text)
            ):
                # "Jaws director" is a movie question, not feedback.
                return None
            # "I don't like violent films": a wish the data cannot check. The dialogue
            # says so rather than passing it on as a movie question.
            return Reply(NOT_UNDERSTOOD_FEEDBACK, state)
        return Reply(self._recommend(state), state)

    def _kept_after_seen(self, message: str, state: State) -> str | None:
        """
        "Then Fitzcarraldo and Signs of Life." after "I already watched Nosferatu the
        Vampyre but I didn't like it": when the user only names films of the list just
        shown as seen or disliked, the rest of that list still stands.
        """
        preferences = self.reader.read(message)
        named = [*preferences.seen, *preferences.disliked]
        if (
            not named
            or preferences.liked
            or preferences.wanted
            or preferences.unwanted
            or preferences.from_year is not None
            or preferences.to_year is not None
        ):
            return None
        films = set(self.recommender.resolve(named))
        rest = [film for film in state.shown if film not in films]
        if not films or not films <= set(state.shown) or not rest:
            return None
        state.seen |= films
        state.shown = rest
        return (
            f"Then I'd go for {self.phrasing.films(rest)}. Would you like more ideas, or "
            "something different?"
        )

    def understands(self, message: str, state: State) -> bool:
        """
        Whether a message reads as an answer in this dialogue: a choice, a preference or
        feedback. The guardrail model may then be skipped (Router).
        """
        text = " ".join(normalize(message).split())
        words = set(text.split())
        if state.options is not None and (
            self._choose(state.options, text) is not None
            or words & _NEUTRAL
            or _MORE_OF.search(text)
        ):
            return True
        if state.shown and (_THANKS.match(text) or _SEEN_SHOWN.search(text) or _MORE.search(text)):
            return True
        if state.reasons and self._asks_why(message, text, state):
            return True
        if state.options is not None and _WHY.search(text):
            return True
        return bool(self.reader.read(message))

    def _answer_question(self, message: str, text: str, state: State) -> Reply | None:
        if _WHY.search(text):
            # "Why?" to the question: what the answer is for.
            films = "the films in my data"
            if state.liked or state.required:
                count = len(self.recommender.fitting(state.request()))
                films = f"the {count} films that fit so far"
            return Reply(
                f"So that I can pick the right ones among {films}. You can also say "
                "'either' and I'll pick the best-rated ones.",
                state,
            )
        if self.is_question(message):
            return None
        option = self._choose(state.options, text)
        preferences = self.reader.read(message)
        neutral = bool(set(text.split()) & _NEUTRAL or _MORE_OF.search(text))
        if option is None and not preferences and not neutral:
            if not state.asked_again:
                state.asked_again = True
                if not state.options:
                    return Reply(
                        "No problem! Just name a movie you liked, or a genre like comedy "
                        "or horror, and I'll take it from there.",
                        state,
                    )
                return Reply(
                    "Sorry, I didn't quite get that. Could you tell me which you prefer? "
                    "You can also say 'either' and I'll pick.",
                    state,
                )
        if option is not None:
            state.required -= option.dropped
            state.required |= option.required
            state.ignored |= option.ignored
            state.from_year = option.from_year or state.from_year
            state.to_year = option.to_year or state.to_year
        elif neutral and not preferences:
            # "either", "I don't mind": the user leaves the choice to the bot, which said
            # it would then pick the best-rated ones. No further question.
            state.asked = MAX_QUESTIONS
            state.anything = True
        elif preferences and state.options:
            # "I would prefer drama movies": the user said what they want instead of
            # choosing between the options, which answers the question; asking again
            # would not listen. An open question ("a movie you enjoyed, or a genre?") is
            # different: its answer is where the dialogue starts.
            state.asked = MAX_QUESTIONS
        self._apply(state, preferences)
        state.options = None
        state.asked_again = False
        return self._next(state)

    def _next(self, state: State) -> Reply:
        """Ask the next question, or recommend when no question is left to ask."""
        if not (
            state.liked
            or state.required
            or state.from_year
            or state.to_year
            or state.excluded
            or state.anything
        ):
            state.options = ()
            intro, state.intro = state.intro, None
            if intro is not None:
                # "I don't know 'Xyzabc', I'm afraid: it is not in my data."
                state.asked += 1
                return Reply(
                    f"{intro} Could you name a movie you enjoyed, or a genre, an actor or a "
                    "period you are in the mood for?",
                    state,
                )
            if state.asked:
                return Reply(
                    "I need a little more to go on. Which movie did you enjoy lately, or "
                    "which genre, actor or period are you in the mood for?",
                    state,
                )
            state.asked += 1
            return Reply(
                choose(
                    (
                        "Happy to help! Tell me a movie or two you enjoyed, or a genre, an "
                        "actor or a period you are in the mood for.",
                        "Sure! Which movies did you enjoy lately? Or tell me a genre, actor "
                        "or period you'd like.",
                    ),
                    "recommendation-open",
                ),
                state,
            )
        question = None
        if state.asked < MAX_QUESTIONS and state.liked and "first" not in state.topics:
            # Also after an open question: "Can you recommend a movie?" "I liked Jaws".
            state.topics.add("first")
            question = self._first_question(state)
        # A second question follows only while many films still fit.
        narrow = state.asked == 0 or (
            state.asked < MAX_QUESTIONS
            and len(self.recommender.fitting(state.request())) > MANY_FILMS
        )
        if question is None and not state.at_once and narrow:
            question = self._second_question(state)
        if question is not None:
            text, state.options = question
            state.asked += 1
            intro, state.intro = state.intro, None
            return Reply(f"{intro} {text}" if intro else text, state)
        return Reply(self._recommend(state), state)

    def _first_question(self, state: State) -> tuple[str, tuple[Option, ...]] | None:
        """
        A choice drawn from what the liked films share: the people they share against
        the kind of film they are, or the genre all of them have against a relation only
        some of them share.
        """
        count = len(state.liked)
        shared = [
            item
            for item in self.recommender.shared(state.liked)
            if item.relation not in state.ignored and self._nameable(item.relation)
        ]
        full = [item.relation for item in shared if item.count == count]
        partial = [item.relation for item in shared if item.count < count]
        subject = self.phrasing.subject(count, state.liked[0] if state.liked else None)
        person = next((relation for relation in full if relation.kind in PERSON_KINDS), None)
        if person is not None:
            kind_of_film = self._kind_of_film(
                [relation for relation in full if relation.kind in _DESCRIPTIVE], state
            )
            first = Option(
                _words_of(self.phrasing.name(person.value)) | _PRONOUNS,
                required=frozenset({person}),
            )
            statement = f"{subject} {self.phrasing.statement([person], count)}."
            if not kind_of_film:
                # Nothing else the films share is worth a choice (three films by Werner
                # Herzog of three genres): his other films are recommended at once.
                state.required.add(person)
                state.at_once = True
                state.say_first(statement)
                return None
            second = Option(
                frozenset().union(*(self._relation_words(r) for r in kind_of_film))
                | {"other", "others", "different"},
                required=frozenset(kind_of_film),
                ignored=frozenset({person}),
            )
            text = (
                f"{statement} Would you like more {self.phrasing.group([person])}, or other "
                f"{self.phrasing.group(kind_of_film)}?"
            )
            state.topics.add("shared")
            return text, (first, second)
        descriptive = [relation for relation in full if relation.kind in _DESCRIPTIVE][:2]
        extra = next(
            (relation for relation in partial if relation.kind is Kind.GENRE),
            next((relation for relation in partial if relation.kind in _DESCRIPTIVE), None),
        )
        if not descriptive or extra is None:
            if descriptive and not state.required:
                # "Both are science fiction films from the 2010s": no choice to offer, but
                # their genre is what the films to recommend have, and the next question
                # narrows it down.
                state.say_first(f"{subject} {self.phrasing.statement(descriptive, count)}.")
                state.required |= {r for r in descriptive if r.kind is Kind.GENRE}
            return None
        some = sum(1 for film in state.liked if extra in self.recommender.relations.of(film))
        statement = (
            f"{subject} {self.phrasing.statement(descriptive, count)}, and "
            f"{_number(some)} {'is' if some == 1 else 'are'} also "
            f"{self.phrasing.group([extra]).removeprefix('films ')}."
        )
        first = Option(
            frozenset().union(*(self._relation_words(r) for r in descriptive))
            | {"stick", "just", "only"},
            required=frozenset(descriptive),
            ignored=frozenset(partial),
        )
        second = Option(
            self._relation_words(extra) | {"too", "also"},
            required=frozenset([*descriptive, extra]),
        )
        text = (
            f"{statement} Should I stick to {self.phrasing.group(descriptive)}, or look for "
            f"ones that are also {self.phrasing.group([extra]).removeprefix('films ')}?"
        )
        state.topics.add("shared")
        return text, (first, second)

    def _kind_of_film(self, relations: list[Relation], state: State) -> list[Relation]:
        """
        The genre and one more descriptive relation the liked films share, as long as
        enough other films have them too.
        """
        ordered = sorted(relations, key=lambda relation: _DESCRIPTIVE.index(relation.kind))
        chosen: list[Relation] = []
        for relation in ordered:
            if any(other.kind is relation.kind for other in chosen):
                continue
            candidate = [*chosen, relation]
            request = Request(
                liked=tuple(state.liked),
                required=frozenset(candidate),
                seen=frozenset(state.seen),
            )
            if len(self.recommender.fitting(request)) >= MIN_CHOICE_FILMS:
                chosen = candidate
            if len(chosen) == 2:
                break
        return chosen

    def _second_question(self, state: State) -> tuple[str, tuple[Option, ...]] | None:
        """A sub-genre among the films that still fit or, without one, a period."""
        fitting = self.recommender.fitting(state.request())
        counts = Counter(
            relation
            for film in fitting
            for relation in self.recommender.relations.of(film)
            if relation.kind is Kind.GENRE
            and relation not in state.required
            and relation not in state.excluded
            and self.recommender.relations.share(relation) <= self.recommender.max_share
        )
        asked_for = {
            genre_name(self.phrasing.name(relation.value))
            for relation in state.required
            if relation.kind is Kind.GENRE
        }
        subgenres: dict[str, Relation] = {}
        for relation, count in counts.most_common():
            if self.phrasing.labels.label(relation.value) is None:
                continue
            name = genre_name(self.phrasing.name(relation.value))
            # "comedy" is no kind of comedy film.
            if name in asked_for:
                continue
            # "film adaptation" or "film based on literature" says where a film comes
            # from, not what style it has.
            if name.startswith("film "):
                continue
            if MIN_SUBGENRE_FILMS <= count < len(fitting) and name not in subgenres:
                subgenres[name] = relation
            if len(subgenres) == 3:
                break
        if len(subgenres) >= 2 and "subgenre" not in state.topics:
            state.topics.add("subgenre")
            names = join(list(subgenres), "or")
            subgenres = list(subgenres.values())
            text = choose(
                (
                    f"Any kind in particular, like {names}? Or should I just pick the "
                    "best-rated ones?",
                    f"Do you have a favorite style, for example {names}? Otherwise I'll "
                    "go for the best-rated ones.",
                ),
                "recommendation-subgenre",
            )
            options = tuple(
                Option(self._relation_words(genre), required=frozenset({genre}))
                for genre in subgenres
            )
            return text, options
        if state.from_year is not None or state.to_year is not None or "period" in state.topics:
            return None
        state.topics.add("period")
        text = "Any period you prefer, like recent films or older classics? Or is any fine?"
        options = (
            Option(
                frozenset({"recent", "new", "newer", "latest", "modern"}), from_year=RECENT_FROM
            ),
            Option(frozenset({"old", "older", "classic", "classics"}), to_year=OLD_UNTIL),
        )
        return text, options

    def _recommend(self, state: State) -> str:
        intro, state.intro = state.intro, None
        text = self._recommendations(state)
        return f"{intro} {text}" if intro else text

    def _person_asked_for(self, state: State) -> Relation | None:
        return next((r for r in sorted(state.required) if r.kind in PERSON_KINDS), None)

    def _propose_person(self, state: State) -> str | None:
        """
        When the films of the person asked for have run out, offer the actor most of
        them share: "Four of them star Helena Bonham Carter. Do you like her?". Asked
        once; None when no actor of several of these films has other films that fit.
        """
        person = self._person_asked_for(state)
        if person is None or "person" in state.topics:
            return None
        request = state.request()
        films = [
            film
            for film in self.recommender.relations.films_with(person)
            if film in request.seen or film in request.liked
        ]
        counts = Counter(
            relation
            for film in films
            for relation in self.recommender.relations.of(film)
            if relation.kind is Kind.CAST and relation.value != person.value
        )
        for actor, count in sorted(counts.items(), key=lambda item: (-item[1], str(item[0].value))):
            if count < 2:
                break
            if self.phrasing.labels.label(actor.value) is None:
                continue
            required = (state.required - {person}) | {actor}
            wider = Request(
                required=frozenset(required),
                excluded=request.excluded,
                seen=request.seen,
                from_year=request.from_year,
                to_year=request.to_year,
            )
            if not self.recommender.fitting(wider):
                continue
            name = self.phrasing.name(actor.value)
            state.topics.add("person")
            state.asked = MAX_QUESTIONS
            state.shown = []
            state.options = (
                Option(
                    _YES | _PRONOUNS | _words_of(name),
                    required=frozenset({actor}),
                    dropped=frozenset({person}),
                ),
                Option(_NO),
            )
            return (
                f"That is all I have of {self.phrasing.group([person])}. "
                f"{_number(count).capitalize()} of them star {name}. Do you like "
                f"{name}? I could look for other films with {name}."
            )
        return None

    def _recommendations(self, state: State) -> str:
        count = RECOMMENDATIONS
        if not state.liked and self._person_asked_for(state) is not None:
            fitting = len(self.recommender.fitting(state.request()))
            if RECOMMENDATIONS < fitting <= ALL_AT_ONCE:
                count = fitting
        recommendations = self.recommender.recommend(state.request(), count)
        if not recommendations:
            proposal = self._propose_person(state)
            if proposal is not None:
                return proposal
            state.shown = []
            return (
                "I couldn't find another movie in my data that fits all of that. Could you "
                "loosen one of your wishes, for example the period or the genre?"
            )
        films = [recommendation.film for recommendation in recommendations]
        state.shown = films
        state.recommended |= set(films)
        state.reasons.update((item.film, item.reasons) for item in recommendations)
        # The recommendations are described by what the user asked for and what all the
        # liked films share, not by what they happen to have in common besides.
        wanted = state.required | {
            item.relation
            for item in self.recommender.shared(state.liked)
            if item.count == len(state.liked) and item.relation not in state.ignored
        }
        common = [
            relation
            for relation in recommendations[0].reasons
            if relation in wanted
            and self._nameable(relation)
            and all(relation in other.reasons for other in recommendations[1:])
        ]
        listing = self.phrasing.films(films)
        number = _number(len(films))
        if common:
            group = self.phrasing.group(_describing(common))
            text = choose(
                (
                    f"Here are {number} {group} you might like: {listing}.",
                    f"You might enjoy these {group}: {listing}.",
                    f"How about these {group}: {listing}?",
                ),
                "recommendation-list",
            )
        else:
            described = [
                f"{self.phrasing.film(item.film)}, {reason}"
                if (reason := self._reason(item.reasons))
                else self.phrasing.film(item.film)
                for item in recommendations
            ]
            if all(item.reasons == () for item in recommendations):
                text = f"Here are {number} of the best-rated films in my data: {listing}."
            else:
                text = f"Here are {number} films you might like: {'; '.join(described)}."
        link = self._link_to_liked(state, recommendations, common)
        if link is not None:
            text = f"{text} {link}"
        follow_up = choose(
            (
                "Have you seen any of them, or would you like something different?",
                "Would you like more like one of these, or something else?",
            ),
            "recommendation-follow-up",
        )
        return f"{text} {follow_up}"

    def _link_to_liked(self, state: State, recommendations, common: list[Relation]) -> str | None:
        """
        What ties the recommendations to the films the user named, when the list is not
        already described by it: "Two of them were directed by Wong Kar-wai, like the
        films you named." after "I would prefer drama movies".

        Only a person or a series that all the liked films share is named, and only
        when at least two of the recommended films have it (or the only one).
        """
        if not state.liked:
            return None
        described = {relation.value for relation in common}
        liked = len(state.liked)
        for item in self.recommender.shared(state.liked):
            relation = item.relation
            if (
                item.count < liked
                or relation.kind not in (*PERSON_KINDS, Kind.SERIES)
                or relation.value in described
                or relation in state.ignored
                or self.phrasing.labels.label(relation.value) is None
            ):
                continue
            having = sum(1 for other in recommendations if relation in other.reasons)
            total = len(recommendations)
            if having < min(2, total):
                continue
            if having == total:
                subject = "It" if total == 1 else self.phrasing.subject(total)
            else:
                subject = f"{_number(having).capitalize()} of them"
            films = "the film you named" if liked == 1 else "the films you named"
            return f"{subject} {self.phrasing.statement([relation], having)}, like {films}."
        return None

    def _reason(self, reasons: tuple[Relation, ...]) -> str | None:
        """The strongest reason of a film that can be named, as a phrase after its name."""
        relation = next((reason for reason in reasons if self._nameable(reason)), None)
        if relation is None:
            return None
        if relation.kind is Kind.GENRE:
            return "a " + self.phrasing.group([relation]).removesuffix("s")
        return self.phrasing.group([relation]).removeprefix("films ")

    def _explanation(self, message: str, text: str, state: State) -> str:
        """
        Why films were recommended, from the reasons kept when they were shown. "Why the
        first one?" is about one film of the list, with its rating; a "why" without one
        is about the films shown last, by what they have in common.
        """
        meant = self._films_meant(message, text, state)
        if len(meant) == 1:
            return f"{self._why(meant[0], state)} Would you like something different?"
        films = meant or [film for film in state.shown if film in state.reasons]
        if not films:
            films = list(state.reasons)[-RECOMMENDATIONS:]
        return f"{self._why_all(films, state)} Would you like something different?"

    def _asks_why(self, message: str, text: str, state: State) -> bool:
        """Whether a message asks why films were recommended, not another "why"."""
        if _WHY.search(text):
            return True
        return bool(
            _WHY_A_FILM.match(text)
            and not _WHY_QUESTION.match(text)
            and self._films_meant(message, text, state)
        )

    def _films_meant(self, message: str, text: str, state: State) -> list[URIRef]:
        """The recommended films a message points at: "the first one", or a title."""
        position = _ORDINAL.search(text)
        if position is not None and state.shown:
            index = _POSITIONS.get(position[1], -1)
            if -len(state.shown) <= index < len(state.shown):
                return [state.shown[index]]
        named = self.recommender.resolve(self.reader.read(message).films)
        return [film for film in named if film in state.reasons]

    def _why(self, film: URIRef, state: State) -> str:
        """One film's reasons and its rating, in a sentence or two."""
        reasons = [reason for reason in state.reasons.get(film, ()) if self._nameable(reason)]
        clauses = self._reason_clauses(reasons, 1, state)
        name = self.phrasing.film(film)
        if clauses:
            sentence = f"{name} {', and '.join(clauses)}."
        else:
            sentence = f"{name} is among the best-rated films that fit what you asked for."
        rating = self.recommender.ratings.get(film)
        if rating is not None:
            sentence += (
                f" The users of my rating data give it {rating.average:.1f} out of 5 "
                f"({rating.count} ratings)."
            )
        return sentence

    def _why_all(self, films: list[URIRef], state: State) -> str:
        """What a list of recommendations has in common, and how it was ranked."""
        common = [
            reason
            for reason in state.reasons.get(films[0], ())
            if self._nameable(reason)
            and all(reason in state.reasons.get(film, ()) for film in films[1:])
        ]
        clauses = self._reason_clauses(common, len(films), state)
        ranking = (
            f"Among the films that fit, they share the most with {self._liked_names(state)}."
            if state.liked
            else "Among the films that fit, they are the best rated in my rating data."
        )
        if not clauses:
            return ranking
        subject = self.phrasing.subject(len(films)) if len(films) > 1 else "It"
        return f"{subject} {', and '.join(clauses)}. {ranking}"

    def _reason_clauses(self, reasons: list[Relation], count: int, state: State) -> list[str]:
        """
        Reasons as verb phrases: what the user asked for ("was directed by Park
        Chan-wook, as you asked"), then what the liked films have too ("was written by
        Jeong Seo-kyeong, like The Handmaiden and Decision to Leave").
        """
        alike_liked = (
            {
                item.relation
                for item in self.recommender.shared(state.liked)
                if item.count == len(state.liked)
            }
            if state.liked
            else set()
        )
        # A person is named once: Park Chan-wook directed and wrote the films.
        unique: dict = {}
        for reason in reasons:
            unique.setdefault(reason.value, reason)
        reasons = list(unique.values())
        asked = [reason for reason in reasons if reason in state.required]
        asked = [reason for reason in asked if reason not in alike_liked]
        alike = [reason for reason in reasons if reason not in asked]
        clauses = []
        if asked:
            clauses.append(f"{self.phrasing.statement(asked[:2], count)}, as you asked")
        if alike and state.liked:
            statement = self.phrasing.statement(alike[:2], count)
            clauses.append(f"{statement}, like {self._liked_names(state)}")
        elif alike:
            clauses.append(self.phrasing.statement(alike[:2], count))
        return clauses

    def _liked_names(self, state: State) -> str:
        names = [self.phrasing.name(film) for film in state.liked[:3]]
        return join(names) if len(state.liked) <= 3 else "the films you named"

    def _read_feedback(self, message: str, text: str, state: State) -> bool:
        """Apply what a message says about the films just recommended; False if nothing."""
        changed = False
        position = _ORDINAL.search(text)
        shown = state.shown
        if position is not None and shown:
            index = _POSITIONS.get(position[1], -1)
            film = shown[index] if -len(shown) <= index < len(shown) else None
            if film is not None and _SEEN.search(text):
                state.seen.add(film)
                changed = True
            elif film is not None and _LIKE.search(text):
                state.liked = [*state.liked, film]
                changed = True
        if _SEEN_SHOWN.search(text) and shown:
            state.seen |= set(shown)
            changed = True
        if shown and _OLDER.search(text):
            years = [year for film in shown if (year := self.recommender.relations.year(film))]
            if years:
                state.to_year, state.from_year = min(years) - 1, None
                changed = True
        elif shown and _NEWER.search(text):
            years = [year for film in shown if (year := self.recommender.relations.year(film))]
            if years:
                state.from_year, state.to_year = max(years) + 1, None
                changed = True
        if not changed:
            preferences = self.reader.read(message)
            if preferences:
                self._apply(state, preferences)
                changed = True
        if not changed and _MORE.search(text) and shown:
            changed = True
        return changed

    def _apply(self, state: State, preferences: Preferences) -> None:
        if preferences.liked:
            readings = [(film,) for film in state.liked] + preferences.liked
            state.liked = self.recommender.resolve(readings)
        for readings in [*preferences.disliked, *preferences.seen]:
            state.seen.update(self.recommender.resolve([readings]))
        for relation in preferences.wanted:
            state.required.add(relation)
            state.excluded.discard(relation)
        for relation in preferences.unwanted:
            state.excluded.add(relation)
            state.required.discard(relation)
        if preferences.from_year is not None:
            state.from_year = preferences.from_year
        if preferences.to_year is not None:
            state.to_year = preferences.to_year
        if preferences.length and "length" not in state.topics:
            state.topics.add("length")
            state.say_first(NO_LENGTHS)
        if preferences.unknown and not preferences.liked:
            names = join([f"'{name}'" for name in preferences.unknown])
            state.say_first(f"I don't know {names}, I'm afraid: it is not in my data.")

    def _choose(self, options: tuple[Option, ...] | None, text: str) -> Option | None:
        """The option an answer picks, by its position or by its words."""
        if not options:
            return None
        ordinal = _ORDINAL.search(text)
        if ordinal is not None and ordinal[1] in _ORDINALS:
            index = _ORDINALS[ordinal[1]]
            if index < len(options):
                return options[index]
        words = _answer_words(text)
        # A pronoun for the person of the question counts double: "the movies he worked
        # on, even if he didn't win an award" picks the person, not the award.
        scores = [
            len(option.words & words) + len(option.words & words & _PRONOUNS) for option in options
        ]
        best = max(scores)
        if best > 0 and scores.count(best) == 1:
            return options[scores.index(best)]
        return None

    def _nameable(self, relation: Relation) -> bool:
        """Whether a relation can be said: the graph has no name for some people."""
        return (
            not isinstance(relation.value, URIRef)
            or self.phrasing.labels.label(relation.value) is not None
        )

    def _relation_words(self, relation: Relation) -> frozenset[str]:
        return _words_of(self.phrasing.name(relation.value))


def _describing(relations: list[Relation]) -> list[Relation]:
    """At most two genres, one award and two other relations, to keep a description short."""
    genres = [relation for relation in relations if relation.kind is Kind.GENRE][:2]
    others: list[Relation] = []
    for relation in relations:
        if relation.kind is Kind.GENRE or (
            relation.kind is Kind.AWARD and any(other.kind is Kind.AWARD for other in others)
        ):
            continue
        others.append(relation)
    return [*genres, *others[:2]]


def _answer_words(text: str) -> set[str]:
    """
    The words of a normalized answer that can pick an option.

    The words a negation covers are left out, so that "No, I don't like her" picks "no"
    rather than the option of the actress, and so is a negation that only says the user
    does not mind ("I don't mind").
    """
    words = text.split()
    kept = set(words)
    for index, word in enumerate(words):
        if word not in _NEGATIONS:
            continue
        following = [other for other in words[index + 1 :] if other != "t"][:NEGATION_SCOPE]
        if following[:1] and following[0] in _INDIFFERENT:
            kept.discard(word)
            continue
        for other in following:
            if other in _CONTRAST:
                break
            if other not in _NEGATIONS:
                kept.discard(other)
    return kept


def _words_of(name: str) -> frozenset[str]:
    """The words of a name that can pick it in an answer, with their plurals."""
    words = {word for word in normalize(name).split() if word not in STOPWORDS}
    words.discard("film")
    plurals = {word[:-1] + "ies" if word.endswith("y") else word + "s" for word in words}
    return frozenset(words | plurals)


def _number(count: int) -> str:
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(count, str(count))
