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
from dataclasses import dataclass, field, replace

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
# are listed at once ("Tim Burton from the 2000s": five films; "Douglas Sirk from the
# 1950s": seven).
ALL_AT_ONCE = 8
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
_ORDINAL = re.compile(r"\b(first|1st|second|2nd|third|3rd|last|latter|former|middle)\b")
_POSITIONS = {
    "first": 0,
    "1st": 0,
    "second": 1,
    "2nd": 1,
    "middle": 1,
    "third": 2,
    "3rd": 2,
    "last": -1,
    "former": 0,
    "latter": -1,
}
# After these, nothing more is needed to pick the film shown: "I'll watch", "I'll take".
# "I'll see" and "ok, I'll try" pick nothing.
_PICKS_ALONE = frozenset(("watch", "take", "pick", "choose", "go with"))
# Words that end a dialogue: "thanks, that's all", "perfect, I'm done".
_CLOSING_WORDS = (
    r"thanks?|thank you|that s all|that is all|that s enough|that is enough|that ll do"
    r"|that will do|no more|nothing else|i m done|i am done|i m good|i m all set|all set"
    r"|bye|goodbye|see you|have a (?:nice|good) (?:day|evening|night)|cheers"
    r"|for (?:today|now|tonight)"
)
_THANKS = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|great|perfect|awesome|cool|nice|sounds good|alright|all right"
    rf"|no thanks?|nope|{_CLOSING_WORDS})\W*)+$"
)
# The words of a thanks that closes the dialogue even while a question waits: "thanks,
# that's all". "ok" or "great" alone may still answer the question.
_CLOSING = re.compile(rf"\b(?:{_CLOSING_WORDS})\b")
# "I'll watch Seven", "ok, I'll go with the second one": the user has picked a film.
_CHOSEN = re.compile(
    r"^(?:(?:ok(?:ay)?|great|perfect|cool|nice|thanks?|thank you|sounds good|alright|then"
    r"|so)\W+)*(?:i think )?(?:i ll|i will|i m going to|i am going to|i d like to|let s)"
    r" (?P<verb>watch|go with|take|pick|choose|try|see|give)\b"
)
_A_TRY = re.compile(r"\s+a (?:try|go|shot|chance)$")
# "the middle one sounds fun": a film shown, picked by its place and a word of liking.
_PICKED = re.compile(
    r"^(?:(?:oh|ok|okay|hmm+|i think|maybe) )*(?:the )?(?:first|1st|second|2nd|third|3rd|last"
    r"|middle) (?:one|film|movie) (?:sounds|looks|seems) (?:(?:so|really|very|pretty) )?"
    r"(?:fun|good|great|interesting|nice|cool|perfect|amazing|promising)\b"
)
# What may follow "I'll watch" for a film shown: "it", "that one".
_THAT_ONE = frozenset(("", "it", "that", "this", "that one", "this one", "one of them", "one"))
# Words that take up a dialogue the room has moved away from: "more like those",
# "another one with him", "something different", "is Head-On similar?".
_TAKES_UP = re.compile(
    r"\b(?:more|another|others?|else|different|similar|those|these|them|ones?|instead)\b"
)
# Such a word alone takes the dialogue up only in a message about films: a short one
# ("another one"), one that names a preference, or one with a word of these. "Tell me
# another way to pick a lock" is not a wish for more films.
MAX_TAKE_UP_WORDS = 5
# Neither a film chosen nor the end of the dialogue: the user decides later. A bare "not
# sure" or "maybe" is no such answer: to a question of the dialogue it leaves the choice
# to the bot (_LEFT_TO_THE_BOT).
_UNDECIDED = re.compile(
    r"(?:ok |okay |hm+ |well )?(?:i ll see|we ll see|let me think(?: about it)?"
    r"|i ll think about it|not sure yet|maybe later)"
)
_ABOUT_FILMS = re.compile(r"\b(?:movies?|films?|watch|recommend\w*|suggest\w*)\b")
_SEEN_SHOWN = re.compile(
    r"\b(?:seen|watched|saw|know)\s+(?:it|them|all|those|these|both|that one|this one)\b"
)
_SEEN = re.compile(r"\b(?:seen|watched|saw|know)\b")
_LIKE = re.compile(r"\b(?:like|similar to)\b")
_MORE = re.compile(
    r"\b(?:more|others?|another|else|different|next|new ones?|further)\b|^\W*(?:and|ok)\W*$"
)
_OLDER = re.compile(r"\b(?:older|earlier)\b")
# Words of an answer that only agrees or only declines: "yes, he is good!", "no thanks".
_AGREEMENT_WORDS = frozenset(
    "is are it that this s sounds looks really very so too one ones he she they him her".split()
)
# "idk", "whatever you think", "sure, why not", "ok cool" to a question: no choice of the
# user's own, which leaves it to the bot, as "either" does.
_LEFT_TO_THE_BOT = re.compile(
    r"^(?:(?:ok|okay|sure|cool|alright|fine|hmm+|well|so|um+|uh+|yeah|honestly) )*"
    r"(?:idk|dunno|i (?:don t|do not) know|no idea|not sure|i m not sure|not really|why not"
    r"|whatever(?: you (?:think|want|like|say|prefer))?|(?:it s )?up to you"
    r"|you (?:choose|pick|decide)|your (?:choice|call)|(?:it )?(?:doesn t|does not) matter"
    r"|i (?:don t|do not) mind|no preference|anything(?: is fine| works| goes)?|surprise me"
    r"|sounds (?:good|great|fine)|cool|fine(?: by me)?|go for it|go (?:ahead|on)|sure|ok|okay"
    r"|alright)"
    r"(?: (?:really|honestly|then|i guess))?$"
)
# "go ahead", "so go on and recommend": more of the same.
_GO_ON = re.compile(r"\b(?:go ahead|go on|continue|keep going|recommend)\b")
# "which one?", "what do you mean?": the question was not clear.
_UNCLEAR = re.compile(
    r"^(?:which(?: ones?)?|what(?: do you mean)?|what are the options|huh|pardon|sorry"
    r"|i don t understand|i do not understand)$"
)
# "Is Head-On similar?", "what about Oldboy?": a question about a film the user names.
_ASKS_ABOUT_A_FILM = re.compile(r"^(?:is|are|would|what about|how about|and)\b")
# A yes-no question, and the words of one on a fact of a film, for the factual handler:
# "Is Jaws also directed by Steven Spielberg?".
_YES_NO_QUESTION = re.compile(r"^(?:is|are|was|were|does|did)\b")
_FACT = re.compile(
    r"\b(?:direct\w*|starr?\w*|actors?|actress\w*|acted|cast|writ\w*|wrote|compos\w*"
    r"|produc\w*|releas\w*|came out|genre|rated|rating|imdb)\b"
)
# "Can you recommend something different?" to an offer of the bot.
_DIFFERENT = re.compile(r"\b(?:different|else|another|other)\b")
# A different kind of film than the one shown: "something different", "anything else".
_SOMETHING_DIFFERENT = re.compile(
    r"\b(?:different|something else|anything else|another (?:genre|kind|type)"
    r"|other (?:genres?|kinds?|types?))\b"
)
# A genre asked for in place of the one before: "what about horror?", "and westerns?".
_INSTEAD = re.compile(
    r"^(?:(?:ok|okay|so|hmm|well) )*(?:and|what about|how about|now)\b|\binstead\b"
)
# "Can you recommend one with Brad Pitt?": a film of the kind asked for so far.
_ONE_OF_THE_KIND = re.compile(r"\b(?:one|ones|some|any|something|anything)\b")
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
_WHY_ALONE = re.compile(
    r"^(?:(?:but|and|so|ok|okay|hmm|wait) )*(?:why|how come)(?: (?:not|so|that|is that))?$"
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
    # A plain "yes" picks this answer.
    agreed: bool = False
    # The bot's own offer ("Would you like other films with Rock Hudson?"), which a
    # request for something different also takes.
    offered: bool = False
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
    # The question asked last, to say it again when the user asks what it means.
    question: str | None = None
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
    # The user ended the dialogue ("that's all"): only a message that takes it up again
    # goes back to it.
    closed: bool = False
    # How the last list of films was named ("horror films"), so that the next list of
    # the same kind does not name it again ("Here are three more").
    named: str | None = None
    # Films shown before that the next list may name again, after an answer that
    # narrows them down ("I would prefer drama movies"): the reply then says so.
    again: set[URIRef] = field(default_factory=set)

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
    # False when the dialogue did not understand the answer and only asks again.
    understood: bool = True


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

    def start(self, message: str, taste: State | None = None) -> Reply:
        """
        The first reply to a request for recommendations.

        ``taste`` is the dialogue the room had before: the films it has seen and been
        recommended are not proposed again. What it asked for is not kept, since a new
        request says what is wanted now.
        """
        preferences = self.reader.read(message)
        reply = self._first(preferences, taste, keep_recommended=True)
        if taste is not None and not reply.state.shown and reply.state.options is None:
            # The same request again, with every film that fits already recommended:
            # the films are named a second time rather than none at all. A reply that
            # asks a question first has not run out of films.
            reply = self._first(preferences, taste, keep_recommended=False)
        return reply

    def _first(
        self, preferences: Preferences, taste: State | None, keep_recommended: bool
    ) -> Reply:
        state = State()
        if taste is not None:
            state.seen = set(taste.seen)
            if keep_recommended:
                state.recommended = set(taste.recommended)
        self._apply(state, preferences)
        return self._next(state)

    def takes_up(self, message: str) -> bool:
        """
        Whether a message clearly goes back to the dialogue after the room moved on, or
        after the user closed it: "more like those", "something different", "thriller".
        A "yes", an "either" or a "thanks" does not: it answers whatever came last.
        """
        text = " ".join(normalize(message).split())
        if self.is_question(message):
            return False
        if _TAKES_UP.search(text) and (
            len(text.split()) <= MAX_TAKE_UP_WORDS or _ABOUT_FILMS.search(text)
        ):
            return True
        asks = _QUESTION.match(text) is not None or message.rstrip().endswith("?")
        return not asks and bool(self.reader.read(message))

    def narrows(self, message: str, state: State) -> bool:
        """
        Whether a request adds a person to the kind of film asked for so far: "Can you
        recommend one with Brad Pitt?" in a dialogue about thrillers. Only when some
        films have both.
        """
        if _ONE_OF_THE_KIND.search(" ".join(normalize(message).split())) is None:
            return False
        preferences = self.reader.read(message)
        if (
            preferences.liked
            or not preferences.wanted
            or any(relation.kind not in PERSON_KINDS for relation in preferences.wanted)
        ):
            return False
        kept = {relation for relation in state.required if relation.kind not in PERSON_KINDS}
        if not kept:
            return False
        # Films already recommended count: they may be named again for the person.
        request = replace(
            state.request(),
            required=frozenset(kept | set(preferences.wanted)),
            seen=frozenset(state.seen),
        )
        return bool(self.recommender.fitting(request))

    def narrow(self, message: str, state: State) -> Reply:
        """The films of the kind asked for so far with the person a request names."""
        state.required = {r for r in state.required if r.kind not in PERSON_KINDS}
        self._apply(state, self.reader.read(message))
        state.options = None
        state.asked = MAX_QUESTIONS
        # A request reopens a dialogue the user had closed.
        state.closed = False
        request = state.request()
        if not self.recommender.recommend(request, 1):
            # "Cast Away" was among the dramas shown first, and is his only drama.
            state.recommended -= self.recommender.fitting(replace(request, seen=state.seen))
        return Reply(self._recommend(state), state)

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

    def answer(self, message: str, state: State, attending: bool = True) -> Reply | None:
        """
        The reply to a message of a dialogue in progress, or None when the message is
        not part of it (a movie question, or something the dialogue cannot read).

        ``attending`` is False when the last reply of the room was not the dialogue's, or
        the user closed it: only a message that takes it up again is then answered.
        """
        text = " ".join(normalize(message).split())
        if not attending:
            if not self.takes_up(message):
                return None
            state.closed = False
        if _UNDECIDED.fullmatch(text):
            if not state.shown:
                return Reply("No rush! Tell me whenever you know what you'd like to watch.", state)
            return Reply(
                "No rush! Tell me if you'd like more like these, or something different.",
                state,
            )
        chosen = self._chosen(message, text, state)
        if chosen is not None:
            return self._close(state, chosen)
        if _THANKS.match(text) is not None and (
            state.options is None or _CLOSING.search(text) is not None
        ):
            return self._close(
                state,
                choose(
                    (
                        "Enjoy the movie! Ask me anytime if you want more recommendations.",
                        "You're welcome, enjoy! I'm here if you want more ideas.",
                    ),
                    "recommendation-end",
                ),
            )
        if self._asks_a_fact(message, text):
            return None
        fit = self._fit_of_a_named_film(message, text, state)
        if fit is not None:
            return Reply(fit, state)
        if self._wants_different(message, text, state):
            return Reply(self._different(state, text), state)
        self._switch_genre(message, text, state)
        if (
            state.options is not None
            and state.shown
            and _WHY_ALONE.match(text) is None
            and self._asks_why(message, text, state)
        ):
            # "Why the first one?" is about a film shown beside the question; a "why?"
            # alone is about the question.
            return Reply(self._explanation(message, text, state), state)
        if state.options is not None:
            if not (state.shown and self._is_feedback(text)):
                return self._answer_question(message, text, state)
            # The reply recommended films beside its question: "I've seen all of them" is
            # about the films, and the question is dropped.
            state.options = None
        if state.reasons and self._asks_why(message, text, state):
            return Reply(self._explanation(message, text, state), state)
        if self.is_question(message):
            return None
        kept = self._kept_after_seen(message, state)
        if kept is not None:
            return Reply(kept, state)
        shown = list(state.shown)
        words = set(text.split())
        if shown and words & _NO and words <= _NO | _YES | _AGREEMENT_WORDS | {"thanks", "thank"}:
            return Reply(
                "No problem. What would you like instead? You can name a genre, an actor, a "
                "period or a movie you enjoyed.",
                state,
            )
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
        if _SEEN_SHOWN.search(text) is not None:
            proposal = self._propose_shared_person(state, shown)
            if proposal is not None:
                return Reply(proposal, state)
        return Reply(self._recommend(state), state)

    def _wants_different(self, message: str, text: str, state: State) -> bool:
        """
        Whether an answer asks for a different kind of film than the one shown, and
        names none: "something different please", "and something different?". An
        answer of the question waiting ("other crime films") and the bot's own offer
        are read as such instead.
        """
        if not (state.shown or state.options) or _SOMETHING_DIFFERENT.search(text) is None:
            return False
        if _SEEN_SHOWN.search(text) is not None:
            # "I've already seen all of them. Can you recommend something different?"
            # asks for other films of the same kind: "different" refers to the films
            # the user has seen, not to the request, which still stands. A "something
            # different" after that changes the kind.
            return False
        if state.options and (
            self._choose(state.options, text) is not None
            or any(option.offered for option in state.options)
        ):
            return False
        preferences = self.reader.read(message)
        return not (preferences.liked or preferences.wanted)

    def _different(self, state: State, text: str) -> str:
        """
        Start again from nothing but the films the room has seen or been recommended,
        and leave out the genres asked for so far. The next question then offers other
        kinds of film, with the best-rated ones of them beside it.
        """
        genres = {relation for relation in state.required if relation.kind is Kind.GENRE}
        state.liked, state.required, state.ignored = [], set(), set()
        state.excluded = genres
        state.from_year = state.to_year = None
        state.asked, state.topics = 0, set()
        state.options, state.question, state.asked_again = None, None, False
        state.at_once = state.anything = False
        state.named, state.again = None, set()
        state.say_first(
            choose(("Sure, let's try something else.", "Something different, then."), "different")
        )
        return self._next(state).text

    def _switch_genre(self, message: str, text: str, state: State) -> None:
        """
        "What about horror movies?" after comedies: a genre asked for in place of the one
        before, which is dropped, rather than one that comes on top of it.
        """
        if _INSTEAD.search(text) is None:
            return
        preferences = self.reader.read(message)
        wanted = preferences.wanted
        if preferences.liked or not wanted or any(r.kind is not Kind.GENRE for r in wanted):
            return
        state.required -= {
            relation
            for relation in state.required
            if relation.kind is Kind.GENRE and relation not in wanted
        }

    def _is_feedback(self, text: str) -> bool:
        """Whether an answer is about the films shown beside a question, not the question."""
        if _SEEN_SHOWN.search(text) or _OLDER.search(text) or _NEWER.search(text):
            return True
        return bool(_ORDINAL.search(text) and (_SEEN.search(text) or _LIKE.search(text)))

    def _chosen(self, message: str, text: str, state: State) -> str | None:
        """
        "I'll watch Seven", "ok, I'll go with the second one": the film the user picked
        among those shown, wished a good evening. None when no film can be told.
        """
        choice = _CHOSEN.match(text)
        picked = _PICKED.match(text)
        if not state.shown or (choice is None and picked is None):
            return None
        position = _ORDINAL.search(text)
        if state.options and position is not None and position[1] in ("former", "latter"):
            # "I'll go with the former" answers the question between two options.
            return None
        # "I'll give the third one a try"
        rest = _A_TRY.sub("", text[choice.end() :]).strip() if choice is not None else ""
        preferences = self.reader.read(message)
        # "fun" in "the middle one sounds fun" is no wish for a comedy.
        if choice is not None and (preferences.wanted or _LIKE.search(rest)):
            # "I'll take something with Brad Pitt", "I'll watch something like Oldboy"
            # are wishes.
            return None
        if choice is not None and not rest and choice["verb"] not in _PICKS_ALONE:
            return None
        film = None
        if position is not None:
            index = _POSITIONS.get(position[1], -1)
            if -len(state.shown) <= index < len(state.shown):
                film = state.shown[index]
        named = self.recommender.resolve(preferences.films)
        if film is None and len(named) == 1:
            film = named[0]
        if film is None and len(state.shown) == 1 and rest in _THAT_ONE:
            film = state.shown[0]
        if film is None:
            if rest not in _THAT_ONE:
                return None
            # "I'll watch it" after three films: which one is left to the user.
            return choose(
                (
                    "Enjoy the movie! Ask me anytime if you want more recommendations.",
                    "Have a good time watching! I'm here if you want more ideas.",
                ),
                "recommendation-end",
            )
        state.seen.add(film)
        name = self.phrasing.film(film)
        return choose(
            (
                f"Good choice! Enjoy {name}. I'm here if you want more ideas later.",
                f"{name} it is, enjoy the movie! Just ask if you want more recommendations.",
            ),
            "recommendation-chosen",
        )

    def _close(self, state: State, text: str) -> Reply:
        """
        End the dialogue with ``text``. The state stays for the room, so that a later
        request does not propose the films seen or recommended again.
        """
        state.closed = True
        state.options = None
        return Reply(text, state)

    def _asks_a_fact(self, message: str, text: str) -> bool:
        """
        "Is Jaws also directed by Steven Spielberg?", "Is Oldboy a thriller?": a yes-no
        question on a fact of one film, which the factual handler checks.
        """
        if _YES_NO_QUESTION.match(text) is None:
            return False
        preferences = self.reader.read(message)
        return len(preferences.films) == 1 and bool(preferences.wanted or _FACT.search(text))

    def _fit_of_a_named_film(self, message: str, text: str, state: State) -> str | None:
        """
        "Is Head-On similar?": what a film the user asks about shares with the films they
        liked or with what they asked for.
        """
        if not (state.liked or state.required) or _ASKS_ABOUT_A_FILM.match(text) is None:
            return None
        if not re.search(
            r"\b(?:similar|alike|fit|fits|good|option|too|also|instead|about)\b", text
        ):
            return None
        named = self.recommender.resolve(self.reader.read(message).films)
        if len(named) != 1:
            return None
        film = named[0]
        liked = len(state.liked)
        wanted = state.required | {
            item.relation
            for item in self.recommender.shared(state.liked)
            if item.count == liked and item.relation not in state.ignored
        }
        having = self.recommender.relations.of(film)
        reasons = [
            relation
            for relation in sorted(wanted, key=lambda r: (r.kind not in PERSON_KINDS, str(r.value)))
            if relation in having and self._nameable(relation)
        ]
        name = self.phrasing.film(film)
        clauses = self._reason_clauses(reasons, 1, state)
        if not clauses:
            return (
                f"{name} has little in common with what you asked for, as far as my data "
                "shows. Would you like something different?"
            )
        state.shown = [film]
        state.recommended.add(film)
        state.reasons[film] = tuple(reasons)
        return f"Yes, {name} fits: it {', and '.join(clauses)}. Would you like more like it?"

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

    def understands(self, message: str, state: State, attending: bool = True) -> bool:
        """
        Whether a message reads as an answer in this dialogue: a choice, a preference or
        feedback. The guardrail model may then be skipped (Router).
        """
        if not attending:
            return self.takes_up(message)
        text = " ".join(normalize(message).split())
        words = set(text.split())
        if state.shown and (_CHOSEN.match(text) or _PICKED.match(text)):
            return True
        if state.options is not None and (
            self._choose(state.options, text) is not None
            or words & _NEUTRAL
            or _MORE_OF.search(text)
            or (state.options and _LEFT_TO_THE_BOT.match(text))
        ):
            return True
        if state.shown and (_THANKS.match(text) or _SEEN_SHOWN.search(text) or _MORE.search(text)):
            return True
        if state.reasons and self._asks_why(message, text, state):
            return True
        if state.options is not None and (_WHY.search(text) or _UNCLEAR.match(text)):
            return True
        if (
            (state.options is not None or state.shown)
            and words
            and (words <= _YES | _NO | _AGREEMENT_WORDS | {"thanks", "thank"})
        ):
            # "yes", "no", "yes, he is good!"
            return True
        return bool(self.reader.read(message))

    def takes(self, message: str, state: State, attending: bool = True) -> bool:
        """
        Whether a short word of agreement or refusal is an answer here: "yes" to a
        question that waits, or to the films just shown, and "ok cool" or "sure, why
        not" to a question. Only right after a reply of the dialogue: after another
        answer, "yes" or "no thanks" is small talk.
        """
        text = " ".join(normalize(message).split())
        words = set(text.split())
        if not attending or not words or not (state.options or state.shown):
            return False
        if state.options and _LEFT_TO_THE_BOT.match(text):
            return True
        return bool(words & (_YES | _NO)) and words <= _YES | _NO | _AGREEMENT_WORDS

    def _answer_question(self, message: str, text: str, state: State) -> Reply | None:
        if _WHY.search(text):
            # "Why?" to the question: what the answer is for.
            films = "the films in my data"
            if state.liked or state.required:
                count = len(self.recommender.fitting(state.request()))
                fitting = "film that fits" if count == 1 else "films that fit"
                films = f"the {_number(count)} {fitting} so far"
            return Reply(
                f"So that I can pick the right ones among {films}. You can also say "
                "'either' and I'll pick the best-rated ones.",
                state,
            )
        if _UNCLEAR.match(text) and state.question:
            return Reply(
                f"Sorry, let me ask again. {state.question} You can also say 'either' and "
                "I'll pick.",
                state,
            )
        if self.is_question(message):
            return None
        option = self._choose(state.options, text)
        preferences = self.reader.read(message)
        if (
            option is None
            and not (preferences.liked or preferences.wanted)
            and _DIFFERENT.search(text)
        ):
            # "I've seen those too. Can you recommend something different?" to "Would
            # you like other films with Rock Hudson?": the offer is the different thing.
            option = next((choice for choice in state.options or () if choice.offered), None)
        neutral = bool(
            set(text.split()) & _NEUTRAL
            or _MORE_OF.search(text)
            # Only to a question with answers to choose from: "I don't know" to "Could
            # you name a movie you enjoyed?" gets the question again.
            or (option is None and state.options and _LEFT_TO_THE_BOT.match(text))
        )
        more = bool(state.shown and (_MORE.search(text) or _GO_ON.search(text)))
        words = set(text.split())
        if option is None and not preferences and words & _NO and words <= _NO | _AGREEMENT_WORDS:
            # "no" to "Any kind in particular?": none in particular.
            neutral = True
        if option is None and not preferences and not neutral and not more:
            if state.question and words & _YES and words <= _YES | _AGREEMENT_WORDS:
                return Reply(f"Sure, but which one? {state.question}", state)
            if not state.asked_again:
                state.asked_again = True
                if not state.options:
                    return Reply(
                        "No problem! Just name a movie you liked, or a genre like comedy "
                        "or horror, and I'll take it from there.",
                        state,
                        understood=False,
                    )
                return Reply(
                    "Sorry, I didn't quite get that. Could you tell me which you prefer? "
                    "You can also say 'either' and I'll pick.",
                    state,
                    understood=False,
                )
        beside = list(state.shown)
        again: set[URIRef] = set()
        if preferences and option is None:
            # "I would prefer drama movies": the films shown beside the question were a
            # first idea, and the ones that fit the preference may be named again.
            again = set(beside)
        elif option is not None and not option.required <= state.required:
            # So may the ones that fit the answer chosen, but not the films of a person
            # the answer turns down ("other action films").
            again = {
                film for film in beside if not self.recommender.relations.of(film) & option.dropped
            }
        if option is not None and beside and option.required <= state.required:
            # "more of his films" when the reply beside the question showed them all.
            state.required -= option.dropped
            if not preferences and not self.recommender.recommend(state.request(), 1):
                state.options = None
                state.asked_again = False
                group = self.phrasing.group(sorted(option.required))
                them = "it" if len(beside) == 1 else "them"
                return Reply(
                    f"I'm afraid that's all I have of the {group}: "
                    f"{self.phrasing.films(beside)}. Have you seen {them}, or would you like "
                    "something different?",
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
        if again and not self.recommender.recommend(state.request(), 1):
            # Only when nothing else fits: the same films twice in a row read as if the
            # answer had not been heard, unless the reply says that it names them again.
            state.recommended -= again
            state.again = again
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
        fitting = len(self.recommender.fitting(state.request()))
        narrow = state.asked == 0 or (state.asked < MAX_QUESTIONS and fitting > MANY_FILMS)
        if not state.liked and self._person_asked_for(state) is not None:
            # The few films of a person are all listed at once: nothing to narrow down.
            narrow = narrow and fitting > ALL_AT_ONCE
        if question is None and not state.at_once and narrow:
            question = self._second_question(state)
        if question is not None:
            text, state.options = question
            state.asked += 1
            state.question = text
            # The films that fit so far are recommended beside the question: a user who
            # does not answer it has something to go on, and the answer narrows them down.
            return Reply(self._recommend(state, question=text), state)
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
                # Herzog of three genres): his other films are recommended at once, and
                # their list names him ("You might enjoy Werner Herzog's other films").
                state.required.add(person)
                state.at_once = True
                if not self.recommender.recommend(state.request(), 1):
                    state.say_first(statement)
                return None
            first = replace(first, agreed=True)
            second = Option(
                frozenset().union(*(self._relation_words(r) for r in kind_of_film))
                | {"other", "others", "different"},
                required=frozenset(kind_of_film),
                ignored=frozenset({person}),
                dropped=frozenset({person}),
            )
            # The films of the person are recommended beside the question, in a list
            # that names the person, so the question refers to them by a pronoun ("more
            # of his films"). The second answer drops the person again. Without films to
            # show, what the liked films share is said first, and the question names it.
            state.required.add(person)
            person_films = self.phrasing.more_of(person).removeprefix("more ")
            if not self.recommender.recommend(state.request(), 1):
                state.say_first(statement)
                person_films = self.phrasing.group([person])
            other_films = self.phrasing.group(kind_of_film)
            text = choose(
                (
                    f"Would you like more {person_films}, or other {other_films}?",
                    f"Should I look for more {person_films}, or other {other_films}?",
                    f"Are you in the mood for more {person_films}, or other {other_films}?",
                ),
                "recommendation-shared",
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
            agreed=True,
            required=frozenset(descriptive),
            ignored=frozenset(partial),
        )
        second = Option(
            self._relation_words(extra) | {"too", "also"},
            required=frozenset([*descriptive, extra]),
        )
        state.say_first(statement)
        text = (
            f"Should I stick to {self.phrasing.group(descriptive)}, or look for "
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
                    f"Any kind in particular, like {names}?",
                    f"Do you have a favorite style, like {names}?",
                    f"Is there a kind you prefer, like {names}?",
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
        text = choose(
            (
                "Any period you prefer, like recent films or older classics?",
                "Do you prefer recent films or older classics?",
            ),
            "recommendation-period",
        )
        options = (
            Option(
                frozenset({"recent", "new", "newer", "latest", "modern"}), from_year=RECENT_FROM
            ),
            Option(frozenset({"old", "older", "classic", "classics"}), to_year=OLD_UNTIL),
        )
        return text, options

    def _recommend(self, state: State, question: str | None = None) -> str:
        """The recommendations, ending in ``question`` when one is asked beside them."""
        # The intro is kept while the recommendations are worded, so that they do not
        # repeat what it already says about the liked films.
        text = self._recommendations(state, question)
        intro, state.intro = state.intro, None
        return f"{intro} {text}" if intro else text

    def _person_asked_for(self, state: State) -> Relation | None:
        return next((r for r in sorted(state.required) if r.kind in PERSON_KINDS), None)

    def _propose_person(self, state: State) -> str | None:
        """
        When the films of the person asked for have run out, offer the actor most of
        them share: "But four of them star Helena Bonham Carter. Would you like other
        films with Helena Bonham Carter?". Asked once; None when no actor of several of
        these films has other films that fit.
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
                    offered=True,
                ),
                Option(_NO),
            )
            state.question = f"Would you like other films with {name}?"
            return (
                f"That's all I have of the {self.phrasing.group([person])}, I'm afraid. "
                f"But {_number(count)} of them star {name}. {state.question}"
            )
        return None

    def _propose_shared_person(self, state: State, films: list[URIRef]) -> str | None:
        """
        When the user has seen all the films of a list that was not asked for by a person
        ("Recommend me a horror movie"), offer an actor or a director several of them
        share: "Two of those star Dick Miller. Would you like other films with Dick
        Miller?". Asked once.
        """
        if len(films) < 2 or "person" in state.topics or self._person_asked_for(state):
            return None
        counts = Counter(
            relation
            for film in films
            for relation in self.recommender.relations.of(film)
            if relation.kind in (Kind.CAST, Kind.DIRECTOR)
        )
        request = state.request()
        for person, count in sorted(
            counts.items(), key=lambda item: (-item[1], str(item[0].value))
        ):
            if count < 2:
                break
            if self.phrasing.labels.label(person.value) is None:
                continue
            wider = Request(
                required=frozenset(state.required | {person}),
                excluded=request.excluded,
                seen=request.seen,
                from_year=request.from_year,
                to_year=request.to_year,
            )
            if not self.recommender.fitting(wider):
                continue
            name = self.phrasing.name(person.value)
            subject = (
                self.phrasing.subject(count)
                if count == len(films)
                else f"{_number(count).capitalize()} of those"
            )
            state.topics.add("person")
            state.asked = MAX_QUESTIONS
            state.shown = []
            state.options = (
                Option(
                    _YES | _PRONOUNS | _words_of(name),
                    required=frozenset({person}),
                    offered=True,
                ),
                Option(_NO),
            )
            state.question = f"Would you like other {self.phrasing.group([person])}?"
            return f"{subject} {self.phrasing.statement([person], count)}. {state.question}"
        return None

    def _recommendations(self, state: State, question: str | None = None) -> str:
        count = RECOMMENDATIONS
        if not state.liked and self._person_asked_for(state) is not None:
            fitting = len(self.recommender.fitting(state.request()))
            if RECOMMENDATIONS < fitting <= ALL_AT_ONCE:
                count = fitting
        recommendations = self.recommender.recommend(state.request(), count)
        if not recommendations and question is not None:
            state.shown = []
            return question
        if not recommendations:
            proposal = self._propose_person(state)
            if proposal is not None:
                return proposal
            state.shown = []
            return choose(
                (
                    "I couldn't find another movie in my data that fits all of that. Could you "
                    "leave out one of your wishes, say the period or the genre?",
                    "Nothing else in my data fits all of that, I'm afraid. Would you drop one "
                    "of your wishes, like the period or the genre?",
                ),
                "recommendation-none",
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
        # The list is named by its genres and one relation, or not at all after "Both
        # are science fiction films from the 2010s." ("Here are three more"); the other
        # relations follow in a sentence of their own rather than as a chain of phrases.
        head, rest, said = self.phrasing.split(
            _describing(common), state.intro or "", len(state.liked)
        )
        group = self.phrasing.group(head)
        person = self._person_of_the_liked(state, common)
        again, state.again = state.again, set()
        named, state.named = state.named, group if common else None
        if again and set(films) <= again:
            # "I would prefer drama movies" after a list with two dramas: the reply says
            # that it names them again.
            kind = [relation for relation in _describing(common) if relation.kind in _DESCRIPTIVE]
            what = self.phrasing.statement(kind, len(films)) if kind else "fit"
            text = f"Of the ones I just named, {listing} {what}."
            rest = []
        elif person is not None and named is None:
            # The films the user named share a person: the list names that person once,
            # as the reason for the recommendations, and the question refers to them.
            others = self.phrasing.other_films_of(person)
            text = choose(
                (
                    f"You might enjoy {others}: {listing}.",
                    f"I'd go for {others}: {listing}.",
                    f"{others[0].upper()}{others[1:]} are worth a look: {listing}.",
                ),
                "recommendation-person",
            )
            # Films of one person: what else they share goes without saying.
            rest = []
        elif common and len(films) == 1:
            text = (
                f"I'd suggest one more: {listing}."
                if said or named == group
                else f"Of the {group}, I'd suggest {listing}."
            )
        elif common and (said or named == group):
            # The kind of film is known from what came before: it is not named again.
            text = choose(
                (
                    f"Here are {number} more: {listing}.",
                    f"Here are {number} more you might enjoy: {listing}.",
                    f"You might like these {number} as well: {listing}.",
                ),
                "recommendation-more",
            )
            rest = [] if named == group else rest
        elif common:
            text = choose(
                (
                    f"You might like these {group}: {listing}.",
                    f"Here are some {group} you might enjoy: {listing}.",
                    f"Here are {number} {group}: {listing}.",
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
                text = choose(
                    (
                        f"Here are {number} of the best-rated films in my data: {listing}.",
                        f"These are among the best-rated films in my data: {listing}.",
                    ),
                    "recommendation-best",
                )
            else:
                text = f"Here are {number} films you might like: {'; '.join(described)}."
        if common and rest:
            text = f"{text} {self.phrasing.addition(rest, len(films), bool(head))}"
        link = self._link_to_liked(state, recommendations, common)
        if link is not None and person is None:
            text = f"{text} {link}"
        follow_up = choose(
            (
                "Have you seen any of them?",
                "Would you like more like these, or something different?",
                "Let me know if you've seen any of them, or if you'd like something different.",
            ),
            "recommendation-follow-up",
        )
        if len(films) == 1:
            follow_up = "Have you seen it, or would you like something different?"
        return f"{text} {question or follow_up}"

    def _person_of_the_liked(self, state: State, common: list[Relation]) -> Relation | None:
        """The person all the liked films share who is also in all the films recommended."""
        if not state.liked:
            return None
        shared = {
            item.relation
            for item in self.recommender.shared(state.liked)
            if item.count == len(state.liked)
        }
        return next(
            (
                relation
                for relation in common
                if relation.kind in PERSON_KINDS and relation in shared
            ),
            None,
        )

    def _link_to_liked(self, state: State, recommendations, common: list[Relation]) -> str | None:
        """
        What ties the recommendations to the films the user named, when the list is not
        already described by it: "Like the films you named, two of them were directed by
        Wong Kar-wai." after "I would prefer drama movies".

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
            statement = self.phrasing.statement([relation], having)
            return choose(
                (
                    f"Like {films}, {subject[0].lower()}{subject[1:]} {statement}.",
                    f"{subject} {statement}, just like {films}.",
                ),
                "recommendation-link",
            )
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
                f" Users in my rating data give it {rating.average:.1f} out of 5 "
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
            "Of all the films that fit, these have the most in common with "
            f"{self._liked_names(state)}."
            if state.liked
            else "Of all the films that fit, these are the best rated in my rating data."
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
        words = set(text.split())
        if (
            not changed
            and shown
            and ((words & _YES and words <= _YES | _AGREEMENT_WORDS) or _GO_ON.search(text))
        ):
            # "yes, he is good!" with no question waiting: more of the same.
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
        if words & _YES and words <= _YES | _AGREEMENT_WORDS:
            # A plain "yes" to "more films of this director, or other ...?"
            agreed = next((option for option in options if option.agreed), None)
            if agreed is not None:
                return agreed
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
    words = "one two three four five six seven eight nine ten".split()
    return words[count - 1] if 1 <= count <= len(words) else str(count)
