"""What each chatroom said so far, for follow-up questions and multi-turn dialogues."""

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from rdflib import URIRef

# Turns kept per room: enough for a recommendation dialogue, few enough to stay cheap.
MAX_TURNS = 20
# A room silent for this long starts afresh: its conversation is forgotten.
IDLE_SECONDS = 2 * 60 * 60


@dataclass(frozen=True)
class Turn:
    """
    One message and the reply to it.

    ``films`` and ``people`` are what the reply was about, most relevant first: the
    entity asked about, then the answers. "Who directed Jaws?" has the film Jaws and the
    person Steven Spielberg, so that "When was it released?" and "Where was he born?"
    can follow. ``asked`` is the question the RAG documents answered, with the passage
    cited, so that "And for SMEs?" can follow; None for any other turn.
    ``recommendation`` tells whether the recommendation dialogue gave the reply.
    """

    message: str
    reply: str
    films: tuple[URIRef, ...] = ()
    people: tuple[URIRef, ...] = ()
    asked: Any = None
    recommendation: bool = False


@dataclass
class Conversation:
    """
    The recent turns of one chatroom.

    ``recommendation`` is the state of the room's recommendation dialogue, such as the
    preferences collected so far and the question asked last; None until the room asks
    for recommendations. It belongs to the recommender and stays for the whole room: a
    new request replaces what was asked for, not the films the room has seen or been
    recommended.
    """

    turns: deque[Turn] = field(default_factory=lambda: deque(maxlen=MAX_TURNS))
    recommendation: Any = None
    last_active: float = field(default_factory=time.monotonic)

    def remember(self, turn: Turn) -> None:
        self.turns.append(turn)
        self.last_active = time.monotonic()

    @property
    def last_reply(self) -> str | None:
        return self.turns[-1].reply if self.turns else None

    @property
    def last_was_recommendation(self) -> bool:
        """Whether the recommendation dialogue gave the latest reply."""
        return bool(self.turns) and self.turns[-1].recommendation

    @property
    def last_asked(self) -> Any:
        """The question the documents answered in the turn before, if they did."""
        return self.turns[-1].asked if self.turns else None

    @property
    def last_film(self) -> URIRef | None:
        """The film the latest turn about a film was about."""
        return next((turn.films[0] for turn in reversed(self.turns) if turn.films), None)

    @property
    def last_person(self) -> URIRef | None:
        """The person the latest turn about a person was about."""
        return next((turn.people[0] for turn in reversed(self.turns) if turn.people), None)


class ConversationStore:
    """
    One conversation per chatroom, each used by one message at a time.

    Messages are answered in a thread pool, so two messages of the same room may be
    processed at once; the lock of the room makes the second wait until the first has
    been answered and remembered. Conversations idle for ``idle_seconds`` are
    forgotten, so that memory stays bounded over a long evaluation.
    """

    def __init__(self, idle_seconds: float = IDLE_SECONDS) -> None:
        self.idle_seconds = idle_seconds
        self._conversations: dict[str, Conversation] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    @contextmanager
    def open(self, room_id: str) -> Iterator[Conversation]:
        """The conversation of ``room_id``, held for this message only."""
        with self._lock:
            self._forget_idle_rooms(time.monotonic())
            room_lock = self._locks.setdefault(room_id, threading.Lock())
        with room_lock:
            with self._lock:
                conversation = self._conversations.setdefault(room_id, Conversation())
            yield conversation

    def __len__(self) -> int:
        return len(self._conversations)

    def _forget_idle_rooms(self, now: float) -> None:
        # The locks are kept: a few bytes per room, and a room that comes back must get
        # the lock that a message still waiting on it holds.
        for room_id, conversation in list(self._conversations.items()):
            if now - conversation.last_active > self.idle_seconds and not (
                self._locks[room_id].locked()
            ):
                del self._conversations[room_id]
