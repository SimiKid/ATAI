"""Choice between the fixed phrasings of a reply, and example questions to suggest."""

import itertools
import threading

# Questions the graph answers, suggested in greetings and after refusals.
EXAMPLE_QUESTIONS = (
    "Who directed 'Arrival'?",
    "Who starred in 'The Handmaiden'?",
    "When did 'Interstellar' come out?",
    "What is the genre of 'Parasite'?",
    "Who composed the music for 'Jaws'?",
    "Which awards did 'There Will Be Blood' receive?",
)

_lock = threading.Lock()
_turns: dict[str, itertools.count] = {}


def choose(options: tuple[str, ...], key: str) -> str:
    """
    Pick one of ``options``, the next one each time a reply of kind ``key`` is given.

    In a human test, the same refusal or greeting coming back word for word made the
    bot sound repetitive. Each kind of reply therefore cycles through its phrasings,
    so two replies of the same kind in a row never read the same. The counters are
    shared by all chatrooms and safe to use from several threads.
    """
    with _lock:
        turn = next(_turns.setdefault(key, itertools.count()))
    return options[turn % len(options)]


def example_question() -> str:
    """The next example question to suggest."""
    return choose(EXAMPLE_QUESTIONS, "example")
