"""
Reads an answer of the recommendation dialogue that its rules do not understand.

The rules of dialogue.py know many ways to say "more", "I've seen them" or "the second
one", but people find others: "honestly none of those appeal to me", "that's enough for
today", "I'll give the last one a try". Right after a reply of the dialogue, such an
answer is shown to the language model with that reply, and the model names the act it
performs from a fixed list. Each act stands for a sentence the rules do understand, and
the dialogue reads that sentence instead: the model only picks a label, so it cannot
bring a film, a name or a fact into the reply. OTHER, an answer it cannot read, or a
missing or busy model leave the message to the rest of the router.
"""

import logging
import re
import threading
import time

from atai_agent.llm import ChatMessage, LanguageModel, LanguageModelError

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 4
# The reply of the bot is cut to this length in the prompt: its films and question are
# at the start, and a short prompt keeps the answer fast.
MAX_REPLY_CHARS = 320

# What the dialogue reads in place of each act.
ACTS = {
    "MORE": "more like these",
    "DIFFERENT": "something different",
    "SEEN": "I have seen all of them",
    "PICK 1": "I'll watch the first one",
    "PICK 2": "I'll watch the second one",
    "PICK 3": "I'll watch the third one",
    "DONE": "thanks, that's all",
    "EITHER": "either",
}

SYSTEM_PROMPT = """\
You read the answer of a user to a movie recommendation chatbot, with the chatbot's \
last message. Reply with one label only:
MORE: the user wants other films of the same kind, or does not like the ones shown.
DIFFERENT: the user wants a different kind of film.
SEEN: the user has already seen the films shown.
PICK 1, PICK 2 or PICK 3: the user chooses the first, second or third film to watch.
DONE: the user wants to stop for now.
EITHER: the user leaves the choice to the chatbot.
OTHER: anything else, such as a question, small talk or a new request."""

_SHOWN = (
    "Here are three horror films: Alien (1979), The Thing (1982) and Jaws (1975). "
    "Have you seen any of them, or would you like something different?"
)
_ASKED = (
    "Here are three comedy films: Big (1988), Airplane! (1980) and Tootsie (1982). "
    "Any kind in particular, like romantic comedy or parody?"
)
FEW_SHOT = (
    (_SHOWN, "honestly none of those appeal to me", "MORE"),
    (_SHOWN, "I'm good for now, thanks", "DONE"),
    (_SHOWN, "I'll give the last one a try", "PICK 3"),
    (_SHOWN, "not in the mood for scary stuff anymore", "DIFFERENT"),
    (_SHOWN, "know all of them already", "SEEN"),
    (_SHOWN, "who is the director of the second one", "OTHER"),
    (_ASKED, "whatever works for you", "EITHER"),
    (_ASKED, "sure go ahead", "EITHER"),
    (_ASKED, "the middle one sounds fun", "PICK 2"),
    (_ASKED, "that's enough for today", "DONE"),
    (_ASKED, "these don't sound great", "MORE"),
    (_ASKED, "i had pizza for dinner", "OTHER"),
)
_LABEL = re.compile(r"^\s*(MORE|DIFFERENT|SEEN|PICK [123]|DONE|EITHER|OTHER)\b")
_TAGS = re.compile(r"^(?:\[[^\]]+\]\s*)+")


class DialogueActReader:
    def __init__(self, model: LanguageModel) -> None:
        self.model = model
        # The last answer read, so that the router and the dialogue handler do not ask
        # the model twice about the same message.
        self._last: tuple[tuple[str, str], str | None] | None = None
        self._lock = threading.Lock()

    def read(self, message: str, last_reply: str) -> str | None:
        """The sentence of the rules that ``message`` stands for after ``last_reply``, or None."""
        key = (message, last_reply)
        with self._lock:
            if self._last is not None and self._last[0] == key:
                return self._last[1]
        started = time.perf_counter()
        try:
            reply = self.model.generate(build_prompt(message, last_reply), MAX_NEW_TOKENS)
        except LanguageModelError as error:
            logger.info("Dialogue answer not read by the model: %s", error)
            return None
        found = _LABEL.match(reply)
        act = found[1] if found is not None else None
        sentence = ACTS.get(act) if act is not None else None
        logger.info(
            "Dialogue answer %r read by the model as %s in %.2fs",
            message,
            act or f"nothing ({reply!r})",
            time.perf_counter() - started,
        )
        with self._lock:
            self._last = (key, sentence)
        return sentence

    def warm_up(self) -> None:
        """Read one answer, so that the model's cache of the instructions is ready."""
        self.read("sounds good", _SHOWN)
        self._last = None


def build_prompt(message: str, last_reply: str) -> list[ChatMessage]:
    """Instructions, the examples as earlier turns, then the answer to read."""
    messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shown, answer, label in FEW_SHOT:
        messages.append({"role": "user", "content": _task(answer, shown)})
        messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": _task(message, last_reply)})
    return messages


def _task(message: str, last_reply: str) -> str:
    reply = _TAGS.sub("", last_reply).strip()
    if len(reply) > MAX_REPLY_CHARS:
        reply = reply[:MAX_REPLY_CHARS].rsplit(" ", 1)[0] + " ..."
    return f"Chatbot: {reply}\nUser: {message}"
