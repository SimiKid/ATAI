"""
Replay chatroom conversations and check each reply against what the turn expects.

    python scripts/evaluate_conversations.py
    python scripts/evaluate_conversations.py --models --verbose
    python scripts/evaluate_conversations.py --room "small talk" --markdown results.md

The final evaluation is a conversation with people, not a list of single questions:
small talk comes before a question, a question on the AI Act comes in the middle of a
recommendation dialogue, and short answers ("ok cool", "and something different?") only
make sense after the reply before them. Each room of tests/fixtures/conversations/
rooms.jsonl is replayed in one conversation, with the tags of the final evaluation, and
each turn is checked (tests/fixtures/conversations/README.md describes the checks).

Without --models the bot answers as in its first seconds after a start: guardrail rules,
fixed sentences and passages found by their words. With --models it loads the language
model, the retrieval models and the chat model of the machine's profile, as the bot does.
"""

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import URIRef

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent.conversation import Conversation  # noqa: E402
from atai_agent.kg.labels import normalize  # noqa: E402
from atai_agent.recommend.films import Kind, Relation  # noqa: E402
from atai_agent.router import FINAL_TAGS, Router  # noqa: E402

DEFAULT_SET = ROOT / "tests" / "fixtures" / "conversations" / "rooms.jsonl"
_TAG = re.compile(r"^\[([A-Z.]+)\] ")
# Phrases that end a reply with an example question. Only the replies that explain what
# the bot can do may have one; a turn says so with "example": true.
EXAMPLE_LEADS = ("you could ask", "for example, ask me", "try: ", "such as: ", "for example: ")
# The keys a turn may have, so that a typo in the set fails instead of checking nothing.
TURN_KEYS = frozenset(
    {
        "say",
        "tag",
        "has",
        "lacks",
        "once",
        "fresh",
        "films_all",
        "films_none",
        "example",
        "models_only",
    }
)


@dataclass
class Turn:
    """One message of a room, the reply to it and what failed."""

    message: str
    reply: str = ""
    seconds: float = 0.0
    failures: list[str] = field(default_factory=list)


@dataclass
class Room:
    name: str
    source: str
    turns: list[Turn] = field(default_factory=list)

    @property
    def failures(self) -> int:
        return sum(1 for turn in self.turns if turn.failures)


class Checker:
    """Replays the rooms through one router and checks every reply."""

    def __init__(self, router: Router, models: bool) -> None:
        dialogue = router.recommender.dialogue
        if dialogue is None:
            raise SystemExit("The recommender could not be built: are the rating files there?")
        self.router = router
        self.models = models
        self.relations = dialogue.recommender.relations
        self.labels = router.factual.labels

    def run(self, entry: dict) -> Room:
        room = Room(entry["name"], entry.get("source", ""))
        conversation = Conversation()
        for expected in entry["turns"]:
            unknown = set(expected) - TURN_KEYS
            if unknown:
                raise SystemExit(f"{room.name}: unknown keys {sorted(unknown)}")
            recommended_before = self._recommended(conversation)
            turn = Turn(expected["say"])
            started = time.perf_counter()
            turn.reply = self.router.answer(turn.message, conversation)
            turn.seconds = time.perf_counter() - started
            shown = self._shown_now(conversation, turn.reply)
            if self.models or not expected.get("models_only"):
                turn.failures = self._check(expected, turn.reply, shown, recommended_before)
            room.turns.append(turn)
        return room

    def _check(
        self, expected: dict, reply: str, shown: list[URIRef], before: set[URIRef]
    ) -> list[str]:
        failures = []
        found = _TAG.match(reply)
        tag = found[1] if found else ""
        if "tag" in expected and tag != expected["tag"]:
            failures.append(f"tag {tag or 'none'}, expected {expected['tag'] or 'none'}")
        text = reply.lower()
        failures += [f"lacks '{w}'" for w in expected.get("has", []) if w.lower() not in text]
        failures += [f"has '{w}'" for w in expected.get("lacks", []) if w.lower() in text]
        failures += [
            f"says '{words}' {text.count(words.lower())} times"
            for words in expected.get("once", [])
            if text.count(words.lower()) > 1
        ]
        if not expected.get("example"):
            failures += [f"ends with an example ('{w}')" for w in EXAMPLE_LEADS if w in text]
        if expected.get("fresh"):
            again = [self._title(film) for film in shown if film in before]
            if again:
                failures.append(f"recommends again: {', '.join(again)}")
        for condition in expected.get("films_all", []):
            if not shown:
                failures.append("recommends no film")
            missing = [self._title(film) for film in shown if not self._holds(film, condition)]
            if missing:
                failures.append(f"not {condition['name']}: {', '.join(missing)}")
        for condition in expected.get("films_none", []):
            having = [self._title(film) for film in shown if self._holds(film, condition)]
            if having:
                failures.append(f"{condition['name']}: {', '.join(having)}")
        return failures

    def _recommended(self, conversation: Conversation) -> set[URIRef]:
        state = conversation.recommendation
        return set(state.recommended) if state is not None else set()

    def _shown_now(self, conversation: Conversation, reply: str) -> list[URIRef]:
        """The films the reply recommends: those shown by the dialogue that it names."""
        state = conversation.recommendation
        if state is None:
            return []
        return [film for film in state.shown if self._title(film) in reply]

    def _title(self, film: URIRef) -> str:
        return self.labels.label(film) or str(film).rsplit("/", 1)[-1]

    def _holds(self, film: URIRef, condition: dict) -> bool:
        values = self.labels.entities(normalize(condition["name"]))
        relations = self.relations.of(film)
        return any(Relation(Kind(condition["kind"]), value) in relations for value in values)


def build_router(models: bool) -> Router:
    router = Router(tag_style=FINAL_TAGS)
    if not models:
        return router
    from atai_agent.llm.loader import load_language_model
    from atai_agent.rag.loader import load_rag_models

    model = load_language_model()
    if model is None:
        raise SystemExit("The language model could not be loaded.")
    router.use_language_model(model)
    if router.rag is not None:
        load_rag_models(router.rag, share_chat_model=router.use_small_talk_model).join()
    return router


def report(rooms: list[Room], verbose: bool) -> list[str]:
    lines = []
    for room in rooms:
        if not verbose and not room.failures:
            continue
        lines.append(f"\n## {room.name} ({room.source})")
        for turn in room.turns:
            if not verbose and not turn.failures:
                continue
            mark = "FAIL" if turn.failures else "ok"
            lines.append(f"U: {turn.message}")
            lines.append(f"B: {turn.reply}")
            lines.append(
                f"   {mark} ({turn.seconds:.2f}s){': ' if turn.failures else ''}"
                f"{'; '.join(turn.failures)}"
            )
    turns = [turn for room in rooms for turn in room.turns]
    failed = sum(1 for turn in turns if turn.failures)
    lines.append("")
    lines.append(f"- rooms: {sum(1 for room in rooms if not room.failures)} of {len(rooms)} pass")
    lines.append(f"- turns: {len(turns) - failed} of {len(turns)} pass")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, help="JSON Lines file of rooms")
    parser.add_argument("--models", action="store_true", help="load the models, as the bot does")
    parser.add_argument("--room", help="only the rooms whose name contains this text")
    parser.add_argument("--verbose", action="store_true", help="print every turn")
    parser.add_argument("--markdown", type=Path, help="also write the results to this file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    entries = [
        json.loads(line)
        for line in args.set.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.room:
        entries = [entry for entry in entries if args.room.lower() in entry["name"].lower()]
    checker = Checker(build_router(args.models), args.models)
    lines = report([checker.run(entry) for entry in entries], args.verbose)
    print("\n".join(lines))
    if args.markdown:
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
