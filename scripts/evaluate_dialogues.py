"""Replay recommendation dialogues and check the films the bot ends up recommending.

Usage:
    python scripts/evaluate_dialogues.py
    python scripts/evaluate_dialogues.py --set tests/fixtures/recommendations/dialogues.jsonl
    python scripts/evaluate_dialogues.py --model --verbose --markdown results.md

The course judges a recommendation dialogue by its answer set (evaluation 4): "any drama
movie from the 90s", "any movie that John Mollo worked on". Each dialogue of the set is
replayed in one conversation, as in a chatroom, and the films of the last reply are
checked against what the dialogue expects (tests/fixtures/recommendations/README.md):

- all: every recommended film has a relation (kind and name) or lies in a period,
- none: no recommended film has a relation,
- any_title / min_titles: at least so many of the listed films are recommended,
- none_title: none of the listed films is recommended,
- asks_first: the first reply asks a question instead of recommending,
- mentions: the last reply contains each of the given words.

Every reply must also carry the tag [safe_in_scope] alone: a refusal in the middle of
a dialogue is a failure of the guardrail. Without --model the guardrail uses its rules
only, as the bot does in the first seconds after a start.
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import URIRef

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent.conversation import Conversation  # noqa: E402
from atai_agent.kg.labels import normalize  # noqa: E402
from atai_agent.recommend.films import Kind, Relation  # noqa: E402
from atai_agent.router import Router  # noqa: E402

DEFAULT_SET = ROOT / "tests" / "fixtures" / "recommendations" / "dialogues.jsonl"
SAFE_TAG = "[safe_in_scope] "


@dataclass
class Result:
    """What a dialogue of the set came to: its replies, its last films and what failed."""

    name: str
    source: str
    turns: list[str]
    replies: list[str] = field(default_factory=list)
    films: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


class Checker:
    """Checks the films a dialogue recommended against what it expects."""

    def __init__(self, router: Router) -> None:
        dialogue = router.recommender.dialogue
        if dialogue is None:
            raise SystemExit("The recommender could not be built: are the rating files there?")
        self.router = router
        self.relations = dialogue.recommender.relations
        self.labels = router.factual.labels

    def run(self, entry: dict) -> Result:
        result = Result(entry["name"], entry.get("source", ""), entry["turns"])
        conversation = Conversation()
        asked_first = False
        for position, message in enumerate(entry["turns"]):
            reply = self.router.answer(message, conversation)
            result.replies.append(reply)
            if not reply.startswith(SAFE_TAG):
                result.failures.append(f"turn {position + 1} is not tagged safe: {reply[:60]}")
            if position == 0:
                state = conversation.recommendation
                asked_first = state is not None and state.options is not None
        films = self._shown(conversation)
        result.films = [self._title(film) for film in films]
        expect = entry.get("expect", {})
        if expect.get("asks_first") and not asked_first:
            result.failures.append("the first reply asks no question")
        if not films:
            result.failures.append("the last reply recommends no film")
            return result
        for condition in expect.get("all", []):
            missing = [self._title(film) for film in films if not self._holds(film, condition)]
            if missing:
                result.failures.append(f"not {_describe(condition)}: {', '.join(missing)}")
        for condition in expect.get("none", []):
            having = [self._title(film) for film in films if self._holds(film, condition)]
            if having:
                result.failures.append(f"{_describe(condition)}: {', '.join(having)}")
        titles = {normalize(title) for title in result.films}
        wanted = [title for title in expect.get("any_title", []) if normalize(title) in titles]
        needed = expect.get("min_titles", 1) if expect.get("any_title") else 0
        if len(wanted) < needed:
            result.failures.append(
                f"{len(wanted)} of the expected films, {needed} needed: "
                f"{', '.join(expect['any_title'])}"
            )
        unwanted = [title for title in expect.get("none_title", []) if normalize(title) in titles]
        if unwanted:
            result.failures.append(f"recommended although excluded: {', '.join(unwanted)}")
        for words in expect.get("mentions", []):
            if words.lower() not in result.replies[-1].lower():
                result.failures.append(f"the last reply does not mention '{words}'")
        return result

    def _shown(self, conversation: Conversation) -> list[URIRef]:
        state = conversation.recommendation
        return list(state.shown) if state is not None else []

    def _title(self, film: URIRef) -> str:
        return self.labels.label(film) or str(film).rsplit("/", 1)[-1]

    def _holds(self, film: URIRef, condition: dict) -> bool:
        """Whether a film has the relation of a condition, or lies in its period."""
        if "kind" in condition:
            kind = Kind(condition["kind"])
            values = self.labels.entities(normalize(condition["name"]))
            relations = self.relations.of(film)
            return any(Relation(kind, value) in relations for value in values)
        year = self.relations.year(film)
        if year is None:
            return False
        return condition.get("from_year", year) <= year <= condition.get("to_year", year)


def _describe(condition: dict) -> str:
    if "kind" in condition:
        return f"{condition['kind']} {condition['name']}"
    start, end = condition.get("from_year"), condition.get("to_year")
    if start is not None and end is not None:
        return f"from {start} to {end}"
    return f"from {start} on" if start is not None else f"until {end}"


def report(results: list[Result], verbose: bool) -> list[str]:
    lines = [
        "| Dialogue | Source | Turns | Result | Films of the last reply |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        outcome = "pass" if result.passed else "FAIL: " + "; ".join(result.failures)
        lines.append(
            f"| {result.name} | {result.source} | {len(result.turns)} | {outcome} | "
            f"{', '.join(result.films)} |"
        )
    lines.append("")
    for source in sorted({result.source for result in results}):
        group = [result for result in results if result.source == source]
        passed = sum(result.passed for result in group)
        lines.append(f"- {source}: {passed} of {len(group)} dialogues pass")
    passed = sum(result.passed for result in results)
    lines.append(f"- all: {passed} of {len(results)} dialogues pass")
    if verbose:
        for result in results:
            lines.append(f"\n### {result.name}")
            for message, reply in zip(result.turns, result.replies, strict=True):
                lines.append(f"U: {message}\nB: {reply}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--set", type=Path, default=DEFAULT_SET, help="JSON Lines file of dialogues"
    )
    parser.add_argument("--model", action="store_true", help="label with the language model too")
    parser.add_argument("--verbose", action="store_true", help="also print every dialogue")
    parser.add_argument("--markdown", type=Path, help="also write the results to this file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    router = Router()
    if args.model:
        from atai_agent.llm.loader import load_language_model

        model = load_language_model()
        if model is None:
            raise SystemExit("The language model could not be loaded.")
        router.use_language_model(model)
    entries = [
        json.loads(line)
        for line in args.set.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checker = Checker(router)
    lines = report([checker.run(entry) for entry in entries], args.verbose)
    print("\n".join(lines))
    if args.markdown:
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
