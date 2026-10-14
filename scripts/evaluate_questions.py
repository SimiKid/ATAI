"""Measure how well the agent answers factual questions generated from the graph.

Usage:
    python scripts/evaluate_questions.py [--facts 15] [--seed 1] [--failures path.csv]

Facts are sampled from the knowledge graph (a film and one of its relations, or a
person and the films they directed or acted in) and each one is asked in several
phrasings and spellings: quoted, plain, lower case and with a typo. The expected
answer is read from the graph directly, so a question counts as correct when the
reply lists exactly the graph's answers.

Phrasings are marked "core" when they follow the course examples and "paraphrase"
when they use wordings the relation lexicon was not written for, which estimates
how the agent copes with real users. The full graph is needed (about a minute to load).
"""

import argparse
import csv
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdflib import URIRef

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent import config  # noqa: E402
from atai_agent.handlers.factual import ANSWER_TEMPLATE, MAX_ANSWERS, join_answers  # noqa: E402
from atai_agent.kg.labels import FILM, INSTANCE_OF, PREDICATE_NAMESPACE  # noqa: E402
from atai_agent.nlu.question import QuestionNotUnderstood, Target  # noqa: E402
from atai_agent.nlu.relations import DDIS_NAMESPACE  # noqa: E402
from atai_agent.router import Router  # noqa: E402

FACTUAL_PREFIX = "Please answer this question with a factual approach: "

# Question templates per relation, asked about a film ("{}" is the title).
FILM_TEMPLATES = {
    "P57": (
        ["Who directed {}?", "Who is the director of {}?"],
        ["Who was {} directed by?", "Who made the film {}?", "Who helmed {}?"],
    ),
    "P58": (
        ["Who wrote the screenplay for {}?", "Who is the screenwriter of {}?"],
        ["Who wrote {}?", "Who penned the script of {}?"],
    ),
    "P86": (
        ["Who is the composer of {}?", "Who composed the music for {}?"],
        ["Who scored {}?", "Who did the soundtrack of {}?"],
    ),
    "P161": (
        ["Who are the cast members of {}?", "Who starred in {}?"],
        ["Who acts in {}?", "Who is in {}?", "Which actors appear in {}?"],
    ),
    "P136": (
        ["What is the genre of {}?"],
        ["What kind of movie is {}?", "Which genres does {} belong to?"],
    ),
    "P495": (
        ["What are the countries of origin of {}?", "What is the country of origin of {}?"],
        ["Which country is {} from?", "Where was {} produced?"],
    ),
    "P364": (
        ["What is the original language of {}?"],
        ["What language is {} in?", "In which language was {} shot?"],
    ),
    "P577": (
        ["When did {} come out?", "When was {} released?", "What is the release date of {}?"],
        ["When did {} premiere?", "What year is {} from?"],
    ),
    "P166": (
        ["Which awards did {} receive?", "What awards did {} win?"],
        ["Which prizes has {} won?", "What honors did {} get?"],
    ),
    "P345": (
        ["What is the IMDb identifier of {}?"],
        ["What is the IMDb ID of {}?", "Give me the IMDb id of {}"],
    ),
    "P272": (
        ["Which production company made {}?", "What is the production company of {}?"],
        ["Which studio produced {}?"],
    ),
    "P162": (["Who produced {}?", "Who is the producer of {}?"], []),
    "P344": (
        ["Who is the director of photography of {}?"],
        ["Who was the cinematographer of {}?", "Who shot {}?"],
    ),
    "P1040": (["Who edited {}?", "Who is the film editor of {}?"], []),
    "P915": (["Where was {} filmed?", "What are the filming locations of {}?"], []),
    "P840": (["Where is {} set?", "Where does {} take place?"], []),
    "P750": (["Who distributed {}?", "Which company distributed {}?"], []),
    "P2142": (
        ["What is the box office of {}?"],
        ["How much did {} gross?", "How much money did {} make?"],
    ),
    "P1657": (
        ["What is the MPA film rating of {}?"],
        ["What is {} rated?", "What age rating does {} have?"],
    ),
    "P144": (["What is {} based on?"], []),
    "ddis:tag": (["What user tags does {} have?"], ["What are the tags of {}?"]),
}

# Questions asking for the films linked to a person ("{}" is the name).
PERSON_TEMPLATES = {
    "P57": (
        ["Which movies did {} direct?", "Which movies were directed by {}?"],
        ["What films has {} made as a director?"],
    ),
    "P161": (
        ["Which movies did {} star in?", "In which films did {} act?"],
        ["What movies has {} appeared in?"],
    ),
}

VARIANTS = ("quoted", "plain", "lower", "typo")


@dataclass(frozen=True)
class Fact:
    entity: URIRef
    predicate: URIRef
    target: Target
    expected: frozenset[str]


@dataclass(frozen=True)
class Case:
    fact: Fact
    relation: str
    kind: str  # "core" or "paraphrase"
    variant: str
    question: str


def predicate(name: str) -> URIRef:
    if name.startswith("ddis:"):
        return URIRef(DDIS_NAMESPACE + name.removeprefix("ddis:"))
    return URIRef(PREDICATE_NAMESPACE + name)


def sample_facts(router: Router, count: int, rng: random.Random) -> list[tuple[str, Fact]]:
    """Sample up to ``count`` facts per relation, with at most MAX_ANSWERS answers each."""
    graph, labels, factual = router.factual.graph, router.factual.labels, router.factual
    films = sorted(
        film for film in graph.subjects(INSTANCE_OF, FILM) if labels.label(film) is not None
    )
    facts = []
    for relation in FILM_TEMPLATES:
        pool = [film for film in films if (film, predicate(relation), None) in graph]
        for film in rng.sample(pool, min(count, len(pool))):
            answers = list(graph.objects(film, predicate(relation)))
            if 0 < len(answers) <= MAX_ANSWERS:
                expected = frozenset(factual.render(answer) for answer in answers)
                facts.append((relation, Fact(film, predicate(relation), Target.TAIL, expected)))
    for relation in PERSON_TEMPLATES:
        people = sorted(
            {person for person in graph.objects(None, predicate(relation)) if labels.label(person)}
        )
        for person in rng.sample(people, min(count, len(people))):
            answers = list(graph.subjects(predicate(relation), person))
            if 0 < len(answers) <= MAX_ANSWERS:
                expected = frozenset(factual.render(answer) for answer in answers)
                facts.append((relation, Fact(person, predicate(relation), Target.HEAD, expected)))
    return facts


def with_typo(name: str, rng: random.Random) -> str | None:
    """Delete, double or swap one letter in the longest word, as people mistype."""
    words = name.split(" ")
    index = max(range(len(words)), key=lambda i: len(words[i]))
    word = words[index]
    if len(word) < 5:
        return None
    position = rng.randrange(1, len(word) - 1)
    edit = rng.choice(("delete", "double", "swap"))
    if edit == "delete":
        word = word[:position] + word[position + 1 :]
    elif edit == "double":
        word = word[:position] + word[position] + word[position:]
    else:
        word = word[: position - 1] + word[position] + word[position - 1] + word[position + 1 :]
    words[index] = word
    return " ".join(words)


def spell(name: str, variant: str, rng: random.Random) -> str | None:
    if variant == "quoted":
        return f"'{name}'"
    if variant == "plain":
        return name
    if variant == "lower":
        return name.lower()
    return with_typo(name, rng)


def build_cases(router: Router, facts: list[tuple[str, Fact]], rng: random.Random) -> list[Case]:
    cases = []
    for relation, fact in facts:
        templates = FILM_TEMPLATES if fact.target is Target.TAIL else PERSON_TEMPLATES
        core, paraphrases = templates[relation]
        name = router.factual.labels.label(fact.entity)
        for kind, options in (("core", core), ("paraphrase", paraphrases)):
            if not options:
                continue
            template = rng.choice(options)
            for variant in VARIANTS:
                spelled = spell(name, variant, rng)
                if spelled is None:
                    continue
                question = template.format(spelled)
                if kind == "core" and variant == "quoted":
                    question = FACTUAL_PREFIX + question
                cases.append(Case(fact, relation, kind, variant, question))
    return cases


def diagnose(router: Router, case: Case) -> str:
    """Name the step that went wrong for a question answered incorrectly."""
    try:
        parsed = router.parser.parse(case.question)
    except QuestionNotUnderstood as error:
        return type(error).__name__
    if parsed.entity != case.fact.entity:
        same_name = router.factual.labels.label(parsed.entity) == router.factual.labels.label(
            case.fact.entity
        )
        return "ambiguous title" if same_name else "wrong entity"
    if parsed.predicate != case.fact.predicate:
        return "wrong relation"
    if parsed.target is not case.fact.target:
        return "wrong direction"
    if parsed.ordering is not None:
        return "spurious superlative"
    return "other"


def run(router: Router, cases: list[Case]) -> list[dict]:
    results = []
    for case in cases:
        expected = ANSWER_TEMPLATE.format(
            join_answers(sorted(case.fact.expected, key=str.casefold))
        )
        started = time.perf_counter()
        reply = router.answer(case.question)
        elapsed = time.perf_counter() - started
        correct = reply == expected
        results.append(
            {
                "relation": case.relation,
                "direction": case.fact.target.value,
                "kind": case.kind,
                "variant": case.variant,
                "question": case.question,
                "correct": correct,
                "cause": "" if correct else diagnose(router, case),
                "reply": reply,
                "expected": expected,
                "seconds": elapsed,
            }
        )
    return results


def accuracy_table(results: list[dict], field: str) -> list[str]:
    totals, right = Counter(), Counter()
    for result in results:
        totals[result[field]] += 1
        right[result[field]] += result["correct"]
    return [
        f"  {key:<14} {right[key] / totals[key]:6.1%}  ({right[key]}/{totals[key]})"
        for key in sorted(totals)
    ]


def report(results: list[dict]) -> None:
    correct = sum(result["correct"] for result in results)
    times = sorted(result["seconds"] for result in results)
    print(f"\nAccuracy: {correct / len(results):.1%} ({correct}/{len(results)} questions)")
    for field in ("kind", "variant", "direction", "relation"):
        print(f"\nBy {field}:")
        print("\n".join(accuracy_table(results, field)))
    causes = Counter(result["cause"] for result in results if not result["correct"])
    print("\nCauses of failures:")
    for cause, count in causes.most_common():
        print(f"  {cause:<22} {count}")
    p95 = times[int(0.95 * (len(times) - 1))]
    print(
        f"\nResponse time: median {statistics.median(times) * 1000:.1f} ms, "
        f"95th percentile {p95 * 1000:.1f} ms, max {times[-1] * 1000:.1f} ms"
    )
    examples = defaultdict(list)
    for result in results:
        if not result["correct"] and len(examples[result["cause"]]) < 3:
            examples[result["cause"]].append(result)
    print("\nExamples of failures:")
    for cause, items in examples.items():
        for item in items:
            print(f"  [{cause}] {item['question']}\n      -> {item['reply'][:150]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--facts", type=int, default=15, help="facts sampled per relation")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random sampling")
    parser.add_argument("--failures", type=Path, help="write the failed questions to this CSV")
    args = parser.parse_args()

    if not config.GRAPH_PATH.is_file():
        sys.exit(f"Knowledge graph not found at {config.GRAPH_PATH}.")
    router = Router()
    rng = random.Random(args.seed)
    cases = build_cases(router, sample_facts(router, args.facts, rng), rng)
    print(f"Asking {len(cases)} questions...")
    results = run(router, cases)
    report(results)

    if args.failures:
        failed = [result for result in results if not result["correct"]]
        args.failures.parent.mkdir(parents=True, exist_ok=True)
        with args.failures.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(failed)
        print(f"\n{len(failed)} failed questions written to {args.failures}")


if __name__ == "__main__":
    main()
