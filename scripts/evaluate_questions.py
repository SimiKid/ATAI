"""
Measure how well the agent answers factual questions generated from the graph.

Usage:
    python scripts/evaluate_questions.py [--facts 15] [--seed 1] [--failures path.csv]

Facts are sampled from the knowledge graph (a film and one of its relations, or a
person and the films they directed or acted in) and each one is asked in several
phrasings and spellings: quoted, plain, lower case and with a typo. The expected
answer is read from the graph directly, so a question counts as correct when the
reply lists exactly the graph's answers. A question for movies or films expects the
films only (a director's television episodes are not movies), unless the person
has no film at all.

Phrasings are marked "core" when they follow the course examples and "paraphrase"
when they reword them. The "held-out" phrasings were written after the relation
lexicon was tuned on the first two kinds and are not used to tune it, so they
estimate how the agent copes with wordings nobody planned for. The full graph is
needed (about a minute to load).
"""

import argparse
import csv
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdflib import Literal, URIRef

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent import config  # noqa: E402
from atai_agent.handlers.factual import (  # noqa: E402
    ANSWER_TEMPLATE,
    CORRECTION_LEAD,
    MAX_ANSWERS,
    join_answers,
)
from atai_agent.kg.labels import FILM, INSTANCE_OF, PREDICATE_NAMESPACE  # noqa: E402
from atai_agent.nlu.question import QuestionNotUnderstood, Target, graded_format  # noqa: E402
from atai_agent.nlu.relations import DDIS_NAMESPACE  # noqa: E402
from atai_agent.router import Router  # noqa: E402

FACTUAL_PREFIX = "Please answer this question with a factual approach: "
_QID = re.compile(r" \(Q\d+\)$")
_YEAR_ONLY = re.compile(r"^(\d{4})-01-01$")

# Question templates per relation, asked about a film ("{}" is the title): core,
# paraphrase and held-out phrasings.
FILM_TEMPLATES = {
    "P57": (
        ["Who directed {}?", "Who is the director of {}?"],
        ["Who was {} directed by?", "Who made the film {}?", "Who helmed {}?"],
        ["Who was the director of {}?", "Which filmmaker directed {}?", "Tell me who directed {}"],
    ),
    "P58": (
        ["Who wrote the screenplay for {}?", "Who is the screenwriter of {}?"],
        ["Who wrote {}?", "Who penned the script of {}?"],
        ["Who wrote the script for {}?", "Who are the writers of {}?"],
    ),
    "P86": (
        ["Who is the composer of {}?", "Who composed the music for {}?"],
        ["Who scored {}?", "Who did the soundtrack of {}?"],
        ["Who wrote the music of {}?", "Who made the score for {}?"],
    ),
    "P161": (
        ["Who are the cast members of {}?", "Who starred in {}?"],
        ["Who acts in {}?", "Who is in {}?", "Which actors appear in {}?"],
        ["Who plays in {}?", "Which actors are in {}?", "Who was cast in {}?"],
    ),
    "P136": (
        ["What is the genre of {}?"],
        ["What kind of movie is {}?", "Which genres does {} belong to?"],
        ["What genre is {}?", "To which genre does {} belong?"],
    ),
    "P495": (
        ["What are the countries of origin of {}?", "What is the country of origin of {}?"],
        ["Which country is {} from?", "Where was {} produced?"],
        ["In which country was {} made?", "What country produced {}?"],
    ),
    "P364": (
        ["What is the original language of {}?"],
        ["What language is {} in?", "In which language was {} shot?"],
        ["What is the language of {}?", "Which language is spoken in {}?"],
    ),
    "P577": (
        ["When did {} come out?", "When was {} released?", "What is the release date of {}?"],
        ["When did {} premiere?", "What year is {} from?"],
        ["When was {} first shown?", "When did {} get released?", "Release date of {}?"],
    ),
    "P166": (
        ["Which awards did {} receive?", "What awards did {} win?"],
        ["Which prizes has {} won?", "What honors did {} get?"],
        ["Which awards has {} won?", "List the awards of {}"],
    ),
    "P345": (
        ["What is the IMDb identifier of {}?"],
        ["What is the IMDb ID of {}?", "Give me the IMDb id of {}"],
        ["What is the IMDb code of {}?", "IMDb id of {}?"],
    ),
    "P272": (
        ["Which production company made {}?", "What is the production company of {}?"],
        ["Which studio produced {}?"],
        ["What company made {}?", "Which production companies were involved in {}?"],
    ),
    "P162": (
        ["Who produced {}?", "Who is the producer of {}?"],
        [],
        ["Who were the producers of {}?", "Who was {} produced by?"],
    ),
    "P344": (
        ["Who is the director of photography of {}?"],
        ["Who was the cinematographer of {}?", "Who shot {}?"],
        ["Who did the cinematography of {}?", "Who was the camera operator on {}?"],
    ),
    "P1040": (
        ["Who edited {}?", "Who is the film editor of {}?"],
        [],
        ["Who did the editing of {}?", "Who cut {}?"],
    ),
    "P915": (
        ["Where was {} filmed?", "What are the filming locations of {}?"],
        [],
        ["Where did they film {}?", "In which places was {} shot?"],
    ),
    "P840": (
        ["Where is {} set?", "Where does {} take place?"],
        [],
        ["In which city is {} set?", "What is the setting of {}?"],
    ),
    "P750": (
        ["Who distributed {}?", "Which company distributed {}?"],
        [],
        ["Who is the distributor of {}?", "Which distributor released {}?"],
    ),
    "P2142": (
        ["What is the box office of {}?"],
        ["How much did {} gross?", "How much money did {} make?"],
        ["How much did {} earn at the box office?", "What did {} make at the box office?"],
    ),
    "P1657": (
        ["What is the MPA film rating of {}?"],
        ["What is {} rated?", "What age rating does {} have?"],
        ["What rating did {} get from the MPA?", "Which MPA rating does {} have?"],
    ),
    "P144": (
        ["What is {} based on?"],
        [],
        ["What book is {} based on?", "Which work was {} adapted from?"],
    ),
    "ddis:tag": (
        ["What user tags does {} have?"],
        ["What are the tags of {}?"],
        ["Which tags describe {}?", "What keywords are linked to {}?"],
    ),
}

# Questions asking for the films linked to a person ("{}" is the name).
PERSON_TEMPLATES = {
    "P57": (
        ["Which movies did {} direct?", "Which movies were directed by {}?"],
        ["What films has {} made as a director?"],
        ["What did {} direct?", "List the films directed by {}"],
    ),
    "P161": (
        ["Which movies did {} star in?", "In which films did {} act?"],
        ["What movies has {} appeared in?"],
        ["Which films feature {}?", "What has {} acted in?"],
    ),
}

VARIANTS = ("quoted", "plain", "lower", "typo")
ASKS_FOR_FILMS = re.compile(r"\b(?:movies?|films?)\b", re.IGNORECASE)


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
    kind: str  # "core", "paraphrase" or "held-out"
    variant: str
    question: str


def predicate(name: str) -> URIRef:
    if name.startswith("ddis:"):
        return URIRef(DDIS_NAMESPACE + name.removeprefix("ddis:"))
    return URIRef(PREDICATE_NAMESPACE + name)


def sample_facts(router: Router, count: int, rng: random.Random) -> list[tuple[str, Fact]]:
    """
    Sample up to ``count`` facts per relation, with at most MAX_ANSWERS answers each.

    The expected answers are the literal values and the entities that have a label:
    an entity without one is never part of an answer, as the course asks.
    """
    graph, labels, factual = router.factual.graph, router.factual.labels, router.factual
    films = sorted(
        film for film in graph.subjects(INSTANCE_OF, FILM) if labels.label(film) is not None
    )

    def expected_of(answers: list) -> frozenset[str]:
        return frozenset(factual.render(answer) for answer in answers if nameable(labels, answer))

    facts = []
    for relation in FILM_TEMPLATES:
        pool = [film for film in films if (film, predicate(relation), None) in graph]
        for film in rng.sample(pool, min(count, len(pool))):
            answers = list(graph.objects(film, predicate(relation)))
            expected = expected_of(answers)
            if expected and len(answers) <= MAX_ANSWERS:
                facts.append((relation, Fact(film, predicate(relation), Target.TAIL, expected)))
    for relation in PERSON_TEMPLATES:
        people = sorted(
            {person for person in graph.objects(None, predicate(relation)) if labels.label(person)}
        )
        for person in rng.sample(people, min(count, len(people))):
            answers = list(graph.subjects(predicate(relation), person))
            expected = expected_of(answers)
            if expected and len(answers) <= MAX_ANSWERS:
                facts.append((relation, Fact(person, predicate(relation), Target.HEAD, expected)))
    return facts


def nameable(labels, term) -> bool:
    """Whether a term can appear in an answer: a literal, or an entity with a label."""
    return isinstance(term, Literal) or labels.label(term) is not None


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
        core, paraphrases, held_out = templates[relation]
        name = router.factual.labels.label(fact.entity)
        kinds = (("core", core), ("paraphrase", paraphrases), ("held-out", held_out))
        for kind, options in kinds:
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


def expected_answers(router: Router, case: Case) -> frozenset[str]:
    """The graph's answers to a case; only the films when the question asks for movies."""
    if case.fact.target is Target.HEAD and ASKS_FOR_FILMS.search(case.question):
        graph = router.factual.graph
        films = [
            answer
            for answer in graph.subjects(case.fact.predicate, case.fact.entity)
            if router.factual.is_film(answer) and nameable(router.factual.labels, answer)
        ]
        if films:
            return frozenset(router.factual.render(answer) for answer in films)
    return case.fact.expected


def expected_reply(router: Router, case: Case) -> str:
    """
    The template answer the case should get: with QIDs for a question in the course's
    format (the graded form), as the bot writes it for a person for the others: the
    labels alone, and a date the graph only knows by its year as the year.
    """
    answers = expected_answers(router, case)
    if not graded_format(case.question):
        answers = {_YEAR_ONLY.sub(r"\1", _QID.sub("", answer)) for answer in answers}
    return ANSWER_TEMPLATE.format(join_answers(sorted(answers, key=str.casefold)))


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
        expected = expected_reply(router, case)
        started = time.perf_counter()
        # The question answering path behind the guardrail: these questions are all in
        # scope, and the reply is compared without the guardrail's tags.
        reply = router.answer_question(case.question)
        elapsed = time.perf_counter() - started
        # A respelled title is announced before the answer ("If you mean Blade Runner: ").
        lead = CORRECTION_LEAD.split("{")[0]
        correct = reply == expected or (reply.startswith(lead) and reply.endswith(": " + expected))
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
    # With several films of the same name, the sampled one is not necessarily the one
    # a user means, so these questions have no single right answer.
    clear = [result for result in results if result["cause"] != "ambiguous title"]
    clear_correct = sum(result["correct"] for result in clear)
    print(
        f"Without ambiguous titles: {clear_correct / len(clear):.1%} "
        f"({clear_correct}/{len(clear)} questions)"
    )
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
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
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
