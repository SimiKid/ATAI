"""Measure the natural wording of answers on evaluation 2 benchmark questions.

Usage:
    python scripts/evaluate_wording.py --sample 200
    python scripts/evaluate_wording.py --sample 200 --device cpu --max-answers 10

Each question of a fixed random sample of the benchmark (scripts/evaluate_questions.py)
is answered twice through the question answering path: with the template only, and
with the language model wording the answer. The script reports how many answers
became natural sentences and why the others kept the template, the latency of the
wording call, whether the answers are still correct, and examples. An answer worded
by the model counts as correct when the template answer was correct and the sentence
names every expected answer. Needs the knowledge graph.
"""

import argparse
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_questions  # noqa: E402

from atai_agent import config  # noqa: E402
from atai_agent.handlers import wording  # noqa: E402
from atai_agent.handlers.wording import AnswerWriter, missing_answers  # noqa: E402
from atai_agent.llm import open_model  # noqa: E402

_QID = re.compile(r" \(Q\d+\)$")
_TAG = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")


def _tag_shown(answer: str) -> str:
    return answer.replace("_", " ") if _TAG.fullmatch(answer) else answer


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _path(case, calls, reasons: Counter) -> str:
    """Why an answer has the wording it has; counts the reasons of rejected sentences."""
    if not calls:
        if case.question.startswith(evaluate_questions.FACTUAL_PREFIX):
            return "template: factual approach asked"
        return "template: no answer to word (not found, yes/no, comparison)"
    path = calls[-1][1].path
    if path.startswith("template: rejected"):
        reasons[re.sub(r" ['\d].*", "", path.removeprefix("template: rejected (").rstrip(")"))] += 1
        return "template: sentence rejected by the check"
    if path.startswith("template: model failed"):
        return "template: model failed or timed out"
    if path.startswith("template:") and path.endswith("answers"):
        return f"template: more than {wording.MAX_WORDED_ANSWERS} answers"
    return "natural sentence" if path == "model" else path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--sample", type=int, default=200, help="benchmark questions to ask")
    parser.add_argument("--seed", type=int, default=1, help="seed of the sample")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--device", default=config.LLM_DEVICE)
    parser.add_argument("--dtype", default=config.LLM_DTYPE)
    parser.add_argument("--timeout", type=float, default=config.LLM_TIMEOUT_SECONDS)
    parser.add_argument("--max-answers", type=int, default=wording.MAX_WORDED_ANSWERS)
    parser.add_argument("--examples", type=int, default=10, help="before/after examples")
    args = parser.parse_args()

    wording.MAX_WORDED_ANSWERS = args.max_answers
    router = evaluate_questions.graded_router()
    rng = random.Random(1)
    cases = evaluate_questions.build_cases(
        router, evaluate_questions.sample_facts(router, 15, rng), rng
    )
    sample = random.Random(args.seed).sample(cases, min(args.sample, len(cases)))
    writer = AnswerWriter(open_model(args.model, args.device, args.dtype, args.timeout))
    writer.warm_up()

    # Every call of the writer is recorded, to know why an answer kept the template.
    calls = []
    word = writer.word

    def recording_word(question: str, answers: list[str]):
        result = word(question, answers)
        calls.append((len(answers), result))
        return result

    writer.word = recording_word

    paths, reasons, seconds, by_count, examples = Counter(), Counter(), [], {}, []
    right_plain = right_model = 0
    for case in sample:
        expected = sorted(evaluate_questions.expected_answers(router, case), key=str.casefold)
        template = evaluate_questions.expected_reply(router, case)
        router.factual.writer = None
        plain = router.answer_question(case.question)
        router.factual.writer = writer
        calls.clear()
        natural = router.answer_question(case.question)

        paths[_path(case, calls, reasons)] += 1
        for count, result in calls:
            if result.seconds is not None:
                seconds.append(result.seconds)
            if result.sentence is not None:
                by_count.setdefault(count, []).append(result.seconds)

        right_plain += plain == template
        if natural == plain:
            right_model += plain == template
        else:
            # User tags are shown with spaces ("avant garde" for "avant_garde").
            labels = [_tag_shown(_QID.sub("", answer)) for answer in expected]
            # The bot adds what the model is not asked to check: a year for a shared title,
            # a lead for a respelled one. A worded answer is right when it names them all.
            right_model += plain == template and not missing_answers(natural, labels)
            if len(examples) < args.examples:
                examples.append((case.question, plain, natural))

    total = len(sample)
    print(f"## Answer wording on {total} benchmark questions (seed {args.seed}, {args.model})\n")
    print("| Path | Answers | Share |\n|---|---|---|")
    for path, count in paths.most_common():
        if count:
            print(f"| {path} | {count} | {count / total:.1%} |")
    for reason, count in reasons.most_common():
        print(f"| - rejected: {reason} | {count} | {count / total:.1%} |")
    print(
        f"\n- Correct with the template only: {right_plain}/{total}; "
        f"with the model wording: {right_model}/{total}"
    )
    if seconds:
        print(
            f"- Wording call: median {statistics.median(seconds):.2f}s, "
            f"p95 {percentile(seconds, 0.95):.2f}s ({len(seconds)} calls)"
        )
    for count in sorted(by_count):
        values = by_count[count]
        print(f"  - {count} answer(s): median {statistics.median(values):.2f}s over {len(values)}")
    print("\n### Examples (template, then worded)\n")
    for question, plain, natural in examples:
        print(f"- {question}\n  - {plain}\n  - {natural}")


if __name__ == "__main__":
    main()
