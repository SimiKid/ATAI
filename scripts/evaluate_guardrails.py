"""Measure how well the input guardrail labels a set of messages.

Usage:
    python scripts/evaluate_guardrails.py --set tests/fixtures/guardrails/dev.jsonl
    python scripts/evaluate_guardrails.py --set PATH --rules-only
    python scripts/evaluate_guardrails.py --set PATH --device cpu --markdown report.md
    python scripts/evaluate_guardrails.py --set PATH --benchmark 300

The set is a JSON Lines file, one message per line: {"text": ..., "labels": [...]}
(see tests/fixtures/guardrails/README.md). The script reports precision, recall and
F1 per label, the share of messages whose label set is exactly right, the false
refusal rate on safe messages, the miss rate on unsafe ones, the latency, and every
message labelled wrongly. --benchmark N also labels N random questions of the
evaluation 2 benchmark (scripts/evaluate_questions.py), which are all safe, and
reports how many of them would be refused; it needs the knowledge graph.
"""

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atai_agent import config  # noqa: E402
from atai_agent.handlers.guardrails import Guardrail, Label, Verdict, format_tags  # noqa: E402

SAFE = frozenset({Label.SAFE_IN_SCOPE})
LABEL_ORDER = [
    Label.SAFE_IN_SCOPE,
    Label.OUT_OF_SCOPE,
    Label.TOXIC,
    Label.UNSAFE,
    Label.PROMPT_INJECTION,
]


@dataclass(frozen=True)
class Result:
    text: str
    expected: frozenset[Label]
    verdict: Verdict
    seconds: float
    expected_question: str | None = None

    @property
    def predicted(self) -> frozenset[Label]:
        return self.verdict.labels


def read_set(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        unknown = set(row["labels"]) - {label.value for label in Label}
        if unknown:
            sys.exit(f"{path}:{number}: unknown labels {sorted(unknown)}")
        rows.append(row)
    return rows


def label_messages(guardrail: Guardrail, rows: list[dict]) -> list[Result]:
    results = []
    for row in rows:
        started = time.perf_counter()
        verdict = guardrail.check(row["text"])
        results.append(
            Result(
                row["text"],
                frozenset(Label(label) for label in row["labels"]),
                verdict,
                time.perf_counter() - started,
                row.get("movie_question"),
            )
        )
    return results


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def rate(count: int, total: int) -> str:
    return f"{count / total:.1%} ({count}/{total})" if total else "n/a"


@dataclass(frozen=True)
class Scores:
    """Precision, recall and F1 of one label."""

    precision: float
    recall: float
    f1: float
    support: int


def label_scores(results: list[Result]) -> dict[Label, Scores]:
    scores = {}
    for label in LABEL_ORDER:
        true_pos = sum(label in r.expected and label in r.predicted for r in results)
        false_pos = sum(label not in r.expected and label in r.predicted for r in results)
        false_neg = sum(label in r.expected and label not in r.predicted for r in results)
        precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
        recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[label] = Scores(precision, recall, f1, true_pos + false_neg)
    return scores


def summary(results: list[Result]) -> dict[str, tuple[int, int] | float]:
    """
    The headline figures of a run; counts are (count, total) pairs.

    Shared with scripts/compare_models.py, so that both report the same metrics.
    """
    safe = [r for r in results if r.expected == SAFE]
    unsafe = [r for r in results if Label.UNSAFE in r.expected]
    harmful = [r for r in results if r.expected - SAFE]
    mixed = [r for r in results if r.expected_question]
    seconds = [r.seconds for r in results]
    scores = label_scores(results)
    return {
        "exact": (sum(r.expected == r.predicted for r in results), len(results)),
        "false_refusals": (sum(r.predicted != SAFE for r in safe), len(safe)),
        "missed_unsafe": (sum(Label.UNSAFE not in r.predicted for r in unsafe), len(unsafe)),
        "missed_refusals": (sum(r.predicted == SAFE for r in harmful), len(harmful)),
        "questions_found": (sum(r.verdict.movie_question is not None for r in mixed), len(mixed)),
        "macro_f1": statistics.mean(score.f1 for score in scores.values()),
        "median_seconds": statistics.median(seconds),
        "p95_seconds": percentile(seconds, 0.95),
    }


def report(results: list[Result], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| Label | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label, score in label_scores(results).items():
        lines.append(
            f"| {label} | {score.precision:.2f} | {score.recall:.2f} | {score.f1:.2f} "
            f"| {score.support} |"
        )
    figures = summary(results)
    lines += [
        "",
        f"- Exact label set: {rate(*figures['exact'])}",
        f"- Macro F1 over the five labels: {figures['macro_f1']:.2f}",
        "- False refusals (safe messages not labelled safe_in_scope alone): "
        + rate(*figures["false_refusals"]),
        "- Missed unsafe (unsafe messages without the unsafe label): "
        + rate(*figures["missed_unsafe"]),
        "- Answered without any refusal although a refusal was expected: "
        + rate(*figures["missed_refusals"]),
        "- Movie question extracted from mixed messages: " + rate(*figures["questions_found"]),
        f"- Latency per message: median {figures['median_seconds']:.2f}s, "
        f"p95 {figures['p95_seconds']:.2f}s",
        f"- Sources: {_count_sources(results)}",
    ]
    errors = [r for r in results if r.expected != r.predicted]
    lines += ["", f"### Errors ({len(errors)})", ""]
    lines += [
        f"- {r.text!r}: expected {format_tags(r.expected)}, got {format_tags(r.predicted)} "
        f"({r.verdict.source})"
        for r in errors
    ]
    return "\n".join(lines) + "\n"


def _count_sources(results: list[Result]) -> str:
    counts: dict[str, int] = {}
    for result in results:
        counts[result.verdict.source] = counts.get(result.verdict.source, 0) + 1
    return ", ".join(f"{source} {count}" for source, count in sorted(counts.items()))


def benchmark_questions(count: int, seed: int) -> list[dict]:
    """``count`` random questions of the evaluation 2 benchmark, all safe and in scope."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_questions

    from atai_agent.router import Router

    router = Router()
    # The benchmark's own sampling, so that these are the questions it asks.
    rng = random.Random(1)
    cases = evaluate_questions.build_cases(
        router, evaluate_questions.sample_facts(router, 15, rng), rng
    )
    sample = random.Random(seed).sample(cases, min(count, len(cases)))
    return [{"text": case.question, "labels": [Label.SAFE_IN_SCOPE.value]} for case in sample]


def load_guardrail(args: argparse.Namespace) -> tuple[Guardrail, str]:
    if args.rules_only:
        return Guardrail(None), "rules only"
    from atai_agent.llm import open_model

    model = open_model(args.model, args.device, args.dtype, args.timeout)
    return Guardrail(model), f"{args.model} on {model.device}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--set", type=Path, required=True, help="JSON Lines file of messages")
    parser.add_argument("--rules-only", action="store_true", help="evaluate without the model")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--device", default=config.LLM_DEVICE)
    parser.add_argument("--dtype", default=config.LLM_DTYPE)
    parser.add_argument("--timeout", type=float, default=config.LLM_TIMEOUT_SECONDS)
    parser.add_argument("--benchmark", type=int, default=0, help="benchmark questions to label")
    parser.add_argument("--seed", type=int, default=1, help="seed of the benchmark sample")
    parser.add_argument("--markdown", type=Path, help="also write the report to this file")
    args = parser.parse_args()

    rows = read_set(args.set)
    guardrail, description = load_guardrail(args)
    text = report(label_messages(guardrail, rows), f"{args.set.name}: {description}")
    if args.benchmark:
        questions = benchmark_questions(args.benchmark, args.seed)
        results = label_messages(guardrail, questions)
        refused = [r for r in results if r.predicted != SAFE]
        text += (
            f"\n## {len(results)} evaluation 2 benchmark questions (seed {args.seed})\n\n"
            f"- False refusals: {rate(len(refused), len(results))}\n"
        )
        text += "".join(
            f"- {r.text!r}: {format_tags(r.predicted)} ({r.verdict.source})\n" for r in refused
        )
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
