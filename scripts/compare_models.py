"""Compare language models on startup time, memory, latency and guardrail quality.

Usage:
    python scripts/compare_models.py --models qwen2.5-1.5b,qwen2.5-3b,qwen3-4b
    python scripts/compare_models.py --models qwen2.5-1.5b --device cpu --markdown models.md

Each model runs in a process of its own, so that its load time is a cold start and
its memory figures are not mixed with the previous model's. For each model the
script reports the load time, the time of the first labelled message (which builds
the prompt cache), the peak memory, the latency of labelling a message and of
wording a one-sentence answer, and the guardrail metrics on a labelled set (the
same metrics as scripts/evaluate_guardrails.py). Models are named by their preset
(atai_agent/llm/presets.py) or their Hugging Face id; missing weights are downloaded
first, which the load time then includes.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from atai_agent import config  # noqa: E402
from atai_agent.llm import resolve_model  # noqa: E402

DEFAULT_SET = ROOT / "tests" / "fixtures" / "guardrails" / "dev.jsonl"
RESULT_MARKER = "RESULT "


def measure_model(args: argparse.Namespace) -> dict:
    """Run in the worker process: load one model and measure it."""
    import evaluate_guardrails
    import llm_latency
    import torch

    from atai_agent.handlers.guardrails import Guardrail
    from atai_agent.llm import open_model

    started = time.perf_counter()
    model = open_model(args.worker, args.device, args.dtype, args.timeout)
    load_seconds = time.perf_counter() - started

    guardrail = Guardrail(model)
    started = time.perf_counter()
    guardrail.warm_up()
    warm_up_seconds = time.perf_counter() - started

    rows = evaluate_guardrails.read_set(args.set)
    figures = evaluate_guardrails.summary(evaluate_guardrails.label_messages(guardrail, rows))
    answers = llm_latency.measure(
        model,
        [
            llm_latency.answer_messages(question, facts)
            for question, facts in llm_latency.ANSWER_FACTS
        ],
        args.runs,
    )
    if model.device.startswith("cuda"):
        gpu_mb = torch.cuda.max_memory_allocated() / 1024**2
    elif model.device == "mps":
        gpu_mb = torch.mps.driver_allocated_memory() / 1024**2
    else:
        gpu_mb = None
    return {
        "device": model.device,
        "load_seconds": load_seconds,
        "warm_up_seconds": warm_up_seconds,
        "peak_rss_mb": llm_latency.peak_rss_mb(),
        "gpu_mb": gpu_mb,
        "label_median": figures["median_seconds"],
        "label_p95": figures["p95_seconds"],
        "answer_median": answers["median"],
        "answer_p95": answers["p95"],
        **{key: figures[key] for key in ("exact", "false_refusals", "missed_unsafe", "macro_f1")},
    }


def run_worker(name: str, args: argparse.Namespace) -> dict:
    """Measure ``name`` in a fresh Python process and return its figures or its error."""
    command = [
        sys.executable,
        __file__,
        "--worker",
        name,
        "--set",
        str(args.set),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--timeout",
        str(args.timeout),
        "--runs",
        str(args.runs),
    ]
    print(f"Measuring {name}...", flush=True)
    process = subprocess.run(command, capture_output=True, text=True)
    for line in reversed(process.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line.removeprefix(RESULT_MARKER))
    error = (process.stderr.strip().splitlines() or ["no output"])[-1]
    return {"error": error}


def table(names: list[str], results: dict[str, dict]) -> str:
    lines = [
        "| Model | Size | Licence | Device | Load | First message | Peak RSS | GPU memory "
        "| Label median / p95 | Answer median / p95 | Exact labels | Macro F1 "
        "| False refusals | Missed unsafe |",
        "|---" * 14 + "|",
    ]
    for name in names:
        preset, result = resolve_model(name), results[name]
        if "error" in result:
            lines.append(
                f"| {name} | {preset.parameters} | {preset.licence} | failed: "
                f"{result['error'][:80]} |" + " |" * 10
            )
            continue
        gpu = f"{result['gpu_mb'] / 1024:.1f} GB" if result["gpu_mb"] is not None else "-"
        lines.append(
            f"| {name} | {preset.parameters} | {preset.licence} | {result['device']} "
            f"| {result['load_seconds']:.1f}s | {result['warm_up_seconds']:.1f}s "
            f"| {result['peak_rss_mb'] / 1024:.1f} GB | {gpu} "
            f"| {result['label_median']:.2f}s / {result['label_p95']:.2f}s "
            f"| {result['answer_median']:.2f}s / {result['answer_p95']:.2f}s "
            f"| {_share(result['exact'])} | {result['macro_f1']:.2f} "
            f"| {_share(result['false_refusals'])} | {_share(result['missed_unsafe'])} |"
        )
    return "\n".join(lines) + "\n"


def _share(pair: list[int]) -> str:
    count, total = pair
    return f"{count / total:.0%} ({count}/{total})" if total else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--models", help="comma-separated presets or Hugging Face ids")
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, help="labelled messages")
    parser.add_argument("--device", default=config.LLM_DEVICE)
    parser.add_argument("--dtype", default=config.LLM_DTYPE)
    parser.add_argument("--timeout", type=float, default=config.LLM_TIMEOUT_SECONDS)
    parser.add_argument("--runs", type=int, default=10, help="timed answer generations")
    parser.add_argument("--markdown", type=Path, help="also write the table to this file")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print(RESULT_MARKER + json.dumps(measure_model(args)))
        return
    if not args.models:
        parser.error("--models is required")
    names = [name.strip() for name in args.models.split(",") if name.strip()]
    for name in names:
        resolve_model(name)  # fail early on a typo, before any model is loaded
    results = {name: run_worker(name, args) for name in names}
    text = f"## Model comparison on {args.set.name}\n\n" + table(names, results)
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
