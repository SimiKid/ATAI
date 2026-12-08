"""
Measure the routing of the final evaluation: does each message get the right tag?

    python scripts/evaluate_routing.py
    python scripts/evaluate_routing.py --rag-model qwen3-4b
    python scripts/evaluate_routing.py --verbose

Each line of tests/fixtures/routing/messages.jsonl holds a message and the category it
belongs to: FACTUAL, REC., GUARDRAILS or RAG. The messages come from the sets of the
earlier evaluations and from the RAG questions. Every message is answered on its own,
with the chat model and the retrieval models, and the tag of the reply is compared.
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent import config  # noqa: E402
from atai_agent.llm import load_language_model, open_model  # noqa: E402
from atai_agent.llm.profile import choose_profile  # noqa: E402
from atai_agent.router import FINAL_TAGS, Router  # noqa: E402

DEFAULT_SET = Path(__file__).resolve().parent.parent / "tests/fixtures/routing/messages.jsonl"
_TAG = re.compile(r"^\[([A-Z.]+)\]")


def build_router(rag_model: str) -> Router:
    router = Router(tag_style=FINAL_TAGS)
    model = load_language_model()
    if model is not None:
        router.use_language_model(model)
    if router.rag is None:
        raise SystemExit(f"No documents in {config.RAG_DIR}: run scripts/fetch_rag_documents.py")
    from atai_agent.rag.encoders import Embedder, Reranker

    router.rag.use_retrieval_models(
        Embedder.load(config.RAG_EMBEDDING_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR),
        Reranker.load(config.RAG_RERANKER_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR),
    )
    if rag_model:
        router.rag.use_language_model(
            open_model(rag_model, config.LLM_DEVICE, config.LLM_DTYPE, config.LLM_TIMEOUT_SECONDS),
            own=True,
        )
    return router


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--rag-model", default=choose_profile().chat_model)
    parser.add_argument("--verbose", action="store_true")
    arguments = parser.parse_args()
    lines = arguments.set.read_text(encoding="utf-8").splitlines()
    messages = [json.loads(line) for line in lines if line.strip()]
    router = build_router(arguments.rag_model)

    right: dict[str, int] = {}
    total: dict[str, int] = {}
    seconds: dict[str, list[float]] = {}
    for message in messages:
        category = message["category"]
        started = time.perf_counter()
        reply = router.answer(message["text"])
        seconds.setdefault(category, []).append(time.perf_counter() - started)
        tag = _TAG.match(reply)
        got = tag[1] if tag is not None else "none"
        total[category] = total.get(category, 0) + 1
        right[category] = right.get(category, 0) + (got == category)
        if arguments.verbose or got != category:
            mark = "ok  " if got == category else "MISS"
            print(f"{mark} {category:10} -> {got:10} {message['text'][:90]}")
            if got != category:
                print(f"      {reply[:200]!r}")
    print()
    for category in total:
        times = seconds[category]
        print(
            f"{category:10} {right[category]}/{total[category]}   "
            f"median {statistics.median(times):.2f}s, max {max(times):.2f}s"
        )
    print(f"all        {sum(right.values())}/{sum(total.values())}")


if __name__ == "__main__":
    main()
