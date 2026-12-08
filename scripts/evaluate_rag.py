"""
Measure the retrieval of the RAG stage on labelled questions.

    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --no-models    # BM25 alone
    python scripts/evaluate_rag.py --verbose      # every question that misses
    python scripts/evaluate_rag.py --answers      # the answers too, with the chat model
    python scripts/evaluate_rag.py --answers --model qwen3-4b

Each line of tests/fixtures/rag/questions.jsonl holds a question, the document that
answers it and the places that count as the right passage ("Article 99(3)"; a place
also stands for its points, "Article 5(1)" for "Article 5(1)(c)"). Reported: how often
the right passage is the first, among the first three and among the first five when
the right document is searched, and the relevance of the best passage of each document,
which decides between the regulation and the encyclical.

With --answers, the whole answer is checked: whether it cites the right document and
the right place, and whether it contains the words of ``answer_has`` (the figures and
terms a right answer cannot do without).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atai_agent import config  # noqa: E402
from atai_agent.rag.documents import Passage, Source, load_passages  # noqa: E402
from atai_agent.rag.retriever import Retriever  # noqa: E402

DEFAULT_SET = Path(__file__).resolve().parent.parent / "tests/fixtures/rag/questions.jsonl"
DEPTHS = (1, 3, 5)


def load_questions(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_right(passage: Passage, question: dict) -> bool:
    return passage.source.value == question["source"] and any(
        passage.place == place or passage.place.startswith(place + "(")
        for place in question["places"]
    )


def build_retriever(with_models: bool) -> Retriever:
    passages = load_passages(config.RAG_DIR)
    if not passages:
        raise SystemExit(f"No documents in {config.RAG_DIR}: run scripts/fetch_rag_documents.py")
    retriever = Retriever(passages, cache_dir=config.CACHE_DIR / "rag")
    if with_models:
        from atai_agent.rag.encoders import Embedder, Reranker

        retriever.use_models(
            Embedder.load(config.RAG_EMBEDDING_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR),
            Reranker.load(config.RAG_RERANKER_MODEL, config.LLM_DEVICE, config.LLM_CACHE_DIR),
        )
    return retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--no-models", action="store_true", help="BM25 alone")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--answers", action="store_true", help="check the answers too")
    parser.add_argument("--model", default=config.LLM_MODEL, help="chat model for --answers")
    arguments = parser.parse_args()
    questions = load_questions(arguments.set)
    retriever = build_retriever(not arguments.no_models)
    retriever.search("warm up", limit=1)
    if arguments.answers:
        evaluate_answers(retriever, questions, arguments)
        return

    found_at = {depth: 0 for depth in DEPTHS}
    by_source = {source.value: {depth: 0 for depth in DEPTHS} for source in Source}
    counts = {source.value: 0 for source in Source}
    seconds = []
    best: list[tuple[dict, dict[str, float]]] = []
    for question in questions:
        source = Source(question["source"])
        counts[source.value] += 1
        started = time.perf_counter()
        each = retriever.search_each(question["question"], max(DEPTHS))
        seconds.append(time.perf_counter() - started)
        found = each[source]
        for depth in DEPTHS:
            hit = any(is_right(item.passage, question) for item in found[:depth])
            found_at[depth] += hit
            by_source[source.value][depth] += hit
        if arguments.verbose and not (found and is_right(found[0].passage, question)):
            places = ", ".join(f"{item.passage.place} ({item.relevance:.2f})" for item in found)
            print(f"MISS  {question['question']}\n      wanted {question['places']}, got {places}")
        best.append(
            (
                question,
                {other.value: each[other][0].relevance if each[other] else 0.0 for other in Source},
            )
        )

    total = len(questions)
    print(f"\n{total} questions, models: {'no' if arguments.no_models else 'yes'}")
    for depth in DEPTHS:
        print(f"  right passage in the first {depth}: {found_at[depth]}/{total}")
    for source, hits in by_source.items():
        row = ", ".join(f"top {depth}: {hits[depth]}/{counts[source]}" for depth in DEPTHS)
        print(f"  {source}: {row}")
    print(
        f"  search time: median {statistics.median(seconds) * 1000:.0f} ms, "
        f"max {max(seconds) * 1000:.0f} ms"
    )
    print("\nRelevance of the best passage of each document, by the document that answers:")
    for source in Source:
        rows = [relevance for question, relevance in best if question["source"] == source.value]
        if not rows:
            continue
        for other in Source:
            values = sorted(row[other.value] for row in rows)
            print(
                f"  answer in {source.value:20} best of {other.value:20} "
                f"min {values[0]:.2f}  median {statistics.median(values):.2f}  max {values[-1]:.2f}"
            )
    if arguments.verbose:
        for question, relevance in best:
            row = "  ".join(f"{name[:3]} {value:.2f}" for name, value in relevance.items())
            print(f"  {question['source'][:3]} | {row} | {question['question'][:70]}")


def squeezed(text: str) -> str:
    """Without case and spaces: "7 %" and "7%" are the same figure."""
    return "".join(text.casefold().split())


def evaluate_answers(retriever: Retriever, questions: list[dict], arguments) -> None:
    from atai_agent.llm import open_model
    from atai_agent.rag.answerer import RagAnswerer

    model = open_model(
        arguments.model, config.LLM_DEVICE, config.LLM_DTYPE, config.LLM_TIMEOUT_SECONDS
    )
    answerer = RagAnswerer(retriever, model)
    answerer.warm_up()
    document = place = content = 0
    paths: dict[str, int] = {}
    seconds = []
    for question in questions:
        started = time.perf_counter()
        answer = answerer.answer(question["question"])
        seconds.append(time.perf_counter() - started)
        paths[answer.path] = paths.get(answer.path, 0) + 1
        passage = answer.passage
        right_document = passage is not None and passage.source.value == question["source"]
        right_place = passage is not None and is_right(passage, question)
        has = all(squeezed(word) in squeezed(answer.text) for word in question["answer_has"])
        document += right_document
        place += right_place
        content += has
        if arguments.verbose or not (right_place and has):
            mark = "ok  " if right_place and has else "MISS"
            print(f"{mark}  {question['question']}")
            print(f"      {answer.reply.replace(chr(10), ' ')}")
            if not (right_place and has):
                print(f"      wanted {question['places']} with {question['answer_has']}")
    total = len(questions)
    print(f"\nAnswers with {arguments.model}:")
    print(f"  right document cited: {document}/{total}")
    print(f"  right place cited: {place}/{total}")
    print(f"  answer has the expected words: {content}/{total}")
    print(f"  written by: {paths}")
    ordered = sorted(seconds)
    print(
        f"  time per answer: median {statistics.median(seconds):.2f}s, "
        f"p95 {ordered[int(len(ordered) * 0.95) - 1]:.2f}s, max {ordered[-1]:.2f}s"
    )


if __name__ == "__main__":
    main()
