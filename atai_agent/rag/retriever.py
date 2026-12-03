"""
Finds the passages that answer a question, in three steps.

1. Two searches each propose candidates: BM25 by the words of the question
   (index.py), and the embedding model by its meaning.
2. The two lists are fused by reciprocal rank: a passage scores 1 / (60 + rank) in
   each list, so one that both searches rank high comes first, and neither score has
   to be put on the scale of the other.
3. The reranker reads the question with each of the best candidates and gives the
   final order and a relevance between 0 and 1.

Without the models (not loaded yet, or missing), BM25 alone answers, with the share of
the question it covers as the relevance.

The operative text of the regulation is preferred to its recitals: a recital explains
an article in similar words, and an answer should cite the article.
"""

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.index import PassageIndex, terms

logger = logging.getLogger(__name__)

# Candidates each search proposes, and how many of the fused list the reranker reads.
CANDIDATES_PER_SEARCH = 30
RERANKED = 20
# Candidates of each document when all are searched at once.
CANDIDATES_BY_SOURCE = {Source.REGULATION: 20, Source.ENCYCLICAL: 10, Source.SCRIPT: 6}
# The constant of reciprocal rank fusion (Cormack et al., 2009).
FUSION_CONSTANT = 60
# Below this relevance the reranker says no more than "not this one".
UNRECOGNISED = 0.05
# Taken off the relevance of a recital, on the scale of 0 to 1.
RECITAL_PENALTY = 0.15
# Definitions of Article 3 that are always candidates when the question names their term.
MAX_DEFINITIONS = 3
# The term a definition of the regulation defines: ‘deployer’ means ...
_DEFINED_TERM = re.compile(r"\(\d+\) ‘([^’]+)’")


@dataclass(frozen=True)
class Found:
    """A passage with how well it answers the question, between 0 and 1."""

    passage: Passage
    relevance: float


def as_text(passage: Passage) -> str:
    """A passage as the models read it: under its title."""
    return f"{passage.heading}. {passage.text}" if passage.heading else passage.text


class Retriever:
    def __init__(
        self,
        passages: list[Passage],
        embedder=None,
        reranker=None,
        cache_dir: Path | None = None,
    ) -> None:
        self.passages = passages
        self.index = PassageIndex(passages)
        self._positions = {id(passage): position for position, passage in enumerate(passages)}
        self._definitions = _definitions(passages)
        self.embedder = None
        self.reranker = None
        self._vectors = None
        self._cache_dir = cache_dir
        if embedder is not None or reranker is not None:
            self.use_models(embedder, reranker)

    def use_models(self, embedder, reranker) -> None:
        """Switch to the models, which may arrive after the bot has started."""
        vectors = self._passage_vectors(embedder) if embedder is not None else None
        self._vectors, self.embedder, self.reranker = vectors, embedder, reranker

    def _passage_vectors(self, embedder):
        """The embeddings of the passages, computed once and kept in the cache directory."""
        import torch

        texts = [as_text(passage) for passage in self.passages]
        path = None
        if self._cache_dir is not None:
            digest = hashlib.sha256("\n".join([embedder.name, *texts]).encode()).hexdigest()[:16]
            path = self._cache_dir / f"passages-{digest}.pt"
            if path.is_file():
                return torch.load(path)
        started = time.perf_counter()
        vectors = embedder.embed(texts)
        logger.info("Embedded %d passages in %.1fs", len(texts), time.perf_counter() - started)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(vectors, path)
        return vectors

    def search(self, question: str, source: Source | None = None, limit: int = 5) -> list[Found]:
        """The ``limit`` passages that answer a question best, of one document or of all."""
        candidates, coverage = self._candidates(question, source, RERANKED)
        return self._ranked(question, candidates, coverage)[:limit]

    def search_each(
        self, question: str, limit: int = 5, shares: dict[Source, int] | None = None
    ) -> dict[Source, list[Found]]:
        """
        The best passages of each document, with relevances that can be compared.

        The reranker reads the candidates of all documents in one pass: two passes would
        double the time of an answer. The regulation, the longer and the primary
        document, gets the larger share of the candidates, and the course script, which
        only complements the two documents, the smallest. ``shares`` sets other numbers
        of candidates, for a quicker look.
        """
        candidates: list[int] = []
        coverage: dict[int, float] = {}
        for source, share in (shares or CANDIDATES_BY_SOURCE).items():
            found, covered = self._candidates(question, source, share)
            candidates.extend(found)
            coverage.update(covered)
        ranked = self._ranked(question, candidates, coverage)
        return {
            source: [item for item in ranked if item.passage.source is source][:limit]
            for source in Source
        }

    def _candidates(
        self, question: str, source: Source | None, count: int
    ) -> tuple[list[int], dict[int, float]]:
        """The positions of the best passages by words and meaning, fused, and their coverage."""
        by_words = self.index.search(question, source, CANDIDATES_PER_SEARCH)
        fused: dict[int, float] = {}
        coverage: dict[int, float] = {}
        for rank, hit in enumerate(by_words):
            position = self._positions[id(hit.passage)]
            fused[position] = 1 / (FUSION_CONSTANT + rank)
            coverage[position] = hit.coverage
        embedder, vectors = self.embedder, self._vectors
        if embedder is not None:
            for rank, position in enumerate(self._by_meaning(question, source, embedder, vectors)):
                fused[position] = fused.get(position, 0.0) + 1 / (FUSION_CONSTANT + rank)
        best = sorted(fused, key=lambda position: (-fused[position], position))[:count]
        if source in (None, Source.REGULATION):
            # "What is a deployer?": the definition, which the many passages that use the
            # term would otherwise crowd out.
            defined = [position for position in self._defined(question) if position not in best]
            best = best[: count - len(defined)] + defined
        return best, coverage

    def _defined(self, question: str) -> list[int]:
        asked = set(terms(question))
        named = [(len(term), position) for term, position in self._definitions if term <= asked]
        # The longest term first: "general-purpose AI model" before "AI system".
        return [position for _, position in sorted(named, reverse=True)[:MAX_DEFINITIONS]]

    def _ranked(
        self, question: str, candidates: list[int], coverage: dict[int, float]
    ) -> list[Found]:
        """The candidates in their final order: by the reranker, or as they were fused."""
        reranker = self.reranker
        if reranker is None:
            return [
                Found(self.passages[position], coverage.get(position, 0.0))
                for position in candidates
            ]
        scores = reranker.scores(question, [as_text(self.passages[p]) for p in candidates])
        found = [
            Found(self.passages[position], _with_penalty(self.passages[position], score))
            for position, score in zip(candidates, scores, strict=True)
        ]
        # Passages the reranker does not recognise stay in the order of the two
        # searches: among relevances near zero, the differences are noise.
        found.sort(key=lambda item: -item.relevance if item.relevance >= UNRECOGNISED else 0.0)
        return found

    def _by_meaning(self, question: str, source: Source | None, embedder, vectors) -> list[int]:
        similarities = vectors @ embedder.embed([question], query=True)[0]
        ranked = similarities.argsort(descending=True).tolist()
        if source is not None:
            ranked = [position for position in ranked if self.passages[position].source is source]
        return ranked[:CANDIDATES_PER_SEARCH]


def _definitions(passages: list[Passage]) -> list[tuple[frozenset[str], int]]:
    """The terms that Article 3 of the regulation defines, as stems, with their passages."""
    definitions = []
    for position, passage in enumerate(passages):
        if passage.source is Source.REGULATION and passage.place.startswith("Article 3("):
            term = _DEFINED_TERM.search(passage.text)
            if term is not None and terms(term[1]):
                definitions.append((frozenset(terms(term[1])), position))
    return definitions


def _with_penalty(passage: Passage, score: float) -> float:
    if passage.source is Source.REGULATION and passage.place.startswith("Recital"):
        return max(score - RECITAL_PENALTY, 0.0)
    return score
