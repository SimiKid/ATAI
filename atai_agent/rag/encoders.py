"""
The two small models of the retrieval: an embedding model and a reranker.

The embedding model turns a text into a vector, so that a question finds passages that
say the same in other words ("talking to a chatbot" and "interacting with an AI
system"). The reranker reads a question together with one passage and scores how well
the passage answers it; it is slower but more exact, so it only sees the few passages
the first step found. Both run with transformers, in the bot process, like the chat
model.
"""

import logging
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from atai_agent.llm.transformers_backend import resolve_device

logger = logging.getLogger(__name__)

MAX_TOKENS = 512
BATCH_SIZE = 32
# Pairs the reranker reads at once, sorted by length (Reranker.scores).
RERANK_BATCH_SIZE = 12
# The embedding models of the BGE family expect this before a question, and nothing
# before a passage.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# One forward pass at a time: the passes of several chatrooms would not finish sooner
# together, and the tokenizers are not safe for concurrent use.
_LOCK = threading.Lock()


class Embedder:
    """Sentence embeddings, normalized so that a dot product is a cosine similarity."""

    def __init__(self, name: str, tokenizer, model, device: str) -> None:
        self.name = name
        self.device = device
        self._tokenizer = tokenizer
        self._model = model

    @classmethod
    def load(cls, name: str, device: str = "auto", cache_dir: Path | None = None) -> "Embedder":
        started = time.perf_counter()
        device = resolve_device(device)
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        model = AutoModel.from_pretrained(name, cache_dir=cache_dir).to(device).eval()
        logger.info("Embedding model %s loaded in %.1fs", name, time.perf_counter() - started)
        return cls(name, tokenizer, model, device)

    def embed(self, texts: list[str], query: bool = False) -> torch.Tensor:
        """One row per text, on the CPU."""
        if query:
            texts = [QUERY_INSTRUCTION + text for text in texts]
        rows = []
        for start in range(0, len(texts), BATCH_SIZE):
            with _LOCK, torch.no_grad():
                batch = self._tokenizer(
                    texts[start : start + BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.device)
                # The vector of the first token stands for the whole text.
                vectors = self._model(**batch).last_hidden_state[:, 0]
                rows.append(torch.nn.functional.normalize(vectors.float(), dim=-1).cpu())
        return torch.cat(rows) if rows else torch.empty(0)


class Reranker:
    """Scores how well each passage answers a question, between 0 and 1."""

    def __init__(self, name: str, tokenizer, model, device: str) -> None:
        self.name = name
        self.device = device
        self._tokenizer = tokenizer
        self._model = model

    @classmethod
    def load(cls, name: str, device: str = "auto", cache_dir: Path | None = None) -> "Reranker":
        started = time.perf_counter()
        device = resolve_device(device)
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
        model = AutoModelForSequenceClassification.from_pretrained(name, cache_dir=cache_dir)
        model = model.to(device).eval()
        if device != "cpu":
            # Half precision halves the time of a pass on a GPU and on Apple silicon.
            model = model.half()
        logger.info("Reranker %s loaded in %.1fs", name, time.perf_counter() - started)
        return cls(name, tokenizer, model, device)

    def scores(self, question: str, passages: list[str]) -> list[float]:
        """
        The relevance of each passage, in the order given.

        The passages are read in batches of similar length: a batch is padded to its
        longest passage, so one long passage among short ones would make every pair of
        the batch as slow as itself (about a third of the time on Apple silicon).
        """
        order = sorted(range(len(passages)), key=lambda index: len(passages[index]))
        scores = [0.0] * len(passages)
        for start in range(0, len(order), RERANK_BATCH_SIZE):
            indexes = order[start : start + RERANK_BATCH_SIZE]
            with _LOCK, torch.no_grad():
                batch = self._tokenizer(
                    [question] * len(indexes),
                    [passages[index] for index in indexes],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.device)
                logits = self._model(**batch).logits[:, 0].float()
                for index, score in zip(indexes, torch.sigmoid(logits).cpu().tolist(), strict=True):
                    scores[index] = score
        return scores
