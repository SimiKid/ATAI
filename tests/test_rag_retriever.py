"""Tests for the retrieval of passages by words, meaning and reranking."""

import pytest

from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.retriever import RECITAL_PENALTY, Retriever

torch = pytest.importorskip("torch")

PASSAGES = [
    Passage(
        Source.REGULATION,
        "Article 50(1)",
        "Transparency obligations",
        "Providers shall ensure that natural persons are informed that they are "
        "interacting with an AI system.",
    ),
    Passage(
        Source.REGULATION,
        "Recital 132",
        "Recitals",
        "Natural persons should be notified that they are interacting with an AI system.",
    ),
    Passage(
        Source.REGULATION,
        "Article 3(4)",
        "Definitions",
        "The following definitions apply: (4) ‘deployer’ means a natural or legal person "
        "using an AI system under its authority.",
    ),
    Passage(
        Source.REGULATION,
        "Article 26(1)",
        "Obligations of deployers of high-risk AI systems",
        "Deployers of high-risk AI systems shall use such systems in accordance with the "
        "instructions for use.",
    ),
    Passage(
        Source.ENCYCLICAL,
        "paragraph 178",
        "Breaking the chains of new forms of slavery",
        "Health data and genetic maps have become the new rare earths of power.",
    ),
]


class FakeEmbedder:
    """Puts a text about robots or about being informed on the same axis."""

    name = "fake"

    def embed(self, texts, query=False):
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append(
                [
                    float("robot" in lowered or "informed" in lowered),
                    float("rare earths" in lowered),
                    0.1,
                ]
            )
        return torch.nn.functional.normalize(torch.tensor(rows), dim=-1)


class FakeReranker:
    """Scores a passage by the words given at construction."""

    name = "fake"

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.calls = 0

    def scores(self, question, passages):
        self.calls += 1
        return [
            max((score for word, score in self._scores.items() if word in passage), default=0.1)
            for passage in passages
        ]


def places(found):
    return [item.passage.place for item in found]


def test_without_models_the_words_decide():
    retriever = Retriever(PASSAGES)
    found = retriever.search("Which data are the new rare earths?")
    assert places(found)[0] == "paragraph 178"
    assert 0 < found[0].relevance <= 1


def test_the_embedding_model_finds_a_passage_that_shares_no_word():
    question = "A talking robot?"
    assert Retriever(PASSAGES).search(question) == []
    retriever = Retriever(PASSAGES, embedder=FakeEmbedder())
    assert places(retriever.search(question))[0] == "Article 50(1)"


def test_the_reranker_gives_the_final_order_and_the_relevance():
    reranker = FakeReranker({"instructions for use": 0.9, "‘deployer’": 0.6})
    retriever = Retriever(PASSAGES, embedder=FakeEmbedder(), reranker=reranker)
    found = retriever.search("What must a deployer do?")
    assert places(found)[:2] == ["Article 26(1)", "Article 3(4)"]
    assert found[0].relevance == 0.9


def test_an_article_is_preferred_to_a_recital_that_says_the_same():
    reranker = FakeReranker({"interacting with an AI system": 0.8})
    retriever = Retriever(PASSAGES, reranker=reranker)
    found = retriever.search("Are persons informed that they are interacting with an AI system?")
    assert places(found)[:2] == ["Article 50(1)", "Recital 132"]
    assert found[1].relevance == pytest.approx(0.8 - RECITAL_PENALTY)


def test_the_definition_of_a_term_in_the_question_is_always_a_candidate():
    retriever = Retriever(PASSAGES)
    candidates, _ = retriever._candidates("Who counts as a deployer?", Source.REGULATION, 1)
    assert [PASSAGES[position].place for position in candidates] == ["Article 3(4)"]


def test_all_documents_are_searched_with_one_pass_of_the_reranker():
    reranker = FakeReranker({"rare earths": 0.95, "interacting": 0.4})
    retriever = Retriever(PASSAGES, embedder=FakeEmbedder(), reranker=reranker)
    each = retriever.search_each("Which data are the rare earths of an AI system?")
    assert reranker.calls == 1
    assert places(each[Source.ENCYCLICAL]) == ["paragraph 178"]
    assert each[Source.ENCYCLICAL][0].relevance == 0.95
    assert places(each[Source.REGULATION])[0] == "Article 50(1)"


def test_the_passage_embeddings_are_kept_in_the_cache_directory(tmp_path):
    Retriever(PASSAGES, embedder=FakeEmbedder(), cache_dir=tmp_path)
    (cached,) = tmp_path.glob("passages-*.pt")

    class NeverCalled(FakeEmbedder):
        def embed(self, texts, query=False):
            if not query:
                raise AssertionError("the passages were embedded again")
            return super().embed(texts, query)

    retriever = Retriever(PASSAGES, embedder=NeverCalled(), cache_dir=tmp_path)
    assert places(retriever.search("A talking robot?"))[0] == "Article 50(1)"
    assert cached.is_file()
