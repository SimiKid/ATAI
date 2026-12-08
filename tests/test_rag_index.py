"""Tests for the BM25 index over the passages of the RAG documents."""

from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.index import PassageIndex, stem, terms

PASSAGES = [
    Passage(
        Source.REGULATION,
        "Article 99(3)",
        "Penalties",
        "Non-compliance with the prohibition of the AI practices shall be subject to "
        "administrative fines of up to EUR 35 000 000.",
    ),
    Passage(
        Source.REGULATION,
        "Article 4",
        "AI literacy",
        "Providers and deployers of AI systems shall take measures to ensure a sufficient "
        "level of AI literacy of their staff.",
    ),
    Passage(
        Source.REGULATION,
        "Article 6(3)",
        "Classification rules for high-risk AI systems",
        "An AI system referred to in Annex III shall always be considered to be high-risk "
        "where the AI system performs profiling of natural persons.",
    ),
    Passage(
        Source.ENCYCLICAL,
        "paragraph 178",
        "Breaking the chains of new forms of slavery",
        "Health data, epidemiological profiles, genetic maps and demographic information "
        "have become the new rare earths of power.",
    ),
]


def test_words_are_compared_by_their_stem():
    assert stem("fines") == stem("fine")
    assert stem("prohibited") == stem("prohibit") == stem("prohibitions")
    assert stem("deployers") == stem("deployer")
    assert stem("requirement") == stem("requires") == stem("required")
    assert stem("uses") == stem("use")
    # Short words and numbers are left alone.
    assert stem("the") == "the" and stem("2026") == "2026"


def test_terms_leave_out_the_words_without_a_topic():
    assert terms("What is the maximum fine for a high-risk system?") == [
        "maximum",
        "fin",
        "high-risk",
        "high",
        "risk",
        "system",
    ]
    # With synonyms: the law says "fine", a user may say "penalty".
    assert stem("fine") in terms("penalty", expand=True)


def test_the_best_passage_shares_the_rare_words_of_the_question():
    index = PassageIndex(PASSAGES)
    hits = index.search("What is the maximum administrative fine for prohibited practices?")
    assert hits[0].passage.place == "Article 99(3)"
    assert hits[0].coverage > 0.6


def test_the_title_of_a_passage_counts():
    index = PassageIndex(PASSAGES)
    assert index.search("What are the penalties?")[0].passage.place == "Article 99(3)"


def test_a_search_can_stay_in_one_document():
    index = PassageIndex(PASSAGES)
    question = "Which data are the new rare earths of an AI system?"
    assert index.search(question)[0].passage.source is Source.ENCYCLICAL
    hits = index.search(question, Source.REGULATION)
    assert hits and all(hit.passage.source is Source.REGULATION for hit in hits)


def test_coverage_says_how_much_of_the_question_a_passage_talks_about():
    index = PassageIndex(PASSAGES)
    (hit,) = index.search("rare earths", limit=1)
    assert hit.coverage == 1.0
    partly = index.search("rare earths of chemistry homework", limit=1)[0]
    assert 0 < partly.coverage < 0.6
    assert index.search("chemistry homework") == []
