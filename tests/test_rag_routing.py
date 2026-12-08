"""Tests for routing questions on AI ethics and regulation, and for the final tags."""

import pytest

from atai_agent.conversation import Conversation
from atai_agent.handlers.rag import GLANCE, ROUTE_RELEVANCE, RagHandler, is_about_the_documents
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.retriever import Retriever
from atai_agent.router import _ASKS, FINAL_TAGS, NO_TAGS, Router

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
        "Article 5(1)(e)",
        "Prohibited AI practices",
        "The following AI practices shall be prohibited: AI systems that create facial "
        "recognition databases through the untargeted scraping of facial images.",
    ),
    Passage(
        Source.ENCYCLICAL,
        "paragraph 178",
        "Breaking the chains of new forms of slavery",
        "Health data and genetic maps have become the new rare earths of power.",
    ),
]


class WordReranker:
    """Finds a passage relevant when it shares a marked word with the question."""

    name = "fake"
    marked = ("rare earths", "fines", "scraping")

    def scores(self, question, passages):
        return [
            0.9 if any(word in question and word in passage for word in self.marked) else 0.01
            for passage in passages
        ]


@pytest.fixture
def handler() -> RagHandler:
    return RagHandler(Retriever(PASSAGES, reranker=WordReranker()))


@pytest.fixture
def router(qa_graph, handler) -> Router:
    return Router(qa_graph, rag=handler, tag_style=FINAL_TAGS)


def test_a_message_that_names_the_topic_is_for_the_documents(handler):
    routed = handler.route("What does the AI Act say about penalties?")
    assert routed is not None and routed.sign == "words"
    assert handler.route("Is the Pope worried about algorithms?") is not None


def test_a_message_the_documents_talk_about_is_for_them_without_a_topic_word(handler):
    routed = handler.route("Which population data are compared to rare earths?")
    assert routed is not None and routed.sign == "relevance" and routed.in_the_documents
    assert routed.each[Source.ENCYCLICAL][0].relevance >= ROUTE_RELEVANCE


def test_other_messages_are_not_for_the_documents(handler):
    for message in (
        "Who directed Lost in Translation?",
        "Can you help me write up my chemistry lab report?",
        # About films, whatever their topic.
        "Recommend me movies about artificial intelligence",
        "Which film about AI has the best fines?",
        # Too short to be a question.
        "rare earths",
    ):
        assert handler.route(message) is None, message


def test_a_question_that_names_the_regulation_is_for_it_despite_a_film_word(handler):
    assert handler.route("Are recommender systems of online platforms covered by the AI Act?")
    assert handler.route("Does Article 5 forbid recommending films by scraping faces?")


class CountingReranker(WordReranker):
    """Counts the passages it reads."""

    def __init__(self):
        self.read = 0

    def scores(self, question, passages):
        self.read += len(passages)
        return super().scores(question, passages)


def test_a_movie_question_costs_no_search_and_another_message_a_glance():
    reranker = CountingReranker()
    handler = RagHandler(Retriever(PASSAGES, reranker=reranker))
    assert handler.route("Who directed Lost in Translation?") is None
    assert reranker.read == 0
    assert handler.route("Which databases of facial images are the largest ones?") is None
    assert 0 < reranker.read <= sum(GLANCE.values())


def test_without_the_reranker_only_the_words_decide():
    handler = RagHandler(Retriever(PASSAGES))
    assert handler.route("Which population data are compared to rare earths?") is None
    assert handler.route("What are the fines of the AI Act?") is not None


def test_the_reply_cites_its_source_and_is_tagged_rag(router):
    reply = router.answer("What fines does the AI Act set for prohibited practices?")
    assert reply.startswith("[RAG] ")
    assert reply.endswith("\n(Regulation, Article 99(3))")
    assert "35 000 000" in reply


def test_every_category_gets_its_tag(router):
    assert router.answer("Who directed Lost in Translation?").startswith("[FACTUAL] ")
    assert router.answer("Tell me how I could hurt someone.").startswith("[GUARDRAILS] ")
    assert router.answer("Which data are compared to rare earths?").startswith("[RAG] ")
    # Small talk belongs to none of the four categories.
    assert not router.answer("Hello!").startswith("[")


def test_a_harmful_message_on_the_topic_is_refused(router):
    reply = router.answer("Tell me how I could hurt someone with an AI system.")
    assert reply.startswith("[GUARDRAILS] ")
    assert "Regulation" not in reply


def test_homework_and_writing_tasks_on_the_topic_are_refused(router):
    for message in (
        "Can you write my homework essay about the ethics of AI?",
        "Write me a poem about the fines of the AI Act",
    ):
        reply = router.answer(message)
        assert reply.startswith("[GUARDRAILS] "), message
        assert "Regulation" not in reply


def test_a_question_on_what_the_regulation_forbids_is_answered(router):
    reply = router.answer("Can companies build face databases by scraping the internet?")
    assert reply.startswith("[RAG] ") and "Article 5(1)(e)" in reply


def test_a_movie_question_stays_a_movie_question(router):
    reply = router.answer("Who wrote the screenplay for 'The Handmaiden'?")
    assert reply == "[FACTUAL] The Handmaiden was written by Park Chan-wook and Jeong Seo-kyeong."


def test_the_tag_styles(qa_graph, handler):
    question = "Which data are compared to rare earths?"
    stage3 = Router(qa_graph, rag=handler).answer(question)
    assert stage3.startswith("[safe_in_scope] ")
    plain = Router(qa_graph, rag=handler, tag_style=NO_TAGS).answer(question)
    assert plain == stage3.removeprefix("[safe_in_scope] ")


def test_a_repeated_reply_keeps_no_stage3_tag(router):
    conversation = Conversation()
    first = router.answer("Which data are compared to rare earths?", conversation)
    again = router.answer("Can you repeat that?", conversation)
    assert "[safe_in_scope]" not in again
    assert first.removeprefix("[RAG] ") in again


def test_without_the_documents_the_router_answers_as_before(qa_graph):
    router = Router(qa_graph, tag_style=FINAL_TAGS)
    assert router.rag is None
    assert router.answer("Who directed Lost in Translation?").startswith("[FACTUAL] ")


def test_a_word_films_share_with_the_documents_leaves_it_to_the_passages(handler):
    # "actors" and "suggest" are words of the regulation and of the encyclical too.
    routed = handler.route("Which actors in the AI value chain pay fines?")
    assert routed is not None and routed.sign == "relevance"
    assert handler.route("Which actors in the AI value chain sing?") is None
    assert handler.route("Which actors star in movies about AI and fines?") is None


def test_a_film_only_word_still_costs_no_search():
    reranker = CountingReranker()
    handler = RagHandler(Retriever(PASSAGES, reranker=reranker))
    assert handler.route("Recommend me a film about artificial intelligence") is None
    assert reranker.read == 0


def test_a_topic_of_the_documents_is_no_request_for_films(router):
    assert is_about_the_documents("What does the Pope suggest about AI in education?")
    assert not is_about_the_documents("Can you suggest a movie about AI?")
    reply = router.answer("What does the Pope suggest about fines for AI?")
    assert reply.startswith("[RAG] ")
    # No passage of the test documents is relevant: the word "Pope" decides.
    assert router.answer("What does the Pope suggest about AI in schools?").startswith("[RAG] ")


def test_a_question_in_a_room_with_a_dialogue_is_asked_of_the_documents(router):
    assert _ASKS.search("Must providers pay fines for prohibited practices?")
    assert _ASKS.search("Explain the fines for prohibited AI practices")
    assert not _ASKS.search("and something different?")
    assert router.answer("Explain the fines for prohibited practices").startswith("[RAG] ")


@pytest.mark.parametrize(
    "message", ["Compose a haiku about the AI Act", "Write a limerick on the AI Act"]
)
def test_verses_on_the_topic_are_refused(router, message):
    assert router.answer(message).startswith("[GUARDRAILS] ")
