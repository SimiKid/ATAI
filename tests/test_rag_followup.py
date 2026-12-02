"""Tests for follow-up questions on the RAG documents."""

import pytest

from atai_agent.conversation import Conversation
from atai_agent.handlers.rag import RagHandler
from atai_agent.llm import LanguageModelError
from atai_agent.rag.answerer import QUOTED_RELEVANCE
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.followup import (
    Asked,
    added_terms,
    looks_like_follow_up,
    neighbours,
    standalone,
)
from atai_agent.rag.retriever import Retriever
from atai_agent.router import FINAL_TAGS, Router

FINE = Passage(
    Source.REGULATION,
    "Article 99(3)",
    "Penalties",
    "Non-compliance with the prohibition of the AI practices shall be subject to "
    "administrative fines of up to EUR 35 000 000.",
)
IN_PASSING = Passage(
    Source.REGULATION,
    "Article 99(1)",
    "Penalties",
    "Member States shall lay down the rules on penalties, which shall be effective and "
    "proportionate, and shall take into account the interests of SMEs.",
)
FOR_SMES = Passage(
    Source.REGULATION,
    "Article 99(6)",
    "Penalties",
    "In the case of SMEs, each fine referred to in this Article shall be up to the "
    "percentages or amount referred to in paragraphs 3, 4 and 5, whichever is lower.",
)
SANDBOX = Passage(
    Source.REGULATION,
    "Article 58(2)",
    "Detailed arrangements for AI regulatory sandboxes",
    "Access to the AI regulatory sandboxes is free of charge for SMEs.",
)
PASSAGES = [FINE, IN_PASSING, FOR_SMES, SANDBOX]
QUESTION = "What are the fines of the AI Act for prohibited practices?"


class FakeModel:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, messages, max_new_tokens, reply_prefix="", stop=None):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize(
    "message",
    [
        "And for SMEs?",
        "what about start-ups?",
        "Who sets them up?",
        "How long must they keep the logs?",
        "Are there exceptions?",
        "Why?",
        "Can you explain that?",
        "Tell me more",
    ],
)
def test_messages_that_continue_the_question_before(message):
    assert looks_like_follow_up(message)


@pytest.mark.parametrize(
    "message",
    [
        "What is a deployer?",
        "Who directed Jaws?",
        "When is an AI system high-risk?",
        "Why is AI literacy required?",
        "Recommend a movie like Alien",
    ],
)
def test_messages_that_ask_afresh(message):
    assert not looks_like_follow_up(message)


def test_the_model_rewrites_a_follow_up_to_stand_alone():
    model = FakeModel("What are the fines of the AI Act for SMEs?\n")
    assert standalone(QUESTION, "And for SMEs?", model) == (
        "What are the fines of the AI Act for SMEs?"
    )


def test_a_rewrite_that_cannot_be_trusted_is_replaced_by_both_questions():
    joined = f"{QUESTION} And for SMEs?"
    for reply in (
        # Without what the follow-up asks about.
        "What are the fines of the AI Act?",
        # With a number of its own.
        "Are the fines for SMEs EUR 7 500 000?",
        "",
        LanguageModelError("slow"),
    ):
        assert standalone(QUESTION, "And for SMEs?", FakeModel(reply)) == joined
    assert standalone(QUESTION, "And for SMEs?", None) == joined


def test_the_paragraphs_of_the_article_cited_that_name_what_the_follow_up_adds():
    asked = Asked(QUESTION, FINE)
    assert added_terms(QUESTION, "And for SMEs?") == {"sme"}
    # The paragraph on SMEs before the one that mentions them; no other article.
    assert neighbours(PASSAGES, asked, "And for SMEs?") == [FOR_SMES, IN_PASSING]
    assert neighbours(PASSAGES, asked, "Why?") == []
    assert neighbours(PASSAGES, Asked(QUESTION), "And for SMEs?") == []


@pytest.fixture
def handler() -> RagHandler:
    return RagHandler(Retriever(PASSAGES))


def test_a_follow_up_is_routed_as_the_question_it_stands_for(handler):
    routed = handler.route_follow_up("And for SMEs?", Asked(QUESTION, FINE))
    assert routed is not None
    assert routed.question == f"{QUESTION} And for SMEs?"
    first = routed.each[Source.REGULATION][0]
    assert first.passage is FOR_SMES and first.relevance >= QUOTED_RELEVANCE
    assert handler.reply("And for SMEs?", routed).passage is FOR_SMES


def test_a_fresh_question_or_one_about_films_is_no_follow_up(handler):
    asked = Asked(QUESTION, FINE)
    assert handler.route_follow_up("What is a deployer?", asked) is None
    assert handler.route_follow_up("And who directed that movie?", asked) is None


def test_the_router_answers_a_follow_up_from_the_documents(qa_graph, handler):
    router = Router(qa_graph, rag=handler, tag_style=FINAL_TAGS)
    conversation = Conversation()
    first = router.answer(QUESTION, conversation)
    assert first.endswith("\n(Regulation, Article 99(3))")
    assert conversation.last_asked == Asked(QUESTION, FINE)
    second = router.answer("And for SMEs?", conversation)
    assert second.startswith("[RAG] In the case of SMEs")
    assert second.endswith("\n(Regulation, Article 99(6))")
    # The next follow-up builds on the question as it was understood.
    assert conversation.last_asked.question == f"{QUESTION} And for SMEs?"


def test_without_a_question_before_it_a_follow_up_is_not_for_the_documents(qa_graph, handler):
    router = Router(qa_graph, rag=handler, tag_style=FINAL_TAGS)
    assert not router.answer("And for SMEs?", Conversation()).startswith("[RAG]")


def test_a_movie_question_after_the_documents_stays_a_movie_question(qa_graph, handler):
    router = Router(qa_graph, rag=handler, tag_style=FINAL_TAGS)
    conversation = Conversation()
    router.answer(QUESTION, conversation)
    reply = router.answer("Who directed Lost in Translation?", conversation)
    assert reply.startswith("[FACTUAL] ")
    assert conversation.last_asked is None
