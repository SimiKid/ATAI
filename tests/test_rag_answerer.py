"""Tests for answering a question from the passages found for it."""

from atai_agent.llm import LanguageModelError
from atai_agent.rag.answerer import (
    ENCYCLICAL_MARGIN,
    NOT_FOUND_ANSWER,
    RagAnswerer,
    build_prompt,
    check_answer,
    documents_in_order,
    for_prompt,
)
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.retriever import Found

FINE = Passage(
    Source.REGULATION,
    "Article 99(3)",
    "Penalties",
    "Non-compliance with the prohibition of the AI practices referred to in Article 5 shall "
    "be subject to administrative fines of up to EUR 35 000 000 or up to 7 % of its total "
    "worldwide annual turnover. Member States shall notify the Commission.",
)
OTHER_FINE = Passage(
    Source.REGULATION,
    "Article 99(5)",
    "Penalties",
    "The supply of incorrect information shall be subject to fines of up to EUR 7 500 000.",
)
RECITAL = Passage(
    Source.REGULATION, "Recital 168", "Recitals", "Compliance should be enforceable by fines."
)
RARE_EARTHS = Passage(
    Source.ENCYCLICAL,
    "paragraph 178",
    "Breaking the chains of new forms of slavery",
    "Entire regions are subjected to a new mindset of extraction: that of health data and "
    "genetic maps. These have become the new rare earths of power.",
)


class FakeRetriever:
    def __init__(self, regulation=(), encyclical=()):
        self.each = {Source.REGULATION: list(regulation), Source.ENCYCLICAL: list(encyclical)}

    def search_each(self, question, limit=5):
        return self.each


class FakeModel:
    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, messages, max_new_tokens, reply_prefix="", stop=None):
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


QUESTION = "What is the maximum fine for prohibited AI practices?"


def test_the_model_answers_from_the_passage_it_names():
    retriever = FakeRetriever([Found(OTHER_FINE, 0.9), Found(FINE, 0.8)])
    model = FakeModel("Source: 2\nAnswer: Up to EUR 35 000 000 or 7 % of the turnover.")
    answer = RagAnswerer(retriever, model).answer(QUESTION)
    assert answer.passage is FINE and answer.path == "model"
    assert answer.reply == (
        "Up to EUR 35 000 000 or 7 % of the turnover.\n(Regulation, Article 99(3))"
    )
    # The passages are numbered in the prompt, under their titles.
    assert "[2] Penalties. Non-compliance" in model.prompts[0][-1]["content"]


def test_of_several_passages_named_the_one_the_answer_comes_from_is_cited():
    retriever = FakeRetriever([Found(OTHER_FINE, 0.9), Found(FINE, 0.8)])
    model = FakeModel("Source: 1, 2\nAnswer: Up to EUR 35 000 000 for prohibited practices.")
    assert RagAnswerer(retriever, model).answer(QUESTION).passage is FINE


def test_a_number_that_is_not_in_the_passage_is_not_said():
    retriever = FakeRetriever([Found(FINE, 0.9)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 40 000 000.")
    answer = RagAnswerer(retriever, model).answer(QUESTION)
    # The sentence of the passage is quoted instead.
    assert answer.path == "extract"
    assert answer.text.startswith("Non-compliance with the prohibition")
    assert "35 000 000" in answer.text and "notify" not in answer.text
    assert check_answer("Up to EUR 40 000 000.", QUESTION, [FINE]) is not None
    assert check_answer("Up to EUR 35 000 000.", QUESTION, [FINE]) is None


def test_an_answer_cut_off_by_the_token_limit_loses_its_last_sentence():
    retriever = FakeRetriever([Found(FINE, 0.9)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 35 000 000. Member States shall noti")
    assert RagAnswerer(retriever, model).answer(QUESTION).text == "Up to EUR 35 000 000."


def test_the_encyclical_answers_when_the_regulation_does_not():
    retriever = FakeRetriever([Found(FINE, 0.3)], [Found(RARE_EARTHS, 0.4)])
    model = FakeModel("Source: 0", "Source: 1\nAnswer: Health data and genetic maps.")
    answer = RagAnswerer(retriever, model).answer("Which data are the new rare earths?")
    assert answer.reply == "Health data and genetic maps.\n(Magnifica Humanitas, paragraph 178)"
    assert len(model.prompts) == 2


def test_the_encyclical_comes_first_when_it_fits_clearly_better():
    each = {
        Source.REGULATION: [Found(FINE, 0.1)],
        Source.ENCYCLICAL: [Found(RARE_EARTHS, 0.11 + ENCYCLICAL_MARGIN)],
    }
    assert documents_in_order(each) == [Source.ENCYCLICAL, Source.REGULATION]
    each[Source.ENCYCLICAL] = [Found(RARE_EARTHS, 0.2)]
    assert documents_in_order(each) == [Source.REGULATION, Source.ENCYCLICAL]
    assert documents_in_order({Source.REGULATION: [], Source.ENCYCLICAL: []}) == []


def test_nothing_found_is_said_politely():
    retriever = FakeRetriever([Found(FINE, 0.1)], [Found(RARE_EARTHS, 0.05)])
    # The second document is too far from the question to be tried.
    model = FakeModel("Source: 0")
    answer = RagAnswerer(retriever, model).answer("What is the price of bread?")
    assert answer.reply == NOT_FOUND_ANSWER and answer.passage is None
    assert RagAnswerer(FakeRetriever(), model).answer("anything").reply == NOT_FOUND_ANSWER


def test_a_very_relevant_passage_is_quoted_when_the_model_finds_no_answer():
    retriever = FakeRetriever([Found(FINE, 0.95)])
    answer = RagAnswerer(retriever, FakeModel("Source: 0")).answer(QUESTION)
    assert answer.path == "extract" and answer.passage is FINE


def test_without_the_model_or_when_it_fails_the_passage_is_quoted():
    retriever = FakeRetriever([Found(FINE, 0.4)])
    for model in (None, FakeModel(LanguageModelError("slow"))):
        answer = RagAnswerer(retriever, model).answer(QUESTION)
        assert answer.path == "extract"
        assert answer.reply.endswith("\n(Regulation, Article 99(3))")


def test_recitals_are_left_out_when_the_articles_suffice():
    found = [Found(FINE, 0.9), Found(RECITAL, 0.8), Found(OTHER_FINE, 0.7)]
    assert [item.passage for item in for_prompt(found)] == [FINE, OTHER_FINE]
    # A recital that is the best passage, or the only company of one article, stays.
    assert (
        for_prompt([Found(RECITAL, 0.9), Found(FINE, 0.8), Found(OTHER_FINE, 0.7)])[0].passage
        is RECITAL
    )
    assert len(for_prompt([Found(FINE, 0.9), Found(RECITAL, 0.8)])) == 2


def test_the_prompt_ends_with_the_passages_and_the_question():
    messages = build_prompt(QUESTION, [FINE])
    assert messages[0]["role"] == "system"
    assert messages[-1]["content"].endswith(f"Question: {QUESTION}")
    assert messages[-2]["content"] == "Source: 0"
