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


PARITY = Passage(
    Source.SCRIPT,
    "Fairness in AI, p. 387",
    "Fairness and Transparency: Fairness in AI",
    "Demographic parity states that the prediction should be the same for both groups.",
)
ODDS = Passage(
    Source.SCRIPT,
    "Fairness in AI, p. 385",
    "Fairness and Transparency: Fairness in AI",
    "Equalized odds asks for equal rates in group 0 and group 1.",
)


class FakeRetriever:
    def __init__(self, regulation=(), encyclical=(), script=()):
        self.each = {
            Source.REGULATION: list(regulation),
            Source.ENCYCLICAL: list(encyclical),
            Source.SCRIPT: list(script),
        }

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


def test_a_figure_is_kept_as_the_passage_writes_it():
    # "35" and "3.5" are not figures of the passage, although their digits are in it.
    assert check_answer("Up to EUR 35 million or 7 %.", QUESTION, [FINE]) is not None
    assert check_answer("Up to EUR 3.5 million.", QUESTION, [FINE]) is not None
    # The grouping of the digits and the space before a percent sign do not matter.
    assert check_answer("Up to EUR 35,000,000 or 7%.", QUESTION, [FINE]) is None
    assert (
        check_answer("Up to EUR 35\u00a0000\u00a0000, under Article 5.", QUESTION, [FINE]) is None
    )
    retriever = FakeRetriever([Found(FINE, 0.9)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 35 million or 7% of turnover.")
    answer = RagAnswerer(retriever, model).answer(QUESTION)
    assert answer.path == "extract" and "35 000 000" in answer.text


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


def test_a_rejected_answer_from_a_weak_passage_is_not_quoted():
    # "Who is the pope?" finds a paragraph that names an earlier pope: quoting it would
    # answer the question wrongly.
    retriever = FakeRetriever([Found(FINE, 0.3)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 40 000 000.")
    assert RagAnswerer(retriever, model).answer(QUESTION).reply == NOT_FOUND_ANSWER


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


def test_the_course_script_answers_what_the_documents_do_not():
    retriever = FakeRetriever([Found(FINE, 0.01)], [Found(RARE_EARTHS, 0.02)], [Found(PARITY, 0.7)])
    model = FakeModel("Source: 1\nAnswer: The prediction is the same for both groups.")
    answer = RagAnswerer(retriever, model).answer("What is demographic parity?")
    assert answer.reply == (
        "The prediction is the same for both groups.\n(Course script, Fairness in AI, p. 387)"
    )
    # Only the script was shown to the model.
    assert len(model.prompts) == 1


def test_the_course_script_comes_after_both_documents():
    each = {
        Source.SCRIPT: [Found(PARITY, 0.9)],
        Source.ENCYCLICAL: [Found(RARE_EARTHS, 0.3)],
        Source.REGULATION: [Found(FINE, 0.3)],
    }
    assert documents_in_order(each)[-1] is Source.SCRIPT
    retriever = FakeRetriever(each[Source.REGULATION], each[Source.ENCYCLICAL], each[Source.SCRIPT])
    model = FakeModel("Source: 0", "Source: 0", "Source: 1\nAnswer: The same for both groups.")
    assert RagAnswerer(retriever, model).answer("What is parity?").passage is PARITY
    assert len(model.prompts) == 3


def test_the_script_does_not_answer_in_place_of_a_relevant_document():
    retriever = FakeRetriever([Found(FINE, 0.95)], script=[Found(PARITY, 0.9)])
    answer = RagAnswerer(retriever, FakeModel("Source: 0")).answer(QUESTION)
    assert answer.passage is FINE and answer.path == "extract"


def test_an_answer_that_says_there_is_none_is_not_an_answer():
    retriever = FakeRetriever(script=[Found(PARITY, 0.4)])
    model = FakeModel("Source: 1\nAnswer: The passages do not explicitly define the difference.")
    assert RagAnswerer(retriever, model).answer("What differs?").reply == NOT_FOUND_ANSWER


def test_a_figure_of_the_script_may_stand_in_a_neighbouring_passage():
    retriever = FakeRetriever(script=[Found(PARITY, 0.7), Found(ODDS, 0.6)])
    model = FakeModel("Source: 1\nAnswer: The same for group 0 and group 1.")
    assert RagAnswerer(retriever, model).answer("What is parity?").path == "model"
    # In the regulation, a figure has to stand in the passage cited.
    retriever = FakeRetriever([Found(OTHER_FINE, 0.9), Found(FINE, 0.8)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 35 000 000.")
    assert RagAnswerer(retriever, model).answer(QUESTION).path == "extract"


def test_without_a_relevant_document_the_best_one_is_tried():
    retriever = FakeRetriever([Found(FINE, 0.0)], [Found(RARE_EARTHS, 0.19)])
    model = FakeModel("Source: 1\nAnswer: Data are the new rare earths.")
    assert RagAnswerer(retriever, model).answer("What are data?").passage is RARE_EARTHS
    # The script is not tried on so little.
    retriever = FakeRetriever([Found(FINE, 0.1)], script=[Found(PARITY, 0.19)])
    model = FakeModel("Source: 1\nAnswer: Up to EUR 35 000 000.")
    assert RagAnswerer(retriever, model).answer(QUESTION).passage is FINE


def test_beside_a_clearly_relevant_passage_weak_ones_are_not_shown_to_the_model():
    found = [Found(FINE, 0.97), Found(OTHER_FINE, 0.6), Found(RARE_EARTHS, 0.3)]
    assert [item.passage for item in for_prompt(found)] == [FINE, OTHER_FINE]
    # Without a clear one, every passage found may hold the answer.
    found = [Found(FINE, 0.8), Found(OTHER_FINE, 0.2)]
    assert [item.passage for item in for_prompt(found)] == [FINE, OTHER_FINE]
