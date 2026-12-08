from atai_agent.llm import LanguageModelError
from atai_agent.recommend.wording import RecommendationWriter, check_rewrite, split_question

FILMS = ["The Banshees of Inisherin (2022)", "Seven Psychopaths (2012)"]
LIKED = ["In Bruges", "Three Billboards Outside Ebbing, Missouri"]
MESSAGE = "I liked In Bruges and Three Billboards Outside Ebbing, Missouri. Any ideas?"
BODY = (
    "You might enjoy Martin McDonagh's other films: The Banshees of Inisherin (2022) and "
    "Seven Psychopaths (2012)."
)
QUESTION = "Would you like more of his films, or other crime films from the United Kingdom?"
REWRITE = (
    "Since you liked In Bruges, Martin McDonagh's other films should suit you: The Banshees "
    "of Inisherin (2022) and Seven Psychopaths (2012)."
)


class FakeModel:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, messages, max_new_tokens, **options):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def check(text: str) -> str | None:
    return check_rewrite(text, BODY, FILMS, MESSAGE, LIKED)


def test_the_closing_question_is_kept_apart():
    assert split_question(f"{BODY} {QUESTION}") == (BODY, QUESTION)
    assert split_question(BODY) == (BODY, "")


def test_a_rewrite_that_only_rephrases_is_used():
    assert check(REWRITE) is None
    reply = RecommendationWriter(FakeModel(REWRITE)).write(
        f"{BODY} {QUESTION}", MESSAGE, FILMS, LIKED
    )
    # The question stays word for word: the user answers it by its options.
    assert reply == f"{REWRITE} {QUESTION}"


def test_a_rewrite_that_changes_the_films_is_refused():
    assert check("You might enjoy The Banshees of Inisherin (2022).") is not None
    assert check(
        "Try Seven Psychopaths (2012) and The Banshees of Inisherin (2022), by Martin McDonagh."
    ) == ("the films in another order")
    assert check(BODY.replace("(2012)", "(2013)")) is not None


def test_a_rewrite_that_adds_a_fact_is_refused():
    assert check(f"{BODY[:-1]}, both Oscar winners.") == "the word 'Oscar'"
    assert check(f"{BODY[:-1]}, two dark thrillers.") == "the word 'dark'"
    assert check(f"{BODY[:-1]}, from 2008 on.") == "the number 2008"
    assert check(f"{BODY[:-1]}. Have you seen them?") == "not a statement"
    assert check(BODY + " Really, you will love them." * 5) == "empty or too long"


def test_the_dialogue_sentence_stays_when_the_model_cannot_help():
    reply = f"{BODY} {QUESTION}"
    for model in (None, FakeModel(LanguageModelError("busy")), FakeModel("Watch Heat (1995).")):
        assert RecommendationWriter(model).write(reply, MESSAGE, FILMS, LIKED) == reply
    # A question that names a film is not split from the films it asks about.
    asked = f"{BODY} Have you seen Seven Psychopaths (2012)?"
    assert RecommendationWriter(FakeModel(REWRITE)).write(asked, MESSAGE, FILMS, LIKED) == asked
