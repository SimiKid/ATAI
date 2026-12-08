from atai_agent.llm import LanguageModelError
from atai_agent.recommend.acts import ACTS, MAX_REPLY_CHARS, DialogueActReader, build_prompt

LAST_REPLY = (
    "[REC.] Here are three horror films: Sinister (2012), Us (2019) and Insidious (2010). "
    "Have you seen any of them?"
)


class FakeModel:
    """Answers with a fixed label and counts the calls."""

    name = "fake"

    def __init__(self, answer: str = "MORE") -> None:
        self.answer = answer
        self.calls = 0
        self.prompts = []

    def generate(self, messages, max_new_tokens, **options):
        self.calls += 1
        self.prompts.append(messages)
        return self.answer


class FailingModel:
    name = "failing"

    def generate(self, messages, max_new_tokens, **options):
        raise LanguageModelError("busy")


def test_a_label_stands_for_a_sentence_of_the_rules():
    reader = DialogueActReader(FakeModel("PICK 2"))
    assert reader.read("the middle one sounds fun", LAST_REPLY) == ACTS["PICK 2"]


def test_other_and_unknown_answers_leave_the_message_to_the_router():
    assert DialogueActReader(FakeModel("OTHER")).read("i had pizza", LAST_REPLY) is None
    assert DialogueActReader(FakeModel("I think MORE")).read("hm", LAST_REPLY) is None
    assert DialogueActReader(FailingModel()).read("none appeal", LAST_REPLY) is None


def test_the_same_answer_is_read_once():
    model = FakeModel("DONE")
    reader = DialogueActReader(model)
    reader.read("that's enough for today", LAST_REPLY)
    reader.read("that's enough for today", LAST_REPLY)
    assert model.calls == 1
    reader.read("I'm good for now", LAST_REPLY)
    assert model.calls == 2


def test_the_prompt_shows_the_reply_without_its_tags_and_cut():
    long_reply = LAST_REPLY + " More words." * 60
    task = build_prompt("none of those", long_reply)[-1]["content"]
    assert task.startswith("Chatbot: Here are three horror films")
    assert task.endswith("\nUser: none of those")
    assert len(task) < MAX_REPLY_CHARS + 40
