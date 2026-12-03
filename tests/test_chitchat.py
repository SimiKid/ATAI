"""Tests for small talk written by the language model."""

import pytest

from atai_agent.conversation import Conversation
from atai_agent.handlers.chitchat import (
    GUIDANCE,
    SYSTEM_PROMPT,
    SmallTalkWriter,
    build_prompt,
    check_reply,
)
from atai_agent.handlers.smalltalk import _REPLIES, small_talk
from atai_agent.llm import LanguageModelError
from atai_agent.rag.followup import Asked
from atai_agent.router import Router

FIXED = "Hi! I am a movie chatbot."


class FakeModel:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, messages, max_new_tokens, reply_prefix="", stop=None):
        self.prompts.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_the_model_writes_the_reply():
    model = FakeModel("You're welcome! Happy to help anytime.")
    reply = SmallTalkWriter(model).write("thanks a lot", "thanks", FIXED)
    assert reply == "You're welcome! Happy to help anytime."
    prompt = model.prompts[0]
    assert prompt[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert prompt[-1]["content"].endswith("User: thanks a lot")


def test_an_introduction_ends_with_an_example_from_the_fixed_list():
    reply = SmallTalkWriter(FakeModel("Hello! Good to see you.")).write("Hi!", "greeting", FIXED)
    assert reply.startswith("Hello! Good to see you. ")
    assert reply.endswith("?") and "'" in reply


def test_the_tone_changes_from_reply_to_reply():
    model = FakeModel("Hello!")
    writer = SmallTalkWriter(model)
    writer.write("Hi!", "greeting", FIXED)
    writer.write("Hi!", "greeting", FIXED)
    first, second = (prompt[-1]["content"] for prompt in model.prompts)
    assert first != second


def test_the_prompt_says_what_the_turn_before_was_about():
    prompt = build_prompt("thanks", "thanks", "warm", "AI ethics and regulation")
    assert "The user just got an answer about: AI ethics and regulation" in prompt[-1]["content"]
    assert "just got an answer" not in build_prompt("thanks", "thanks", "warm")[-1]["content"]


@pytest.mark.parametrize(
    "reply",
    [
        # Knowledge of the model's own: a film, a person, a year.
        'You should watch "Inception", it is great.',
        "I love the films of Christopher Nolan.",
        "Have you seen Inception yet?",
        "I was built in 2026.",
        "I only speak English, but I can pretend to understand German.",
        "",
        "I can answer movie questions and",
        "Sure! " * 80,
    ],
)
def test_a_reply_that_cannot_be_trusted_is_replaced_by_the_fixed_one(reply):
    assert SmallTalkWriter(FakeModel(reply)).write("Hi!", "greeting", FIXED) == FIXED


def test_without_the_model_or_when_it_fails_the_fixed_reply_stands():
    assert SmallTalkWriter().write("Hi!", "greeting", FIXED) == FIXED
    failing = SmallTalkWriter(FakeModel(LanguageModelError("busy")))
    assert failing.write("Hi!", "greeting", FIXED) == FIXED
    # A kind the model has no guidance for.
    assert SmallTalkWriter(FakeModel("Hello!")).write("Pardon?", "repeat", FIXED) == FIXED


def test_what_a_reply_may_name():
    assert check_reply("I know the EU AI Act and Magnifica Humanitas.", "hi") is None
    # The name the user gave may come back.
    assert check_reply("Nice to meet you, Simone!", "my name is simone") is None
    assert check_reply("Nice to meet you, Simone!", "hello") == "the name 'Simone'"


def test_emojis_and_curly_apostrophes_are_cleaned():
    reply = SmallTalkWriter(FakeModel("I’m glad! 😀")).write("you are great", "praise", FIXED)
    assert reply == "I'm glad!"


def test_every_kind_of_small_talk_but_repeat_has_guidance():
    assert set(_REPLIES) - set(GUIDANCE) == {"repeat"}
    assert small_talk("Hello!").kind == "greeting"


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("I'm really tired today", "mood"),
        ("I had a rough day", "mood"),
        ("Nice to meet you!", "meeting"),
        ("My name is Simone", "name"),
        ("How old are you?", "personal"),
        ("Do you have feelings?", "personal"),
    ],
)
def test_talk_about_the_user_and_the_bot_is_small_talk(message, kind):
    assert small_talk(message).kind == kind


def test_the_router_words_small_talk_with_the_model(qa_graph):
    router = Router(qa_graph)
    router.small_talk = SmallTalkWriter(FakeModel("You're welcome! Ask me anything else."))
    assert router.answer("Thanks!") == "[safe_in_scope] You're welcome! Ask me anything else."


def test_the_router_tells_the_model_what_was_talked_about(qa_graph):
    router = Router(qa_graph)
    model = FakeModel("You're welcome!")
    router.small_talk = SmallTalkWriter(model)
    conversation = Conversation()
    router.answer("Who directed Lost in Translation?", conversation)
    router.answer("Thanks!", conversation)
    assert "just got an answer about: movies" in model.prompts[-1][-1]["content"]


def test_a_model_of_its_own_for_small_talk_stays(qa_graph):
    router = Router(qa_graph)
    own = FakeModel("Hello!")
    router.use_small_talk_model(own)
    router.use_language_model(FakeModel("Hello there!"))
    assert router.small_talk.model is own
    assert Asked("q").passage is None


def test_only_the_reaction_is_kept_for_a_message_the_bot_has_no_answer_for():
    model = FakeModel("Oh, that sounds stressful. If you need help studying, feel free to ask.")
    reply = SmallTalkWriter(model).write("I have an exam tomorrow", "other", FIXED)
    assert reply.startswith("Oh, that sounds stressful. ")
    assert "studying" not in reply and reply.endswith("?")


def test_a_reaction_of_one_word_keeps_the_next_sentence():
    model = FakeModel("Oops! That must be annoying. Can I help?")
    reply = SmallTalkWriter(model).write("my cat is on my keyboard", "other", FIXED)
    assert reply.startswith("Oops! That must be annoying. ") and "Can I help" not in reply


def test_the_router_answers_chat_that_names_nothing_as_small_talk(qa_graph):
    router = Router(qa_graph, tag_style="final")
    router.small_talk = SmallTalkWriter(FakeModel("Pizza sounds delicious!"))
    reply = router.answer("i like pizza", Conversation())
    assert reply.startswith("Pizza sounds delicious! ")
    # A movie question about a title the graph lacks still asks for the title.
    reply = router.answer("when was Blorptastic released?", Conversation())
    assert reply.startswith("[FACTUAL] Sorry, I don't know which movie")
