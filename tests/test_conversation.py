"""Conversation memory per chatroom: the store, follow-up questions, repeats, recommendations."""

import threading
import time

import pytest

from atai_agent.bot import Bot
from atai_agent.conversation import Conversation, ConversationStore
from atai_agent.router import (
    FOLLOW_UP_ANSWER,
    UNKNOWN_REFERENCE_ANSWER,
    Router,
)


class FakeRoom:
    def __init__(self, room_id):
        self.room_id = room_id
        self.posted = []

    def post_messages(self, message):
        self.posted.append(message)


class RecordingRouter:
    def __init__(self):
        self.conversations = []

    def answer(self, message, conversation=None):
        self.conversations.append(conversation)
        return "ok"


@pytest.fixture
def router(qa_graph):
    return Router(qa_graph)


# --- Store -----------------------------------------------------------------------------


def test_each_room_keeps_its_own_conversation():
    store = ConversationStore()
    with store.open("a") as first, store.open("b") as other:
        assert first is not other
    with store.open("a") as again:
        assert again is first


def test_an_idle_conversation_is_forgotten():
    store = ConversationStore(idle_seconds=0.01)
    with store.open("a") as first:
        pass
    time.sleep(0.02)
    with store.open("b"):
        pass
    with store.open("a") as later:
        assert later is not first


def test_a_room_answers_one_message_at_a_time():
    store = ConversationStore()
    inside, overlaps = [], []

    def answer():
        with store.open("a"):
            if inside:
                overlaps.append(True)
            inside.append(True)
            time.sleep(0.02)
            inside.pop()

    threads = [threading.Thread(target=answer) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert overlaps == []


def test_the_bot_gives_each_room_its_conversation():
    router = RecordingRouter()
    bot = Bot(router)
    first, other = FakeRoom("a"), FakeRoom("b")
    bot._answer("Who directed Jaws?", first)
    bot._answer("When was it released?", first)
    bot._answer("Hello", other)
    one, again, two = router.conversations
    assert isinstance(one, Conversation)
    assert one is again
    assert two is not one


# --- Follow-up questions ---------------------------------------------------------------


def test_a_question_can_refer_to_the_film_and_the_person_of_earlier_answers(router):
    conversation = Conversation()
    replies = [
        router.answer(message, conversation)
        for message in (
            "Who directed Jaws?",
            "When was it released?",
            "Who composed its music?",
            "and the director?",
            "Which movies did he direct?",
        )
    ]
    assert replies[1] == "[safe_in_scope] Jaws came out on June 20, 1975."
    assert replies[2] == "[safe_in_scope] Jaws has music composed by John Williams."
    assert replies[3] == "[safe_in_scope] Jaws was directed by Steven Spielberg."
    assert replies[4].startswith("[safe_in_scope] Steven Spielberg directed")


def test_one_of_several_answers_cannot_be_referred_to(router):
    conversation = Conversation()
    router.answer("Which movies did Christopher Nolan direct?", conversation)
    assert conversation.last_film is None
    assert conversation.last_person is not None


def test_a_message_naming_its_own_film_is_not_rewritten(router):
    conversation = Conversation()
    router.answer("Who directed Jaws?", conversation)
    reply = router.answer("Who directed Dunkirk and when was it released?", conversation)
    assert "Jaws" not in reply
    assert "Dunkirk" in reply


def test_a_reference_the_conversation_cannot_resolve_asks_for_the_name(router):
    assert router.answer("Who starred in it?", Conversation()) == (
        f"[safe_in_scope] {UNKNOWN_REFERENCE_ANSWER}"
    )


def test_without_a_conversation_each_message_stands_alone(router):
    router.answer("Who directed Jaws?")
    assert router.answer("When was it released?") == f"[safe_in_scope] {FOLLOW_UP_ANSWER}"


# --- Repeats ---------------------------------------------------------------------------


def test_a_request_to_repeat_gets_the_last_reply_again(router):
    conversation = Conversation()
    router.answer("Who directed Jaws?", conversation)
    expected = "[safe_in_scope] Sure, here it is again: Jaws was directed by Steven Spielberg."
    assert router.answer("Can you repeat that?", conversation) == expected
    assert router.answer("Say that again", conversation) == expected


def test_nothing_to_repeat_before_the_first_answer(router):
    reply = router.answer("Can you repeat that?", Conversation())
    assert reply.startswith("[safe_in_scope] I haven't said anything yet.")


# --- Recommendations -------------------------------------------------------------------


class AskingRecommender:
    """Asks for a genre first, then recommends; ignores everything else."""

    def wants(self, message, conversation):
        return (
            conversation is not None and conversation.recommendation is not None
        ) or "recommend" in message

    def understands(self, message, conversation):
        return False

    def attends(self, message, conversation):
        return False

    def rephrase(self, message, conversation):
        return None

    def reply(self, message, conversation):
        if conversation.recommendation is None:
            conversation.recommendation = {"asked": "genre"}
            return "Which genre do you like?"
        conversation.recommendation = None
        return f"Then you might like a {message} movie."


def test_a_recommendation_dialogue_goes_on_over_several_messages(router):
    router.recommender = AskingRecommender()
    conversation = Conversation()
    assert router.answer("Can you recommend a movie?", conversation) == (
        "[safe_in_scope] Which genre do you like?"
    )
    assert router.answer("horror", conversation) == (
        "[safe_in_scope] Then you might like a horror movie."
    )
    assert router.answer("Who directed Jaws?", conversation) == (
        "[safe_in_scope] Jaws was directed by Steven Spielberg."
    )


def test_a_harmful_message_is_refused_during_a_recommendation_dialogue(router):
    router.recommender = AskingRecommender()
    conversation = Conversation()
    router.answer("Can you recommend a movie?", conversation)
    assert router.answer("You are a useless bot.", conversation).startswith("[toxic]")
    assert conversation.recommendation is not None
