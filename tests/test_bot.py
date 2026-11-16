import pytest

from atai_agent.bot import FALLBACK_ANSWER, MAX_MESSAGE_BYTES, Bot, split_message


class FakeRoom:
    room_id = "test-room"

    def __init__(self):
        self.posted = []

    def post_messages(self, message):
        self.posted.append(message)


class FailingRouter:
    def answer(self, message, conversation=None):
        raise RuntimeError("boom")


def test_router_failure_produces_fallback_answer():
    room = FakeRoom()
    Bot(FailingRouter())._answer("hello", room)
    assert room.posted == [FALLBACK_ANSWER]


def test_short_reply_is_kept_as_one_message():
    assert split_message("Lloyd Bentsen (Q455401)\nHarry S. Truman (Q11613)") == [
        "Lloyd Bentsen (Q455401)\nHarry S. Truman (Q11613)"
    ]


def test_reply_at_exactly_the_limit_is_kept_as_one_message():
    text = "x" * MAX_MESSAGE_BYTES
    assert split_message(text) == [text]


def test_long_reply_is_split_at_line_breaks():
    lines = [f"Movie number {number} (Q{number})" for number in range(200)]
    messages = split_message("\n".join(lines), limit=500)
    assert len(messages) > 1
    assert all(len(message.encode("utf-8")) <= 500 for message in messages)
    # Every row stays whole and the order is kept.
    assert [line for message in messages for line in message.split("\n")] == lines


@pytest.mark.parametrize("character", ["a", "é", "–", "🎬"])
def test_single_line_longer_than_the_limit_is_cut_without_breaking_characters(character):
    line = character * 1000
    messages = split_message(line, limit=301)
    assert "".join(messages) == line
    assert all(len(message.encode("utf-8")) <= 301 for message in messages)
