"""Connection handling of the bot, tested against a local stand-in for Speakeasy.

The bot runs with the real course client library; only the server is replaced, so
that the tests can break the connection in different ways.
"""

import threading
import time

import pytest

from atai_agent import bot as bot_module
from atai_agent import config
from atai_agent.bot import Bot
from tests.fake_speakeasy import BOT_ALIAS, FakeSpeakeasy


class EchoRouter:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    def answer(self, message: str, conversation=None) -> str:
        time.sleep(self.delay)
        return f"answer to {message}"


@pytest.fixture
def server():
    server = FakeSpeakeasy()
    server.add_room("r1")
    yield server
    server.stop()


@pytest.fixture
def start_bot(server, monkeypatch):
    """Start a bot connected to the fake server; it is stopped after the test."""
    monkeypatch.setattr(config, "SPEAKEASY_URL", server.url)
    monkeypatch.setattr(config, "SPEAKEASY_USERNAME", BOT_ALIAS)
    monkeypatch.setattr(config, "SPEAKEASY_PASSWORD", "secret")
    monkeypatch.setattr(bot_module, "RECONNECT_DELAY_SECONDS", 0.1)
    monkeypatch.setattr(config, "CATCH_UP_INTERVAL_SECONDS", 0.5)
    started: list[tuple[Bot, threading.Thread]] = []

    def start(
        answer_delay: float = 0.0,
        idle_seconds: float = 30.0,
        router=None,
        on_first_login=None,
        wait_for_stream: bool = True,
    ) -> Bot:
        monkeypatch.setattr(config, "STREAM_IDLE_SECONDS", idle_seconds)
        bot = Bot(router or EchoRouter(answer_delay), on_first_login=on_first_login)
        thread = threading.Thread(target=bot.run, daemon=True)
        thread.start()
        started.append((bot, thread))
        if wait_for_stream:
            assert server.wait_until(lambda: server.open_streams() == 1), "bot did not connect"
        return bot

    yield start
    for bot, _ in started:
        bot.stop()
    server.drop_streams()
    for _, thread in started:
        thread.join(timeout=10)
        assert not thread.is_alive(), "bot did not stop"


def replies_to(server: FakeSpeakeasy, room_id: str, text: str) -> int:
    return server.replies(room_id).count(f"answer to {text}")


def assert_answered_once(server: FakeSpeakeasy, room_id: str, text: str) -> None:
    assert server.wait_until(lambda: replies_to(server, room_id, text) >= 1), (
        f"{text!r} was not answered"
    )
    time.sleep(0.3)
    assert replies_to(server, room_id, text) == 1, f"{text!r} was answered more than once"


def test_message_is_answered_once_and_own_replies_are_ignored(server, start_bot):
    start_bot()
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")
    assert server.replies("r1") == ["answer to q1"]
    assert server.logins == 1


@pytest.mark.parametrize("abruptly", [False, True], ids=["closed", "reset"])
def test_message_sent_around_a_dropped_stream_is_answered(server, start_bot, abruptly):
    start_bot()
    server.send_message("r1", "before")
    assert_answered_once(server, "r1", "before")

    server.drop_streams(abruptly=abruptly)
    server.send_message("r1", "during")
    assert_answered_once(server, "r1", "during")

    assert server.wait_until(lambda: server.open_streams() == 1)
    server.send_message("r1", "after")
    assert_answered_once(server, "r1", "after")
    assert server.logins == 2


def test_message_sent_during_a_server_outage_is_answered_afterwards(server, start_bot):
    start_bot()
    server.unavailable = True
    server.drop_streams()
    assert server.wait_until(lambda: server.open_streams() == 0)
    server.send_message("r1", "during")
    time.sleep(1.0)
    assert replies_to(server, "r1", "during") == 0
    server.unavailable = False
    assert_answered_once(server, "r1", "during")


def test_expired_session_is_replaced_even_if_the_stream_stays_open(server, start_bot):
    start_bot()
    server.expire_sessions()
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")
    assert server.logins == 2


def test_message_missing_from_an_open_stream_is_answered(server, start_bot):
    start_bot()
    server.send_message("r1", "pushed")
    assert_answered_once(server, "r1", "pushed")
    server.send_message("r1", "lost", push=False)
    assert_answered_once(server, "r1", "lost")
    server.send_message("r1", "after")
    assert_answered_once(server, "r1", "after")
    assert server.stream_connections == 1
    assert server.logins == 1


def test_stream_that_stays_open_but_silent_is_replaced(server, start_bot):
    start_bot(idle_seconds=1.0)
    server.stall_streams()
    server.send_message("r1", "during")
    assert_answered_once(server, "r1", "during")
    assert server.wait_until(lambda: server.stream_connections >= 2)


def test_first_messages_of_two_new_rooms_are_both_answered(server, start_bot):
    start_bot()
    server.send_message("new-a", "qa")
    time.sleep(0.3)
    server.send_message("new-b", "qb")
    assert_answered_once(server, "new-a", "qa")
    assert_answered_once(server, "new-b", "qb")
    assert server.logins == 1


def test_unexpected_events_do_not_stop_the_bot(server, start_bot):
    start_bot()
    for name, data in [
        ("ROOMS", {"rooms": []}),
        ("SOMETHING_NEW", {"x": 1}),
        ("MESSAGE", {"unexpected": True}),
    ]:
        server.send_event(name, data)
        time.sleep(0.3)
        assert server.wait_until(lambda: server.open_streams() == 1)
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")


def test_only_messages_without_a_reply_are_answered_at_startup(server, start_bot):
    server.send_message("r1", "old question")
    server.send_message("r1", "old answer", author=BOT_ALIAS)
    server.send_message("r1", "waiting 1")
    server.send_message("r1", "waiting 2")
    start_bot()
    assert_answered_once(server, "r1", "waiting 1")
    assert_answered_once(server, "r1", "waiting 2")
    assert replies_to(server, "r1", "old question") == 0


def test_answer_in_progress_during_a_reconnect_is_delivered_once(server, start_bot):
    start_bot(answer_delay=1.0)
    server.send_message("r1", "slow")
    time.sleep(0.2)
    server.drop_streams()
    assert server.wait_until(lambda: server.logins == 2)
    # The reconnect ended the session the answer started with, and its check for
    # missed messages saw the question still without a reply.
    assert_answered_once(server, "r1", "slow")


def test_reply_that_could_not_be_posted_is_retried_after_the_reconnect(server, start_bot):
    start_bot(answer_delay=0.5)
    server.send_message("r1", "q1")
    time.sleep(0.2)
    server.unavailable = True
    server.drop_streams()
    time.sleep(1.0)
    assert replies_to(server, "r1", "q1") == 0
    server.unavailable = False
    assert_answered_once(server, "r1", "q1")


def test_missed_message_is_found_even_if_a_later_reply_follows_it(server, start_bot):
    start_bot(answer_delay=1.0, idle_seconds=2.0)
    server.send_message("r1", "first")
    time.sleep(0.2)
    server.stall_streams()
    server.send_message("r1", "second")
    # The reply to "first" is posted after "second", which the bot has not seen yet.
    assert_answered_once(server, "r1", "first")
    assert_answered_once(server, "r1", "second")


class LongRouter:
    """Answers with 300 numbered rows, about 6000 characters."""

    def answer(self, message: str, conversation=None) -> str:
        return "\n".join(f"row {number:03d} of a long result" for number in range(300))


def test_long_reply_is_delivered_in_several_messages(server, start_bot):
    start_bot(router=LongRouter())
    server.send_message("r1", "q1")
    expected = LongRouter().answer("q1")
    assert server.wait_until(lambda: "\n".join(server.replies("r1")) == expected), (
        "the long reply did not arrive complete"
    )
    assert len(server.replies("r1")) > 1


def test_reply_refused_by_the_server_is_not_retried(server, start_bot):
    start_bot()
    server.refuse_posts_with = 400
    server.send_message("r1", "q1")
    assert server.wait_until(lambda: server.post_attempts == 1)
    # A reconnect runs the check for missed messages, which retries released replies.
    server.drop_streams()
    assert server.wait_until(lambda: server.logins == 2 and server.open_streams() == 1)
    time.sleep(0.5)
    assert server.post_attempts == 1


def test_idle_stream_is_reopened_without_logging_in_again(server, start_bot):
    start_bot(idle_seconds=1.0)
    server.stall_streams()
    assert server.wait_until(lambda: server.stream_connections >= 2 and server.open_streams() == 1)
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")
    assert server.logins == 1


def test_idle_stream_with_an_expired_session_logs_in_again(server, start_bot):
    start_bot(idle_seconds=1.0)
    server.expire_sessions()
    server.stall_streams()
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")
    assert server.logins == 2


def test_first_login_is_reported_once(server, start_bot):
    reports = []
    start_bot(on_first_login=reports.append)
    server.expire_sessions()
    server.send_message("r1", "q1")
    assert_answered_once(server, "r1", "q1")
    assert server.logins == 2
    assert reports == [True]


def test_failed_first_login_is_reported_and_the_bot_still_connects(server, start_bot):
    reports = []
    server.unavailable = True
    start_bot(on_first_login=reports.append, wait_for_stream=False)
    assert server.wait_until(lambda: reports == [False])
    server.unavailable = False
    assert server.wait_until(lambda: server.open_streams() == 1)
    assert reports == [False]
