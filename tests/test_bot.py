from atai_agent.bot import FALLBACK_ANSWER, Bot


class FakeRoom:
    room_id = "test-room"

    def __init__(self):
        self.posted = []

    def post_messages(self, message):
        self.posted.append(message)


class FailingRouter:
    def answer(self, message):
        raise RuntimeError("boom")


def test_router_failure_produces_fallback_answer():
    room = FakeRoom()
    Bot(FailingRouter())._answer("hello", room)
    assert room.posted == [FALLBACK_ANSWER]
