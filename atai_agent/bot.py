"""Speakeasy connection and chatroom handling, built on the course client library."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from alive_progress import config_handler as progress_bar_config
from speakeasypy import Chatroom, EventType, Speakeasy

from atai_agent import config
from atai_agent.router import Router

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "Sorry, something went wrong on my side. Could you ask me that again?"
RECONNECT_DELAY_SECONDS = 5

# The client wraps its event loop in an alive_progress bar, which intercepts every
# write to the console and to logging handlers. That interception is not thread-safe
# and crashes the event loop when worker threads log concurrently, so it is disabled.
progress_bar_config.set_global(disable=True)


class Bot:
    """Listens to all chatrooms of the bot account and answers each message.

    The client library invokes callbacks sequentially from a single event loop, so
    answers are computed in a thread pool: a slow answer in one room does not
    delay the others. Any failure produces a fallback answer instead of a crash,
    and a lost connection is re-established automatically.
    """

    def __init__(self, router: Router) -> None:
        self.router = router
        self.executor = ThreadPoolExecutor(
            max_workers=config.MAX_WORKERS, thread_name_prefix="answer"
        )

    def run(self) -> None:
        """Connect and listen until the process is stopped."""
        while True:
            speakeasy = None
            try:
                speakeasy = self._connect()
                speakeasy.start_listening()
                logger.warning("Event stream ended, reconnecting.")
            except KeyboardInterrupt:
                break
            except Exception:
                logger.exception("Connection to Speakeasy failed.")
            self._logout(speakeasy)
            try:
                time.sleep(RECONNECT_DELAY_SECONDS)
            except KeyboardInterrupt:
                break
        logger.info("Stopped by user.")
        self._logout(speakeasy)
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _connect(self) -> Speakeasy:
        speakeasy = Speakeasy(
            host=config.SPEAKEASY_URL,
            username=config.SPEAKEASY_USERNAME,
            password=config.SPEAKEASY_PASSWORD,
            logger=logging.getLogger("speakeasy"),
        )
        speakeasy.login()
        speakeasy.register_callback(self._on_message, EventType.MESSAGE)
        return speakeasy

    @staticmethod
    def _logout(speakeasy: Speakeasy | None) -> None:
        if speakeasy is None:
            return
        try:
            speakeasy.logout()
        except Exception:
            logger.debug("Logout after a connection failure did not succeed.", exc_info=True)

    def _on_message(self, message: str, room: Chatroom) -> None:
        self.executor.submit(self._answer, message, room)

    def _answer(self, message: str, room: Chatroom) -> None:
        logger.info("Room %s | received: %r", room.room_id, message)
        started = time.perf_counter()
        try:
            reply = self.router.answer(message)
        except Exception:
            logger.exception("Room %s | answering failed.", room.room_id)
            reply = FALLBACK_ANSWER
        try:
            room.post_messages(reply)
            logger.info(
                "Room %s | replied in %.2fs: %r",
                room.room_id,
                time.perf_counter() - started,
                reply,
            )
        except Exception:
            logger.exception("Room %s | posting the reply failed.", room.room_id)
