"""Speakeasy connection and chatroom handling, built on the course client library."""

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import requests
import sseclient
import urllib3
from alive_progress import config_handler as progress_bar_config
from openapi.exceptions import NotFoundException, UnauthorizedException
from openapi.models.chat_room_info import ChatRoomInfo
from openapi.models.rest_chat_message import RestChatMessage
from speakeasypy import Chatroom, EventType, Speakeasy

from atai_agent import config
from atai_agent.conversation import ConversationStore
from atai_agent.router import Router

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "Sorry, something went wrong on my side. Could you ask me that again?"
RECONNECT_DELAY_SECONDS = 5
# A connection that lasted at least this long is re-established without the delay.
STABLE_CONNECTION_SECONDS = 30
CONNECT_TIMEOUT_SECONDS = 10
# The client refreshes its room list at most once per second.
ROOM_LIST_INTERVAL_SECONDS = 1.0
ROOM_LOOKUP_SECONDS = 5
# Total number of attempts to post a reply.
MAX_POST_ATTEMPTS = 3
# Speakeasy refuses messages longer than 2000 characters (HTTP 400, tested live).
# Measuring in UTF-8 bytes keeps every message under the limit however the server
# counts characters.
MAX_MESSAGE_BYTES = 2000

_TIMEOUTS = (TimeoutError, requests.exceptions.Timeout, urllib3.exceptions.TimeoutError)

# Identifies a chat message: room id and position of the message in the room.
type MessageKey = tuple[str, int]

# The client wraps its event loop in an alive_progress bar, which intercepts every
# write to the console and to logging handlers. That interception is not thread-safe
# and crashes the event loop when worker threads log concurrently, so it is disabled.
progress_bar_config.set_global(disable=True)


def split_message(text: str, limit: int = MAX_MESSAGE_BYTES) -> list[str]:
    """Split a reply into messages of at most ``limit`` UTF-8 bytes.

    Messages are cut at line breaks, so a result row is never split across two
    messages; only a single line longer than the limit is cut inside the line.
    """
    messages: list[str] = []
    current = ""
    for line in text.split("\n"):
        for piece in _line_pieces(line, limit):
            candidate = f"{current}\n{piece}" if current else piece
            if len(candidate.encode("utf-8")) <= limit:
                current = candidate
            else:
                messages.append(current)
                current = piece
    if current or not messages:
        messages.append(current)
    return messages


def _line_pieces(line: str, limit: int) -> list[str]:
    pieces = []
    while len(line.encode("utf-8")) > limit:
        # Cutting the encoded line can split a multi-byte character; dropping the
        # incomplete tail keeps the piece valid and under the limit.
        piece = line.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
        pieces.append(piece)
        line = line[len(piece) :]
    pieces.append(line)
    return pieces


def _is_refusal(error: Exception) -> bool:
    """Whether the server refused the reply itself, so sending it again cannot help.

    Expired sessions (401) are handled by logging in again, and timeouts (408), rate
    limits (429), server errors (5xx) and network failures are worth a retry.
    """
    if isinstance(error, NotFoundException):
        return True
    response = getattr(error, "response", None)
    if isinstance(error, requests.HTTPError) and response is not None:
        return 400 <= response.status_code < 500 and response.status_code not in (401, 408, 429)
    return False


class _StreamIdle(Exception):
    """No data arrived on the event stream within the idle limit."""


class _EventStream(sseclient.SSEClient):
    """Event stream that ends when its connection does.

    The base class reconnects silently after a pause, so messages sent during the
    pause would be lost unnoticed. Ending the stream hands the reconnect to the
    bot, which also looks for the messages it missed.
    """

    class _Closed(Exception):
        pass

    _opened = False
    current: sseclient.Event | None = None

    def _connect(self) -> None:
        if self._opened:
            # The base class is trying to reconnect after the connection ended.
            raise self._Closed
        self._opened = True
        super()._connect()

    def __next__(self) -> sseclient.Event:
        try:
            # Kept so that the message callback can identify the message it is called for.
            self.current = super().__next__()
        except self._Closed:
            raise StopIteration from None
        return self.current

    def close(self) -> None:
        self.resp.close()


class _Client(Speakeasy):
    """Course client with the adjustments needed for a long unattended run."""

    def _connect_to_sse(self) -> _EventStream:
        # The read timeout turns a connection that is open but silent into an error.
        return _EventStream(
            f"{self.config.host}/sse/rooms",
            cookies={"SESSIONID": self.session_token},
            retry=0,
            timeout=(CONNECT_TIMEOUT_SECONDS, config.STREAM_IDLE_SECONDS),
        )

    def _get_cached_chatroom(self, room_id: str, _tries: int = 0) -> Chatroom:
        # The base method gives up after 0.3 seconds, which is shorter than the interval
        # at which the room list may be refreshed. The first message of a new room
        # could therefore end the event loop, so the lookup waits for the next refresh.
        deadline = time.monotonic() + ROOM_LOOKUP_SECONDS
        while room_id not in self._chatrooms_dict:
            self.get_rooms(active=False)
            if room_id in self._chatrooms_dict:
                break
            if time.monotonic() > deadline:
                raise ValueError(f"Chatroom {room_id} is not in the room list.")
            time.sleep(ROOM_LIST_INTERVAL_SECONDS)
        return self._chatrooms_dict[room_id]

    def current_message_key(self, room: Chatroom) -> MessageKey | None:
        """Key of the message whose event is being dispatched to the callbacks."""
        event = getattr(self.sse_client, "current", None)
        if event is None:
            return None
        try:
            data = json.loads(event.data)
            if data["roomId"] == room.room_id:
                return room.room_id, int(data["ordinal"])
        except (KeyError, TypeError, ValueError):
            pass
        return None


class Bot:
    """Listens to all chatrooms of the bot account and answers each message.

    The client library invokes callbacks sequentially from a single event loop, so
    answers are computed in a thread pool: a slow answer in one room does not
    delay the others. Any failure produces a fallback answer instead of a crash.

    A lost or silent connection is re-established automatically. The event stream
    only carries messages sent while it is open, and an open stream can still skip a
    message, so the active rooms are checked for messages without a reply after
    every (re)connect and periodically while the stream is open.
    """

    def __init__(
        self, router: Router, on_first_login: Callable[[bool], None] | None = None
    ) -> None:
        self.router = router
        # What each room said so far, for follow-up questions and multi-turn dialogues.
        self.conversations = ConversationStore()
        # Called once, with whether it succeeded, when the first login attempt is over.
        self._on_first_login = on_first_login
        self.executor = ThreadPoolExecutor(
            max_workers=config.MAX_WORKERS, thread_name_prefix="answer"
        )
        self._client = _Client(
            host=config.SPEAKEASY_URL,
            username=config.SPEAKEASY_USERNAME,
            password=config.SPEAKEASY_PASSWORD,
            logger=logging.getLogger("speakeasy"),
        )
        self._client.register_callback(self._on_message, EventType.MESSAGE)
        self._session_lock = threading.Lock()
        self._stopping = threading.Event()
        # Messages taken for answering. A message can reach the bot twice, through the
        # event stream and through the check for missed messages.
        self._taken: set[MessageKey] = set()
        # Messages are taken from the event loop and from the periodic check.
        self._taken_lock = threading.Lock()
        self._post_failures: Counter[MessageKey] = Counter()
        # Per room, the position up to which messages are history from before this
        # process and are left alone.
        self._history_end: dict[str, int] = {}
        # Rooms that existed when the bot started; None until they were listed once.
        self._rooms_at_start: set[str] | None = None
        # Set after a stream went idle: the server sends nothing while no one chats, so
        # the session is most likely still valid and only the stream is reopened.
        self._keep_session = False

    def run(self) -> None:
        """Connect and listen until the process is stopped."""
        while not self._stopping.is_set():
            started = time.monotonic()
            try:
                self._listen()
                logger.warning("Event stream ended, reconnecting.")
            except KeyboardInterrupt:
                break
            except _StreamIdle:
                logger.info(
                    "No data on the event stream for %.0fs, reopening it.",
                    config.STREAM_IDLE_SECONDS,
                )
                self._keep_session = True
            except Exception:
                logger.exception("Connection to Speakeasy failed.")
            if time.monotonic() - started >= STABLE_CONNECTION_SECONDS:
                continue
            try:
                self._stopping.wait(RECONNECT_DELAY_SECONDS)
            except KeyboardInterrupt:
                break
        logger.info("Stopped.")
        self._logout()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def stop(self) -> None:
        """Make ``run`` return once the current event stream ends."""
        self._stopping.set()

    def _listen(self) -> None:
        with self._session_lock:
            # If a kept session has expired, opening the stream fails and the next
            # attempt logs in again.
            if not (self._keep_session and self._client.session_token):
                self._logout()
                try:
                    self._client.login()
                finally:
                    self._first_login_over()
        self._keep_session = False
        # The stream is opened before the check for missed messages, so that no message
        # falls between the two. The client then listens on this stream.
        stream = self._client._connect_to_sse()
        self._client.sse_client = stream
        stop_catch_up = threading.Event()
        try:
            self._catch_up()
            threading.Thread(
                target=self._catch_up_periodically,
                args=(stop_catch_up,),
                name="catch-up",
                daemon=True,
            ).start()
            self._client.start_listening()
        except _TIMEOUTS as error:
            raise _StreamIdle from error
        finally:
            stop_catch_up.set()
            # Closed on every exit: after a failure while handling an event the
            # connection is still open and the server would keep sending to it.
            stream.close()

    def _first_login_over(self) -> None:
        callback, self._on_first_login = self._on_first_login, None
        if callback is None:
            return
        try:
            callback(bool(self._client.session_token))
        except Exception:
            logger.exception("The first-login callback failed.")

    def _logout(self) -> None:
        if not self._client.session_token:
            return
        try:
            self._client.logout()
        except Exception:
            logger.debug("Logout failed.", exc_info=True)

    def _catch_up_periodically(self, stop: threading.Event) -> None:
        """Run the check for missed messages until ``stop`` is set."""
        while not stop.wait(config.CATCH_UP_INTERVAL_SECONDS):
            try:
                self._catch_up()
            except Exception:
                logger.exception("The periodic check for missed messages failed.")

    def _catch_up(self) -> None:
        """Answer messages of the active rooms that have not been taken yet.

        A failure here must not keep the bot from listening, so it is only logged.
        """
        session = self._client.session_token
        try:
            rooms = self._client.chat_api.get_api_rooms(session=session).rooms
        except Exception:
            logger.exception("Could not list the chatrooms to look for missed messages.")
            return
        for info in rooms:
            if info.remaining_time <= 0 or not info.alias:
                continue
            try:
                state = self._client.chat_api.get_api_room_by_room_id(
                    room_id=info.uid, session=session, since=-1
                )
                missed = self._unanswered(info, state.messages)
                if not missed:
                    continue
                room = self._client._get_cached_chatroom(info.uid)
                # A room known from before a reconnect still holds the previous session.
                room.session_token = session
                for message in missed:
                    logger.info("Room %s | found a message without a reply.", info.uid)
                    self._submit(message.message, room, (info.uid, message.ordinal))
            except Exception:
                logger.exception("Room %s | could not look for missed messages.", info.uid)
        if self._rooms_at_start is None:
            self._rooms_at_start = {info.uid for info in rooms}

    def _unanswered(
        self, info: ChatRoomInfo, messages: list[RestChatMessage]
    ) -> list[RestChatMessage]:
        """Messages of the chat partner that this process has not taken yet.

        Every message taken since the start is known by its position. For a room that
        already existed at the start, the messages up to the last reply found there
        are treated as history: they were answered, or missed, by an earlier run.
        """
        messages = sorted(messages, key=lambda m: m.ordinal)
        if info.uid not in self._history_end:
            existed_at_start = self._rooms_at_start is None or info.uid in self._rooms_at_start
            replies = [m.ordinal for m in messages if m.author_alias == info.alias]
            self._history_end[info.uid] = max(replies, default=-1) if existed_at_start else -1
        history_end = self._history_end[info.uid]
        return [
            m
            for m in messages
            if m.author_alias != info.alias
            and m.ordinal > history_end
            and (info.uid, m.ordinal) not in self._taken
        ]

    def _on_message(self, message: str, room: Chatroom) -> None:
        self._submit(message, room, self._client.current_message_key(room))

    def _submit(self, message: str, room: Chatroom, key: MessageKey | None) -> None:
        if key is not None:
            with self._taken_lock:
                if key in self._taken:
                    return
                self._taken.add(key)
        self.executor.submit(self._answer, message, room, key)

    def _answer(self, message: str, room: Chatroom, key: MessageKey | None = None) -> None:
        logger.info("Room %s | received: %r", room.room_id, message)
        started = time.perf_counter()
        try:
            with self.conversations.open(room.room_id) as conversation:
                reply = self.router.answer(message, conversation)
        except Exception:
            logger.exception("Room %s | answering failed.", room.room_id)
            reply = FALLBACK_ANSWER
        try:
            messages = split_message(reply)
            for message_part in messages:
                self._post(room, message_part)
            logger.info(
                "Room %s | replied in %.2fs (%d message%s): %r",
                room.room_id,
                time.perf_counter() - started,
                len(messages),
                "" if len(messages) == 1 else "s",
                reply,
            )
        except Exception as error:
            if _is_refusal(error):
                # The message stays taken, so the check for missed messages skips it.
                logger.exception(
                    "Room %s | the server refused the reply; not retrying.", room.room_id
                )
                return
            logger.exception("Room %s | posting the reply failed.", room.room_id)
            if key is not None:
                self._post_failures[key] += 1
                if self._post_failures[key] < MAX_POST_ATTEMPTS:
                    # Released, so that the next check for missed messages retries it.
                    self._taken.discard(key)

    def _post(self, room: Chatroom, reply: str) -> None:
        try:
            room.post_messages(reply)
        except UnauthorizedException:
            # The session this room object was created with has ended: it expired, or
            # the bot reconnected while the answer was being computed.
            room.session_token = self._current_session(expired=room.session_token)
            room.post_messages(reply)

    def _current_session(self, expired: str | None) -> str:
        """Return a session other than ``expired``, logging in again if there is none."""
        with self._session_lock:
            token = self._client.session_token
            if not token or token == expired:
                token = self._client.login()
            return token
