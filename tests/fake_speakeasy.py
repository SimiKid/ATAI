"""In-process stand-in for the Speakeasy server, used to test connection handling.

It implements the endpoints the course client library calls (login, logout, room
list, room state, posting, event stream) and lets a test break the connection in
the ways a real network does.
"""

import json
import queue
import select
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BOT_ALIAS = "bot"
HUMAN_ALIAS = "human"
# The real server answers longer messages with HTTP 400.
MAX_MESSAGE_LENGTH = 2000

_CLOSE = "close"
_RESET = "reset"
_STALL = "stall"


class FakeSpeakeasy:
    def __init__(self) -> None:
        self.sessions: set[str] = set()
        self.logins = 0
        self.stream_connections = 0
        self.rooms: dict[str, list[dict]] = {}
        self.posted: list[tuple[str, str]] = []
        self.unavailable = False
        # HTTP status returned for every posted message instead of accepting it.
        self.refuse_posts_with: int | None = None
        self.post_attempts = 0
        self._streams: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._released = threading.Event()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        self._released.set()
        self.drop_streams()
        self._httpd.shutdown()
        self._httpd.server_close()

    # --- actions of a test -------------------------------------------------------------

    def add_room(self, room_id: str) -> None:
        with self._lock:
            self.rooms[room_id] = []

    def send_message(
        self, room_id: str, text: str, author: str = HUMAN_ALIAS, push: bool = True
    ) -> None:
        """Store a chat message and push it to every open event stream.

        With ``push`` false the message is stored only, as if its event were lost.
        """
        with self._lock:
            messages = self.rooms.setdefault(room_id, [])
            message = {
                "timeStamp": int(time.time() * 1000),
                "authorAlias": author,
                "ordinal": len(messages),
                "message": text,
                "recipients": [],
            }
            messages.append(message)
            streams = list(self._streams) if push else []
        for stream in streams:
            stream.put(("MESSAGE", {**message, "roomId": room_id}))

    def send_event(self, name: str, data: dict) -> None:
        for stream in list(self._streams):
            stream.put((name, data))

    def drop_streams(self, abruptly: bool = False) -> None:
        """Close every open event stream, with a TCP reset if ``abruptly``."""
        for stream in list(self._streams):
            stream.put(_RESET if abruptly else _CLOSE)

    def stall_streams(self) -> None:
        """Keep every open event stream connected but stop sending anything on it."""
        for stream in list(self._streams):
            stream.put(_STALL)

    def expire_sessions(self) -> None:
        self.sessions.clear()

    def open_streams(self) -> int:
        return len(self._streams)

    def replies(self, room_id: str) -> list[str]:
        return [text for room, text in list(self.posted) if room == room_id]

    def wait_until(self, condition, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.02)
        return condition()

    # --- HTTP side ---------------------------------------------------------------------

    def _room_info(self, room_id: str) -> dict:
        return {
            "assignment": False,
            "formRef": "",
            "uid": room_id,
            "startTime": 0,
            "remainingTime": 600_000,
            "userAliases": [HUMAN_ALIAS, BOT_ALIAS],
            "alias": BOT_ALIAS,
            "prompt": "",
            "testerBotAlias": "",
            "markAsNoFeedback": False,
        }

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                pass

            def _json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _session_ok(self, query: dict) -> bool:
                return query.get("session", [""])[0] in server.sessions

            def do_POST(self) -> None:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if server.unavailable:
                    return self._json(503, {"description": "unavailable"})
                if url.path == "/api/login":
                    with server._lock:
                        server.logins += 1
                        token = f"session-{server.logins}"
                        server.sessions.add(token)
                    return self._json(
                        200,
                        {
                            "userDetails": {"id": "1", "username": BOT_ALIAS, "role": "BOT"},
                            "sessionToken": token,
                            "sessionId": token,
                            "startTime": 0,
                        },
                    )
                if url.path.startswith("/api/room/"):
                    if not self._session_ok(query):
                        return self._json(401, {"description": "unauthorized"})
                    room_id = url.path.removeprefix("/api/room/")
                    text = body.decode("utf-8")
                    with server._lock:
                        server.post_attempts += 1
                    if server.refuse_posts_with is not None:
                        return self._json(server.refuse_posts_with, {"description": "refused"})
                    if len(text) > MAX_MESSAGE_LENGTH:
                        return self._json(400, {"description": "message too long"})
                    server.posted.append((room_id, text))
                    server.send_message(room_id, text, author=BOT_ALIAS)
                    return self._json(200, {"description": "posted"})
                return self._json(404, {"description": "not found"})

            def do_GET(self) -> None:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if server.unavailable:
                    return self._json(503, {"description": "unavailable"})
                if url.path == "/sse/rooms":
                    return self._stream()
                if url.path == "/api/logout":
                    server.sessions.discard(query.get("session", [""])[0])
                    return self._json(200, {"description": "logged out"})
                if not self._session_ok(query):
                    return self._json(401, {"description": "unauthorized"})
                if url.path == "/api/rooms":
                    with server._lock:
                        rooms = [server._room_info(room_id) for room_id in server.rooms]
                    return self._json(200, {"rooms": rooms})
                if url.path.startswith("/api/room/"):
                    room_id = url.path.removeprefix("/api/room/")
                    with server._lock:
                        if room_id not in server.rooms:
                            return self._json(404, {"description": "no such room"})
                        messages = [{**m, "read": True} for m in server.rooms[room_id]]
                    return self._json(
                        200,
                        {"info": server._room_info(room_id), "messages": messages, "reactions": []},
                    )
                return self._json(404, {"description": "not found"})

            def _client_closed(self) -> bool:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if not readable:
                    return False
                try:
                    return self.connection.recv(1, socket.MSG_PEEK) == b""
                except OSError:
                    return True

            def _stream(self) -> None:
                cookie = self.headers.get("Cookie", "")
                if cookie.removeprefix("SESSIONID=") not in server.sessions:
                    return self._json(401, {"description": "unauthorized"})
                events: queue.Queue = queue.Queue()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with server._lock:
                    server._streams.append(events)
                    server.stream_connections += 1
                try:
                    while True:
                        try:
                            item = events.get(timeout=0.05)
                        except queue.Empty:
                            if self._client_closed():
                                return
                            continue
                        if item == _CLOSE:
                            return
                        if item == _RESET:
                            linger = struct.pack("ii", 1, 0)
                            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                            return
                        if item == _STALL:
                            with server._lock:
                                server._streams.remove(events)
                            server._released.wait()
                            return
                        name, data = item
                        self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    with server._lock:
                        if events in server._streams:
                            server._streams.remove(events)

        return Handler
