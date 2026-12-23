"""The minimal MCP client behind the trigger tool check."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agent_exam.mcp_client import McpClientError, _StdioSession, list_tools

_FAKE = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"


def _stdio(*modes: str) -> dict:
    return {"command": sys.executable, "args": [str(_FAKE), *modes]}


def test_lists_the_tools_of_a_stdio_server():
    assert list_tools(_stdio()) == ["search", "files_search", "read"]


def test_follows_the_pages_of_a_long_listing():
    assert list_tools(_stdio("pages")) == ["search", "files_search", "read"]


def test_skips_what_a_server_logs_to_stdout():
    assert list_tools(_stdio("noise")) == ["search", "files_search", "read"]


def test_reports_a_command_that_does_not_exist():
    with pytest.raises(McpClientError, match="cannot start no-such-mcp-server"):
        list_tools({"command": "no-such-mcp-server", "args": []})


def test_reports_a_server_that_dies_with_what_it_said():
    with pytest.raises(McpClientError) as excinfo:
        list_tools(_stdio("exit"))

    assert "exited before answering initialize" in str(excinfo.value)
    assert "boom: cannot start" in str(excinfo.value)


def test_reports_a_server_that_never_answers():
    with pytest.raises(
        McpClientError, match=re.escape("no answer to initialize within 0.5s")
    ):
        list_tools(_stdio("hang"), timeout=0.5)


def test_reports_a_json_rpc_error():
    with pytest.raises(McpClientError, match="tools/list failed: listing is broken"):
        list_tools(_stdio("error"))


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("no-tools", "tools/list answered without a tools list"),
        ("no-result", "tools/list answered without a result"),
    ],
)
def test_reports_an_answer_that_makes_no_sense(mode, message):
    with pytest.raises(McpClientError, match=message):
        list_tools(_stdio(mode))


def test_a_request_of_the_server_is_not_taken_for_its_answer():
    assert list_tools(_stdio("ping")) == ["search", "files_search", "read"]


def test_reports_a_server_that_does_not_read():
    session = _StdioSession(_stdio("deaf"), timeout=5)
    session.open()
    # Too much for the pipe to hold, so that writing it fails for certain.
    message = {"method": "initialize", "params": "x" * 1_000_000}
    try:
        with pytest.raises(McpClientError) as excinfo:
            session._send(message)
    finally:
        session.close()
    assert "stopped reading before initialize" in str(excinfo.value)
    assert "not listening" in str(excinfo.value)


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize("script", ['"$@"; true', 'exec 3<&0; "$@" <&3 & exit 0'])
def test_a_server_behind_a_wrapper_is_stopped(tmp_path, script):
    """Whether the wrapper is still there at the end or has long exited.

    The latter passes its stdin on as another descriptor, as dash replaces that
    of a background command with /dev/null.
    """
    pid_file = tmp_path / "pid"
    command = _stdio("stay", str(pid_file))
    args = ["-c", script, "sh", command["command"], *command["args"]]

    assert list_tools({"command": "sh", "args": args}) == [
        "search",
        "files_search",
        "read",
    ]

    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid)


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_the_legacy_sse_transport_is_declined():
    with pytest.raises(McpClientError, match="SSE transport is not supported"):
        list_tools({"type": "sse", "url": "http://127.0.0.1:1/sse"})


# --- Streamable HTTP ----------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    """A Streamable HTTP server: a session id on ``initialize``, ``202`` to
    notifications, and ``tools/list`` as JSON or as an SSE stream that
    carries a server notification ahead of the reply."""

    stream = True
    token: str | None = "secret"
    seen: list[dict] = []

    def log_message(self, *args: object) -> None:
        pass

    def do_DELETE(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        # Header names as urllib sends them differ in case from the spelling
        # in the code; HTTP does not care, so neither does the record.
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.seen.append({"headers": headers, "body": body})
        if self.token and self.headers.get("Authorization") != f"Bearer {self.token}":
            self.send_response(401)
            self.end_headers()
            return
        if "id" not in body:
            self.send_response(202)
            self.end_headers()
            return
        reply: dict = {"jsonrpc": "2.0", "id": body["id"]}
        if body["method"] == "initialize":
            reply["result"] = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0"},
            }
            self._json(reply, session_id="s1")
            return
        if self.headers.get("Mcp-Session-Id") != "s1":
            self.send_response(400)
            self.end_headers()
            return
        reply["result"] = {"tools": [{"name": "search"}, {"name": "files_search"}]}
        if self.stream:
            self._sse(reply)
        else:
            self._json(reply)

    def _json(self, reply: dict, session_id: str | None = None) -> None:
        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if session_id:
            self.send_header("Mcp-Session-Id", session_id)
        self.end_headers()
        self.wfile.write(payload)

    def _sse(self, reply: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        notification = {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {},
        }
        self.wfile.write(b": keep-alive\n\n")
        self.wfile.write(
            f"event: message\ndata: {json.dumps(notification)}\n\n".encode()
        )
        self.wfile.write(f"event: message\ndata: {json.dumps(reply)}\n\n".encode())


@pytest.fixture
def http_server(request):
    _Handler.seen = []
    _Handler.stream = getattr(request, "param", True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "http_server", [True, False], indirect=True, ids=["sse", "json"]
)
def test_lists_the_tools_of_an_http_server(http_server):
    server = {"url": http_server, "headers": {"Authorization": "Bearer secret"}}

    assert list_tools(server) == ["search", "files_search"]

    methods = [s["body"]["method"] for s in _Handler.seen]
    assert methods == ["initialize", "notifications/initialized", "tools/list"]
    listing = _Handler.seen[-1]["headers"]
    # The session the server opened, and the version it negotiated, ride
    # along on every later request.
    assert listing["mcp-session-id"] == "s1"
    assert listing["mcp-protocol-version"] == "2025-03-26"
    assert listing["accept"] == "application/json, text/event-stream"
    assert listing["user-agent"].startswith("agent-exam/")


def test_reports_an_http_error_status(http_server):
    with pytest.raises(McpClientError, match="initialize: HTTP 401"):
        list_tools({"url": http_server, "headers": {}})


def test_reports_a_server_that_cannot_be_reached():
    with pytest.raises(
        McpClientError, match=re.escape("cannot reach http://127.0.0.1:1/mcp")
    ):
        list_tools({"url": "http://127.0.0.1:1/mcp"}, timeout=2)


def test_the_user_agent_can_be_set(http_server):
    headers = {"Authorization": "Bearer secret", "user-agent": "me/1"}

    list_tools({"url": http_server, "headers": headers})

    assert {s["headers"]["user-agent"] for s in _Handler.seen} == {"me/1"}


def test_a_line_break_at_the_end_of_a_header_is_left_out(http_server):
    server = {"url": http_server, "headers": {"Authorization": "Bearer secret\n"}}
    assert list_tools(server) == ["search", "files_search"]


@pytest.mark.parametrize("value", ["Bearer sec\nret", "Bearer secret\u2026"])
def test_a_header_that_cannot_be_sent_is_reported_without_its_value(value):
    server = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": value}}
    with pytest.raises(McpClientError, match="characters that cannot be") as excinfo:
        list_tools(server)
    assert "sec" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("ftp://127.0.0.1/mcp", "is not an http(s) URL"),
        ("http://127.0.0.1:1/my mcp", "cannot reach http://127.0.0.1:1/my mcp"),
    ],
)
def test_reports_an_address_that_cannot_be_asked(url, message):
    with pytest.raises(McpClientError, match=re.escape(message)):
        list_tools({"url": url})


@pytest.fixture
def raw_http_server():
    """A server that answers every request with the pieces in ``pieces``, as they
    are, half a second apart, and then hangs up."""
    pieces: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            with contextlib.suppress(OSError):
                for i, piece in enumerate(pieces):
                    time.sleep(0.5 if i else 0)
                    self.wfile.write(piece)
                    self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp", pieces
    finally:
        server.shutdown()
        server.server_close()


_JSON = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
_STREAM = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (b"nonsense\r\n\r\n", "cannot reach .*: nonsense"),
        (
            _JSON + b'Content-Length: 99\r\n\r\n{"js',
            "reading the answer from .* failed",
        ),
        (_JSON + b"\r\n<html>", "answered with something other than JSON"),
        (_JSON + b'\r\n{"id": 7, "result": {}}', "answered another request"),
        (_STREAM + b"data: {not json\n\n", "ended without an answer"),
    ],
)
def test_reports_a_broken_http_answer(raw_http_server, answer, message):
    url, pieces = raw_http_server
    pieces.append(answer)
    with pytest.raises(McpClientError, match=message):
        list_tools({"url": url}, timeout=5)


def test_keep_alives_do_not_extend_the_timeout(raw_http_server):
    url, pieces = raw_http_server
    pieces += [_STREAM, *[b": keep-alive\n\n"] * 20]
    started = time.monotonic()
    with pytest.raises(McpClientError, match=r"no answer to initialize within 0\.7s"):
        list_tools({"url": url}, timeout=0.7)
    assert time.monotonic() - started < 5
