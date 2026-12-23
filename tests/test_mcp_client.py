"""Asking MCP servers for their tools, for the trigger tool check."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agent_exam.mcp_client import McpClientError, list_tools

_FIXTURES = Path(__file__).parent / "fixtures"


def _stdio(*modes: str) -> dict:
    return {
        "command": sys.executable,
        "args": [str(_FIXTURES / "fake_mcp_server.py"), *modes],
    }


# --- A server built with the SDK ----------------------------------------------


def test_lists_the_tools_of_a_real_stdio_server():
    args = [str(_FIXTURES / "sdk_mcp_server.py"), "stdio"]
    tools = list_tools({"type": "stdio", "command": sys.executable, "args": args})
    assert tools == ["search", "docs.read"]


@pytest.mark.parametrize(
    ("transport", "server"),
    [
        ("streamable-http", {"type": "http", "path": "/mcp"}),
        ("sse", {"type": "sse", "path": "/sse"}),
    ],
)
def test_lists_the_tools_of_a_real_http_server(transport, server):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    script = str(_FIXTURES / "sdk_mcp_server.py")
    process = subprocess.Popen(
        [sys.executable, script, transport, str(port)], stderr=subprocess.DEVNULL
    )
    try:
        _wait_for(port)
        url = f"http://127.0.0.1:{port}{server['path']}"
        assert list_tools({"type": server["type"], "url": url}) == [
            "search",
            "docs.read",
        ]
    finally:
        process.kill()
        process.wait()


def _wait_for(port: int) -> None:
    deadline = time.monotonic() + 30
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
        else:
            return


# --- stdio --------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ok", "pages", "noise", "strict", "modern"])
def test_lists_the_tools_of_a_stdio_server(mode, capfd, caplog):
    assert list_tools(_stdio(mode)) == ["search", "files_search", "read"]
    assert capfd.readouterr() == ("", "")
    assert not caplog.records


def test_a_stdio_server_gets_the_environment_that_a_harness_gives_it(monkeypatch):
    monkeypatch.setenv("INHERITED", "1")
    monkeypatch.setenv("OVERRIDDEN", "1")
    monkeypatch.setenv("VIRTUAL_ENV", "/venv-of-agent-exam")
    server = _stdio("env", "INHERITED", "OVERRIDDEN", "VIRTUAL_ENV")

    tools = list_tools({**server, "env": {"OVERRIDDEN": "2"}})

    assert tools == ["INHERITED=1", "OVERRIDDEN=2", "VIRTUAL_ENV=None"]


def test_reports_a_command_that_does_not_exist():
    with pytest.raises(McpClientError, match="cannot start no-such-mcp-server"):
        list_tools({"command": "no-such-mcp-server", "args": []})


def test_reports_a_server_that_dies_with_what_it_said():
    with pytest.raises(McpClientError) as excinfo:
        list_tools(_stdio("exit"))
    assert "its stderr ends with:\nboom: cannot start" in str(excinfo.value)


def test_reports_a_server_that_never_answers():
    with pytest.raises(McpClientError, match=re.escape("no answer within 0.5s")):
        list_tools(_stdio("hang"), timeout=0.5)


@pytest.mark.parametrize(
    ("mode", "message"),
    [("error", "listing is broken today"), ("no-tools", "ListToolsResult")],
)
def test_reports_a_listing_that_fails(mode, message):
    with pytest.raises(McpClientError, match=message):
        list_tools(_stdio(mode))


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
def test_a_server_behind_a_wrapper_is_stopped(tmp_path):
    pid_file = tmp_path / "pid"
    command = _stdio("stay", str(pid_file))
    args = ["-c", '"$@"; true', "sh", command["command"], *command["args"]]

    tools = list_tools({"command": "sh", "args": args})

    assert tools == ["search", "files_search", "read"]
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


# --- HTTP ---------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    """Answers every request with ``status``, or, without one, as a server that
    needs a token and predates ``server/discover``."""

    status: int | None = None
    seen: list[dict] = []

    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append({name.lower(): v for name, v in self.headers.items()})
        if self.status is not None:
            self._answer(self.status)
        elif self.headers.get("Authorization") != "Bearer secret":
            self._answer(401)
        elif body["method"] == "initialize":
            result = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0"},
            }
            self._answer(200, {"jsonrpc": "2.0", "id": body["id"], "result": result})
        elif body["method"] == "tools/list":
            result = {"tools": [{"name": "search", "inputSchema": {"type": "object"}}]}
            self._answer(200, {"jsonrpc": "2.0", "id": body["id"], "result": result})
        else:
            self._answer(400 if "id" in body else 202)

    def _answer(self, status: int, reply: dict | None = None) -> None:
        payload = json.dumps(reply).encode() if reply else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if status == 302:
            self.send_header("Location", f"{self.path}/elsewhere")
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setattr(_Handler, "seen", [])
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


def test_sends_the_headers_of_the_config(http_server):
    # A secret that was read from a file often ends in a line break.
    headers = {"Authorization": "Bearer secret\n"}
    assert list_tools({"url": http_server, "headers": headers}) == ["search"]
    assert all(h["user-agent"].startswith("agent-exam/") for h in _Handler.seen)


def test_the_user_agent_can_be_set(http_server):
    headers = {"Authorization": "Bearer secret", "user-agent": "me/1"}
    list_tools({"url": http_server, "headers": headers})
    assert {h["user-agent"] for h in _Handler.seen} == {"me/1"}


@pytest.mark.parametrize("type_", ["http", "sse"])
def test_reports_an_http_error_status(http_server, type_):
    status = "HTTP 401" if type_ == "http" else "HTTP 501"  # it has no `do_GET`
    with pytest.raises(McpClientError, match=status):
        list_tools({"type": type_, "url": http_server})


def test_reports_a_server_error(http_server, monkeypatch):
    monkeypatch.setattr(_Handler, "status", 503)
    with pytest.raises(McpClientError, match=re.escape("(HTTP 503)")):
        list_tools({"url": http_server})


@pytest.mark.parametrize("type_", ["http", "sse"])
@pytest.mark.parametrize("origin", ["http://127.0.0.1:1", "ftp://127.0.0.1"])
def test_reports_a_server_that_cannot_be_reached(type_, origin, capfd, caplog):
    with pytest.raises(McpClientError, match=re.escape(f"cannot ask {origin}: ")):
        list_tools({"type": type_, "url": f"{origin}/mcp"}, timeout=5)
    assert capfd.readouterr() == ("", "")
    assert not [r for r in caplog.records if r.name.startswith("mcp")]


@pytest.mark.parametrize("type_", ["http", "sse"])
@pytest.mark.parametrize("status", [None, 302, 503])
def test_errors_leave_out_what_may_be_a_credential_in_the_url(
    http_server, monkeypatch, type_, status
):
    monkeypatch.setattr(_Handler, "status", status)
    port = http_server.split(":")[2].split("/")[0]
    url = f"http://me:secret@127.0.0.1:{port}/secret/mcp?key=secret#secret"  # pragma: allowlist secret
    with pytest.raises(McpClientError) as excinfo:
        list_tools({"type": type_, "url": url})
    assert f"cannot ask http://127.0.0.1:{port}: " in str(excinfo.value)
    assert "secret" not in str(excinfo.value)


def test_reports_a_header_name_that_cannot_be_sent():
    server = {"url": "http://127.0.0.1:1/mcp", "headers": {"X-\u00e9": "a"}}
    with pytest.raises(McpClientError, match="header X-\u00e9 has characters"):
        list_tools(server)


@pytest.mark.parametrize("value", ["Bearer sec\nret", "Bearer secret\u2026"])
def test_a_header_that_cannot_be_sent_is_reported_without_its_value(value):
    server = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": value}}
    with pytest.raises(McpClientError, match="header Authorization has") as excinfo:
        list_tools(server)
    assert "sec" not in str(excinfo.value)
