"""Connection status of the attached MCP servers, read off whatever each
harness says at session start. A server that dies on startup leaves the agent
without its tools and says nothing else about it.
"""

from __future__ import annotations

import io
import json

import pytest

from agent_exam.mcp import connection_check
from agent_exam.providers.claude_code.stream_parser import StreamState, drain_stream

_INIT = {
    "type": "system",
    "subtype": "init",
    "session_id": "abc",
    "mcp_servers": [
        {"name": "files", "status": "connected"},
        {"name": "remote", "status": "failed"},
    ],
}


def _drain(events: list[dict]) -> StreamState:
    state = StreamState()
    payload = "".join(json.dumps(e) + "\n" for e in events).encode()
    drain_stream(io.BytesIO(payload), state)
    return state


def test_stream_records_server_statuses():
    state = _drain([_INIT, {"type": "result", "total_cost_usd": 0.1}])

    assert state.mcp_server_status == {"files": "connected", "remote": "failed"}
    # The init event still seeds the session id, and the result event is
    # still parsed after it.
    assert state.session_id == "abc"
    assert state.total_cost_usd == 0.1


def test_stream_records_nothing_without_servers():
    state = _drain([{"type": "system", "subtype": "init", "mcp_servers": []}])

    assert state.mcp_server_status == {}


_COPILOT_INIT = {
    "type": "session.mcp_servers_loaded",
    "data": {
        "servers": [
            {
                "name": "remote",
                "status": "failed",
                "error": "failed to spawn MCP server process: No such file or directory",
                "transport": "stdio",
            },
            {"name": "files", "status": "connected", "transport": "stdio"},
        ]
    },
    "ephemeral": True,
}


def test_copilot_stream_records_server_statuses():
    from agent_exam.providers.copilot_cli.stream_parser import (
        StreamState as CopilotState,
    )
    from agent_exam.providers.copilot_cli.stream_parser import _dispatch
    from agent_exam.providers.copilot_cli.transcripts import build_run_result

    state = CopilotState()
    _dispatch(json.dumps(_COPILOT_INIT), state)

    assert state.mcp_server_status == {"files": "connected", "remote": "failed"}
    result = build_run_result(state, wall_time_seconds=0.0)
    assert result.mcp_server_status == {"files": "connected", "remote": "failed"}


# Recorded from `opencode run --standalone --print-logs --log-level info`, with
# the paths and the ids shortened.
_OPENCODE_LOGS = """\
timestamp=2026-12-23T08:58:16.365Z level=INFO run=4c0dfcf5 message="cli starting" \
version=2.6.7 channel=latest local=false role=cli
timestamp=2026-12-23T08:58:16.937Z level=WARN run=4c0dfcf5 \
message="mcp connect failed" server=dead status.status=failed \
status.error="NotFound: ChildProcess.spawn (no-such-command )" http.span=434 \
role=server server=dead directory=/work connectionID=e7832738
timestamp=2026-12-23T08:58:17.075Z level=INFO run=4c0dfcf5 message="mcp connected" \
server=files tools=2 http.span=572 role=server server=files directory=/work \
connectionID=f1c53fcd
"""


def _opencode_drain(logs: str, statuses: dict[str, str] | None):
    from agent_exam.providers.dummy import DummyProvider
    from agent_exam.providers.opencode.stream_parser import StreamState, drain_stderr

    state = StreamState(provider=DummyProvider())
    state.mcp_server_status = statuses
    drain_stderr(io.BytesIO(logs.encode()), state)
    return state


def test_opencode_logs_record_server_statuses():
    state = _opencode_drain(_OPENCODE_LOGS, {})
    assert state.mcp_server_status == {"files": "connected", "dead": "failed"}


def test_opencode_keeps_routine_logging_out_of_the_stderr_tail():
    state = _opencode_drain(_OPENCODE_LOGS + "opencode: something broke\n", {})
    tail = bytes(state.stderr_tail).decode()

    assert "something broke" in tail
    assert "mcp connect failed" in tail
    assert "level=INFO" not in tail


def test_opencode_records_no_statuses_of_a_run_without_servers():
    assert _opencode_drain(_OPENCODE_LOGS, None).mcp_server_status is None


@pytest.mark.parametrize(
    ("written", "in_tail"),
    [
        (b"timest", False),
        (b"timestamp=2026-12-22T10:00:00.000Z level=IN", False),
        (b"timestamp=2026-12-22T10:00:00.000Z level=INFO run=1", False),
        (b"timestamp=2026-12-22T10:00:00.000Z level=WARN run=1", True),
    ],
)
def test_opencode_partial_line_waits_for_its_level(written, in_tail):
    from agent_exam.providers.dummy import DummyProvider
    from agent_exam.providers.opencode.stream_parser import StreamState, drain_stderr

    state = StreamState(provider=DummyProvider())
    tail_while_pending = []

    class _Pipe:
        chunks = iter([written, None])

        def read1(self, size):
            chunk = next(self.chunks)
            if chunk is None:
                tail_while_pending.append(bytes(state.stderr_tail))
                return b""
            return chunk

    drain_stderr(_Pipe(), state)

    assert tail_while_pending == [written if in_tail else b""]


def test_codex_drops_the_path_alias_warning_from_the_stderr_tail():
    """A staged CODEX_HOME is always a temp dir, so codex warns on every run
    and would otherwise be the whole tail of an unrelated failure."""
    from agent_exam.providers.codex_cli.stream_parser import strip_path_alias_warning

    text = (
        "WARNING: proceeding, even though we could not create PATH "
        "aliases: Refusing to create helper binaries under temporary "
        'dir "/tmp" (codex_home: AbsolutePathBuf("/tmp/x"))\n'
        "codex: something broke\n"
    )

    assert strip_path_alias_warning(text) == "codex: something broke"


def test_opencode_stderr_tail_captures_bytes_before_a_trailing_newline_arrives():
    """A hung child that writes a diagnostic with no newline yet must not
    leave the tail waiting on one that may never come."""
    import os
    import threading
    import time

    from agent_exam.providers.dummy import DummyProvider
    from agent_exam.providers.opencode.stream_parser import StreamState, drain_stderr

    read_fd, write_fd = os.pipe()
    state = StreamState(provider=DummyProvider())
    thread = threading.Thread(
        target=drain_stderr, args=(os.fdopen(read_fd, "rb"), state)
    )
    thread.start()
    try:
        os.write(write_fd, b"opencode: stalled waiting on a dead mcp server")
        deadline = time.monotonic() + 2.0
        while not state.stderr_tail and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (
            bytes(state.stderr_tail)
            == b"opencode: stalled waiting on a dead mcp server"
        )
    finally:
        os.close(write_fd)
        thread.join(timeout=2.0)


def test_codex_stderr_tail_captures_bytes_before_a_trailing_newline_arrives():
    """A hung child that writes a diagnostic with no newline yet must not
    leave the tail waiting on one that may never come."""
    import os
    import threading
    import time

    from agent_exam.providers.cli_run import drain_stderr
    from agent_exam.providers.codex_cli.stream_parser import StreamState

    read_fd, write_fd = os.pipe()
    state = StreamState()
    thread = threading.Thread(
        target=drain_stderr, args=(os.fdopen(read_fd, "rb"), state)
    )
    thread.start()
    try:
        os.write(write_fd, b"codex: stalled waiting on a dead mcp server")
        deadline = time.monotonic() + 2.0
        while not state.stderr_tail and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (
            bytes(state.stderr_tail) == b"codex: stalled waiting on a dead mcp server"
        )
    finally:
        os.close(write_fd)
        thread.join(timeout=2.0)


def test_check_fails_on_a_server_that_did_not_connect():
    result = connection_check({"files": "connected", "remote": "failed"})

    assert result.status == "FAIL"
    assert "remote (failed)" in result.hint
    assert "files" not in result.hint


def test_check_fails_on_a_server_still_connecting():
    result = connection_check({"files": "pending"})

    assert result.status == "FAIL"
    assert "files (pending)" in result.hint
    assert "2.1.221" in result.hint


def test_check_passes_when_every_server_connected():
    assert connection_check({"files": "connected"}).status == "OK"


def test_check_fails_when_an_expected_server_is_missing():
    """The config never reached the CLI, so the agent has no tools at all."""
    result = connection_check({}, ["files"])

    assert result.status == "FAIL"
    assert "files (not attached)" in result.hint


def test_check_passes_with_nothing_attached():
    assert connection_check(None, ["files"]).status == "OK"
    assert connection_check({}).status == "OK"


_CONFIG = """\
default_harness: dummy
mcp_servers:
  files:
    command: sh
providers:
  dummy:
    judge_model: haiku
"""


def _run_with_statuses(root, monkeypatch, statuses):
    """Run one dummy attempt whose harness announced *statuses*."""
    from agent_exam.config import load_config
    from agent_exam.providers.dummy import DummyProvider
    from agent_exam.runner import RunRequest, run

    (root / "evals" / "suites" / "s" / "tasks").mkdir(parents=True)
    (root / "skills" / "skill-a").mkdir(parents=True)
    (root / "skills" / "skill-a" / "SKILL.md").write_text("# skill-a")
    (root / "pyproject.toml").write_text('[tool.agent-exam]\nevals_dir = "evals"\n')
    (root / "evals" / "config.yaml").write_text(_CONFIG)
    (root / "evals" / "suites" / "s" / "tasks" / "t.yaml").write_text(
        "kind: execute\nprompt: x\nassertions: []\n"
    )

    invoke = DummyProvider.invoke

    def with_statuses(self, *args, **kwargs):
        result = invoke(self, *args, **kwargs)
        result.mcp_server_status = statuses
        return result

    monkeypatch.setattr(DummyProvider, "invoke", with_statuses)

    exit_code = run(
        load_config(root),
        RunRequest(
            specs=[("s", None)],
            provider="dummy",
            model="",
            k=1,
            n_parallel=1,
            without_skill=False,
        ),
    )
    run_dir = next(iter((root / "evals" / "runs").iterdir()))
    report = json.loads(next(iter((run_dir / "reports").iterdir())).read_text())
    attempt = json.loads(
        (run_dir / "artifacts" / "s" / "t" / "attempt-1" / "attempt.json").read_text()
    )
    return exit_code, report, attempt


def test_attempt_errors_when_a_server_did_not_connect(tmp_path, monkeypatch):
    """Without this the agent just lacks its tools, and the task fails as if
    the skill had routed wrong."""
    exit_code, report, attempt = _run_with_statuses(
        tmp_path / "proj", monkeypatch, {"files": "failed"}
    )

    assert exit_code != 0
    assert [a["verdict"] for a in report["attempts"]] == ["error"]
    assert attempt["mcp_server_status"] == {"files": "failed"}


def test_attempt_is_graded_when_every_server_connected(tmp_path, monkeypatch):
    exit_code, report, attempt = _run_with_statuses(
        tmp_path / "proj", monkeypatch, {"files": "connected"}
    )

    assert exit_code == 0
    assert [a["verdict"] for a in report["attempts"]] == ["pass"]
    assert attempt["mcp_server_status"] == {"files": "connected"}


def test_a_server_the_run_turned_off_is_no_failure():
    """Copilot CLI reports the ones it comes with, which every run disables."""
    statuses = {"files": "connected", "github-mcp-server": "disabled"}
    assert connection_check(statuses, ["files"]).hint == "1 connected at session start"
    result = connection_check({"files": "disabled"}, ["files"])
    assert result.status == "FAIL"
    assert "files (disabled)" in result.hint
