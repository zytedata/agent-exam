from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

from ...mcp import canonical_tool_name, settles_tool_trigger
from ...schemas import SkillInvocation
from ..base import Provider
from ..harness_run import HarnessState, iter_lines

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class StreamState(HarnessState):
    """What the reader threads learn from OpenCode's events and logs."""

    session_id: str | None = None
    # What the `error` events hold, which is all OpenCode says about a run it
    # gave up on.
    errors: list[dict] = field(default_factory=list)

    detected_skill: SkillInvocation | None = None
    # The tool a tool-target run was cut on, as OpenCode spells it, and the
    # configured MCP server names that spelling is matched through.
    detected_tool: str | None = None
    mcp_server_names: tuple[str, ...] = ()

    # Provider instance — used by the transcript builder's dedupe check
    # and any other harness-specific hooks. Required, no default: the
    # real provider passes `self`, and tests that build StreamState
    # directly must pass one explicitly so a forgotten wiring fails
    # loudly.
    provider: Provider = field(kw_only=True)


def drain_stream(
    stdout: IO[bytes], state: StreamState, raw_path: Path | None = None
) -> None:
    """Read the JSONL events of *stdout* into *state*, keeping a verbatim copy
    at *raw_path*."""
    for line in iter_lines(stdout, raw_path):
        _dispatch(line, state)


# How a log line starts, in OpenCode 1.17 and in earlier versions:
#   timestamp=2026-12-22T00:00:00.000Z level=INFO run=4f1c message=…
#   INFO  2026-08-19T08:57:53 +5ms service=mcp …
_ROUTINE_LOG = re.compile(r"(?:timestamp=\S+ level=)?(?:INFO|DEBUG)\b")
# Enough of a line to tell whether it is a routine one.
_LEVEL_KNOWN = re.compile(r"(?!timestamp=).{10}|timestamp=\S+ level=\w+\s", re.DOTALL)

_MCP_LOG = re.compile(r"\bservice=mcp\b.*?\bkey=(\S+)")
_MCP_CONNECTED = "create() successfully created client"
_MCP_UNAVAILABLE = re.compile(
    r'\bmessage="server unavailable" .*?\bkey=(\S+).*?\bstatus=(\w+)'
)


def drain_stderr(stderr: IO[bytes], state: StreamState) -> None:
    """Read raw chunks, not text lines, dispatching each complete log line
    to `_dispatch_log` and folding routine ones out of the tail.

    A line with no trailing newline yet — e.g. a hung MCP server that wrote
    a diagnostic mid-line — would otherwise sit invisible until a newline
    or EOF a hung child may never produce. It is flushed into the tail as
    soon as enough of it has arrived to rule out a routine log level.
    """
    buf = bytearray()
    flushed = 0
    while True:
        chunk = stderr.read1(4096)
        if not chunk:
            break
        buf.extend(chunk)
        while True:
            newline_idx = buf.find(b"\n")
            if newline_idx == -1:
                break
            raw_line = bytes(buf[: newline_idx + 1])
            del buf[: newline_idx + 1]
            line = raw_line.decode("utf-8", errors="replace")
            _dispatch_log(line, state)
            if not _ROUTINE_LOG.match(line):
                state.stderr_tail.extend(raw_line[flushed:])
            flushed = 0
        pending = bytes(buf)
        if len(pending) > flushed:
            pending_text = pending.decode("utf-8", errors="replace")
            if _LEVEL_KNOWN.match(pending_text) and not _ROUTINE_LOG.match(
                pending_text
            ):
                state.stderr_tail.extend(pending[flushed:])
                flushed = len(pending)
    pending = bytes(buf)
    if len(pending) > flushed:
        pending_text = pending.decode("utf-8", errors="replace")
        if not _ROUTINE_LOG.match(pending_text):
            state.stderr_tail.extend(pending[flushed:])


def _dispatch_log(line: str, state: StreamState) -> None:
    """Track the MCP connection statuses opencode logs to stderr.

    From 1.17 on, only a server that is not available is mentioned, so every
    other one counts as connected as soon as there is such a line. Without
    one there is no telling, and no status is recorded.

    Before that, a server is announced as ``found`` when its config is read, and again
    once its client exists. Whatever can go wrong in between — a command
    that is not on `PATH`, a URL that does not answer — leaves it at the
    first line with no further mention, so ``found`` starts a server off as
    failed and only the client line clears it. A status never regresses
    from ``connected`` back to ``failed``, so a stray repeat of the
    ``found`` line (a second config read racing the first) can't undo an
    already-successful connection.
    """
    match = _MCP_UNAVAILABLE.search(line)
    if match is not None:
        if state.mcp_server_status is None:
            state.mcp_server_status = dict.fromkeys(state.mcp_server_names, "connected")
        state.mcp_server_status[match[1]] = match[2]
        return
    match = _MCP_LOG.search(line)
    if match is None:
        return
    if _MCP_CONNECTED in line:
        status = "connected"
    elif line.rstrip().endswith(" found"):
        status = "failed"
    else:
        return
    if state.mcp_server_status is None:
        state.mcp_server_status = {}
    key = match.group(1)
    if status == "failed" and state.mcp_server_status.get(key) == "connected":
        return
    state.mcp_server_status[key] = status


def _dispatch(line: str, state: StreamState) -> None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return

    sid = event.get("sessionID")
    if sid and state.session_id is None:
        state.session_id = sid

    event_type = event.get("type")
    part = _object(event.get("part"))

    if event_type == "error":
        state.errors.append(_object(event.get("error")))

    elif event_type == "step_finish":
        if (
            state.skill_detection_enabled
            and state.negative_trigger_mode
            and state.target_tool is None
        ):
            reason = part.get("reason")
            if reason == "stop" and state.detected_skill is None:
                state.kill_signal.set()

    elif event_type == "tool_use" and state.skill_detection_enabled:
        _dispatch_skill_detection(part, state)


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _dispatch_skill_detection(part: dict, state: StreamState) -> None:
    tool = part.get("tool")
    call_id = part.get("callID", "")
    tool_state = _object(part.get("state"))
    tool_status = tool_state.get("status")

    if state.target_tool:
        # OpenCode publishes a tool part on stdout once the call is over, so
        # the kill lands on the finished call and saves the rest of the turn
        # rather than the call itself. `running` is not decisive — the same
        # part repeats once the call actually finishes.
        if (
            isinstance(tool, str)
            and tool_status in ("completed", "error")
            and settles_tool_trigger(
                canonical_tool_name(tool, state.mcp_server_names),
                state.target_tool,
                state.negative_trigger_mode,
            )
        ):
            state.detected_tool = tool
            state.kill_signal.set()
        return

    if tool == "skill" and tool_status in ("completed", "error"):
        skill_name = _object(tool_state.get("input")).get("name")
        if skill_name:
            state.detected_skill = SkillInvocation(
                skill_name=skill_name,
                trigger_kind="skill_tool",
                triggered_by_tool_use_id=call_id,
            )
            state.kill_signal.set()
            return

    # For negative triggers: any completed tool that isn't the skill dispatcher
    # means routing went elsewhere — the decision is settled.
    if (
        state.negative_trigger_mode
        and tool != "skill"
        and tool_status
        in (
            "completed",
            "error",
        )
    ):
        state.kill_signal.set()
