from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

from ...mcp import server_status_map, settles_tool_trigger
from ..harness_run import HarnessState, iter_lines
from .transcripts import request_tool_name, requested_skill

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class StreamState(HarnessState):
    """What the reader thread learns from Copilot CLI's event stream."""

    model: str | None = None
    premium_requests: int = 0

    # The last `session.error` reported, which is what a failed run is about:
    # Copilot CLI does not repeat it on stderr.
    error: str | None = None
    rate_limited: bool = False

    # All non-ephemeral events, in arrival order, for trajectory building.
    events: list = field(default_factory=list)


def drain_stream(
    stdout: IO[bytes], state: StreamState, raw_path: Path | None = None
) -> None:
    """Read the JSONL events of *stdout* into *state*, keeping a verbatim copy
    at *raw_path*."""
    for line in iter_lines(stdout, raw_path):
        _dispatch(line, state)


def _dispatch(line: str, state: StreamState) -> None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return

    # Always collect non-ephemeral events for trajectory building.
    if not event.get("ephemeral", False):
        state.events.append(event)

    event_type = event.get("type", "")
    data = event.get("data") or {}

    if event_type == "session.mcp_servers_loaded":
        statuses = server_status_map(data.get("servers"))
        if statuses is not None:
            state.mcp_server_status = statuses

    elif event_type == "session.tools_updated":
        if state.model is None:
            state.model = data.get("model")

    elif event_type == "session.error":
        state.error = data.get("message")
        state.rate_limited = data.get("errorType") == "rate_limit"

    elif event_type in ("assistant.message", "assistant.turn_end"):
        if state.skill_detection_enabled and _settles_trigger(data, state):
            state.kill_signal.set()

    elif event_type == "result":
        # Unlike the rest, this event has its fields at the top level.
        usage = event.get("usage") or {}
        state.premium_requests = usage.get("premiumRequests") or 0


def _settles_trigger(data: dict, state: StreamState) -> bool:
    """Whether the *data* of an `assistant.message`, or of the
    `assistant.turn_end` that follows it, settles the trigger.

    A message requests every tool of its turn at once, before any of them runs,
    so the run is cut with the call already in the stream the trajectory is
    built from.
    """
    requests = data.get("toolRequests") or []
    if state.target_tool:
        # The turn ending without the call decides nothing: the agent reaches
        # for the tool after looking around, so it can still do on a later one.
        return any(
            settles_tool_trigger(
                request_tool_name(req), state.target_tool, state.negative_trigger_mode
            )
            for req in requests
        )
    # Any skill settles a positive case, since it is graded on the first one to
    # fire. A negative case is settled by the first message either way: the
    # agent has picked the skill by then, or has gone on without it. The end of
    # the turn backs that up, in case the stream is missing the message.
    return state.negative_trigger_mode or any(requested_skill(req) for req in requests)
