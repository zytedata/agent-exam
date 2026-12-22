from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

from ...mcp import server_status_map, settles_tool_trigger
from ...schemas import SkillInvocation
from ..base import Provider
from ..harness_run import HarnessState, iter_lines
from .transcripts import _request_tool_name

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class StreamState(HarnessState):
    """What the reader thread learns from Copilot CLI's event stream."""

    session_id: str | None = None
    model: str | None = None
    exit_code: int | None = None
    premium_requests: int = 0

    # All non-ephemeral events, in arrival order, for trajectory building.
    events: list = field(default_factory=list)

    detected_skill: SkillInvocation | None = None

    # Provider instance — used for skill-name matching and any other
    # harness-specific hooks. Required, no default: the real provider
    # passes `self`, and tests that build StreamState directly must pass
    # one explicitly so a forgotten wiring fails loudly.
    provider: Provider = field(kw_only=True)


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

    event_type = event.get("type", "")
    is_ephemeral = event.get("ephemeral", False)

    # Always collect non-ephemeral events for trajectory building.
    if not is_ephemeral:
        state.events.append(event)

    if event_type == "session.mcp_servers_loaded":
        statuses = server_status_map((event.get("data") or {}).get("servers"))
        if statuses is not None:
            state.mcp_server_status = statuses

    elif event_type == "session.tools_updated":
        model = (event.get("data") or {}).get("model")
        if model and state.model is None:
            state.model = model

    elif event_type == "assistant.message":
        if state.skill_detection_enabled:
            if state.target_tool:
                _check_tool_in_message(event, state)
            else:
                _check_skill_in_message(event, state)
                # For negative trigger mode: once the model's tool requests
                # are known (i.e. this message has arrived), if the skill was
                # not requested the routing decision is settled — kill
                # immediately rather than waiting for tool.execution_start or
                # assistant.turn_end. A tool target settles at
                # assistant.turn_end instead: the agent reaches for it after
                # looking around, so an early message without it decides
                # nothing.
                if state.negative_trigger_mode and not state.kill_signal.is_set():
                    state.kill_signal.set()

    elif event_type == "assistant.turn_end":
        # Backs up assistant.message, in case the stream is missing that
        # event, for a skill target: the turn ending without the skill
        # firing is decisive there. A tool target settles on the target
        # call alone (see settles_tool_trigger) and otherwise runs the
        # attempt out to the wall clock, since the agent can still reach
        # for it on a later turn.
        if (
            state.skill_detection_enabled
            and state.negative_trigger_mode
            and state.target_tool is None
            and not state.kill_signal.is_set()
        ):
            state.kill_signal.set()

    elif event_type == "result":
        data = event.get("data") or {}
        sid = data.get("sessionId")
        if sid:
            state.session_id = sid
        exit_code = data.get("exitCode")
        if exit_code is not None:
            state.exit_code = exit_code
        usage = data.get("usage") or {}
        state.premium_requests = usage.get("premiumRequests", 0)


def _check_skill_in_message(event: dict, state: StreamState) -> None:
    """Check assistant.message toolRequests for a skill invocation (positive trigger)."""
    data = event.get("data") or {}
    tool_requests = data.get("toolRequests") or []
    for req in tool_requests:
        if req.get("name") != "skill":
            continue
        skill_name = (req.get("arguments") or {}).get("skill")
        if skill_name is None:
            continue
        if state.target_skill and not state.provider.is_same_skill(
            skill_name, state.target_skill
        ):
            continue
        state.detected_skill = SkillInvocation(
            skill_name=skill_name,
            trigger_kind="skill_tool",
            triggered_by_tool_use_id=req.get("toolCallId"),
        )
        state.kill_signal.set()
        return


def _check_tool_in_message(event: dict, state: StreamState) -> None:
    """Check assistant.message toolRequests for the trigger's target tool.

    Copilot requests every tool of a turn in one message, before any of them
    runs, so the kill lands with the call already recorded in the stream the
    trajectory is built from.
    """
    for req in (event.get("data") or {}).get("toolRequests") or []:
        canonical = _request_tool_name(req)
        if not isinstance(canonical, str) or not canonical:
            continue
        if settles_tool_trigger(
            canonical, state.target_tool, state.negative_trigger_mode
        ):
            state.kill_signal.set()
            return
