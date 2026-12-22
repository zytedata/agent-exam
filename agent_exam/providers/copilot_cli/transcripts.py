from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

from ...mcp import join_canonical_tool_name
from ...schemas import (
    Metrics,
    RunResult,
    SkillInvocation,
    TextBlock,
    Tokens,
    ToolCallBlock,
    Turn,
)
from ...trajectory_walk import iter_tool_calls, walk_turns

if TYPE_CHECKING:
    from pathlib import Path

    from .stream_parser import StreamState


def request_tool_name(req: dict) -> str:
    """Name a requested tool, spelling an MCP call `mcp__<server>__<tool>`.

    A request for an MCP tool carries its server and tool in fields of
    their own, alongside the joined name Copilot shows the model.
    """
    server, tool = req.get("mcpServerName"), req.get("mcpToolName")
    if isinstance(server, str) and isinstance(tool, str) and server and tool:
        return join_canonical_tool_name(server, tool)
    return req.get("name") or ""


def requested_skill(req: dict) -> str | None:
    """The skill a tool request asks for, if it is one for a skill."""
    if req.get("name") != "skill":
        return None
    arguments = _arguments(req)
    return arguments.get("skill") or arguments.get("name")


def _arguments(req: dict) -> dict:
    """The arguments of a tool request, which are a bare string for a tool
    that takes free-form input."""
    arguments = req.get("arguments") or {}
    return arguments if isinstance(arguments, dict) else {"input": arguments}


def build_run_result(
    state: StreamState,
    wall_time_seconds: float,
    raw_transcript_path: Path | None = None,
    user_prompt: str | None = None,
) -> RunResult:
    """Build a RunResult from the captured StreamState.

    The stdout JSONL stream is the authoritative record for Copilot CLI —
    there is no separate transcript file or database.
    """
    trajectory = _build_trajectory(state.events, user_prompt=user_prompt)
    return RunResult(
        trajectory=trajectory,
        metrics=_build_metrics(wall_time_seconds, trajectory, state.premium_requests),
        raw_transcript_path=raw_transcript_path,
        model=state.model,
        mcp_server_status=state.mcp_server_status,
    )


def _build_trajectory(events: list[dict], user_prompt: str | None = None) -> list[Turn]:
    """Convert the flat event list into a list of Turn objects.

    Structure:
    - `user.message` events, skill context injections included, become user
      Turns.
    - The messages between `assistant.turn_start` and `assistant.turn_end`
      become one assistant Turn, holding their text and the tool calls they
      request, in that order. The events that follow fill in the calls.
    - Events of a subagent carry its `agentId`, and no turn boundaries: each of
      its messages is a Turn of its own. They go under the call that spawned it.
    """
    # By agent id, which the main agent has none of.
    turns: dict[str | None, list[Turn]] = {None: []}
    calls: dict[str, ToolCallBlock] = {}
    spawning_calls: dict[str, str] = {}

    # Whether the stream has the prompt the run was started with.
    first_user_seen = False
    # The turn of the main agent that is under way.
    current: Turn | None = None

    for event in events:
        event_type = event.get("type", "")
        data = event.get("data") or {}
        agent_id = event.get("agentId")
        agent_turns = turns.setdefault(agent_id, [])

        if event_type == "user.message":
            content = data.get("content") or ""
            if content.lstrip().startswith("<skill-context"):
                # Skill context injection — included as a user turn so judges
                # can see what skill content was provided to the model.
                agent_turns.append(_make_user_turn(content))
                continue
            if not first_user_seen:
                content = content or user_prompt
            if content:
                agent_turns.append(_make_user_turn(content))
            first_user_seen = True

        elif event_type == "assistant.turn_start":
            current = _make_assistant_turn(event)
            agent_turns.append(current)

        elif event_type == "assistant.turn_end":
            current = None

        elif event_type == "assistant.message":
            turn = current if agent_id is None else None
            if turn is None:
                turn = _make_assistant_turn(event)
                agent_turns.append(turn)
            _add_message(turn, event, calls)

        elif event_type == "subagent.started" and agent_id:
            spawning_calls[agent_id] = data.get("toolCallId", "")

        elif event_type == "tool.execution_start":
            call = calls.get(data.get("toolCallId", ""))
            if call is not None:
                call.started_at = _ts(event)

        elif event_type == "tool.execution_complete":
            call = calls.get(data.get("toolCallId", ""))
            if call is not None:
                _complete_call(call, event)

    # A turn cut off before the model answered holds nothing.
    turns = {
        agent_id: [turn for turn in agent_turns if turn.content]
        for agent_id, agent_turns in turns.items()
    }
    for agent_id, call_id in spawning_calls.items():
        if call_id in calls:
            calls[call_id].subagent = turns[agent_id]

    trajectory = turns[None]
    # If no user turn was emitted at all, prepend the prompt.
    if not first_user_seen and user_prompt:
        trajectory.insert(0, _make_user_turn(user_prompt))
    return trajectory


def _make_user_turn(content: str) -> Turn:
    return Turn(role="user", content=[TextBlock(text=content)])


def _make_assistant_turn(event: dict) -> Turn:
    return Turn(role="assistant", content=[], tokens=Tokens(), started_at=_ts(event))


def _add_message(turn: Turn, event: dict, calls: dict[str, ToolCallBlock]) -> None:
    """Add what an `assistant.message` *event* says to *turn*, and the calls it
    requests to *calls* too."""
    data = event.get("data") or {}
    turn.model = data.get("model") or turn.model
    turn.tokens.output += data.get("outputTokens") or 0
    if data.get("content"):
        turn.content.append(TextBlock(text=data["content"]))
    for req in data.get("toolRequests") or []:
        call = ToolCallBlock(
            tool_use_id=req.get("toolCallId") or "",
            name=request_tool_name(req),
            input=_arguments(req),
            status="aborted",  # Until it completes.
            result="",
            started_at=_ts(event),
        )
        calls[call.tool_use_id] = call
        turn.content.append(call)
        skill = requested_skill(req)
        if skill:
            turn.skill_invocations.append(
                SkillInvocation(
                    skill_name=skill,
                    trigger_kind="skill_tool",
                    triggered_by_tool_use_id=call.tool_use_id,
                )
            )


def _complete_call(call: ToolCallBlock, event: dict) -> None:
    """Fill in *call* from its `tool.execution_complete` *event*."""
    data = event.get("data") or {}
    completed_at = _ts(event)
    if call.started_at is not None and completed_at is not None:
        call.duration_ms = int((completed_at - call.started_at) * 1000)
    if data.get("success"):
        call.status = "ok"
        call.result = (data.get("result") or {}).get("content") or ""
    else:
        error = data.get("error") or {}
        call.status = _failure_status(error.get("code"))
        call.result = error.get("message") or ""


def _failure_status(code: str | None) -> Literal["error", "permission_denied"]:
    # A call is `denied` by a rule, or for lack of anybody to ask, and
    # `rejected` by whoever was asked. A tool that ran and failed has codes of
    # its own.
    return "permission_denied" if code in ("denied", "rejected") else "error"


def _ts(event: dict) -> float | None:
    ts = event.get("timestamp")
    if isinstance(ts, str):
        # ISO-8601 strings: convert to epoch seconds for consistency.
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            return None
    if isinstance(ts, (int, float)):
        # Copilot CLI emits millisecond epoch in some events; normalise to seconds.
        return ts / 1000.0 if ts > 1e10 else ts
    return None


def _build_metrics(
    wall_time_seconds: float,
    trajectory: list[Turn],
    premium_requests: int,
) -> Metrics:
    n_tool_calls = n_tool_errors = n_permission_denied = 0
    for call in iter_tool_calls(trajectory):
        # Exclude internal framework tools from the tool-call health counts.
        if call.name in ("skill", "report_intent"):
            continue
        n_tool_calls += 1
        if call.status == "error":
            n_tool_errors += 1
        elif call.status == "permission_denied":
            n_permission_denied += 1

    return Metrics(
        wall_time_seconds=wall_time_seconds,
        tokens=Tokens(
            output=sum(t.tokens.output for t in walk_turns(trajectory) if t.tokens)
        ),
        cost_usd=None,  # Copilot CLI does not report cost
        peak_context=0,
        turn_count=sum(t.role == "assistant" for t in trajectory),
        n_tool_calls=n_tool_calls,
        n_tool_errors=n_tool_errors,
        n_permission_denied=n_permission_denied,
        raw={"premium_requests": premium_requests},
    )
