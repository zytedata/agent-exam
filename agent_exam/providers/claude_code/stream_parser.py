from __future__ import annotations

import json
from dataclasses import dataclass
from typing import IO

from ...mcp import server_status_map, settles_tool_trigger
from ...schemas import SkillInvocation
from ..harness_run import HarnessState, iter_lines
from .skill_detect import detect_from_partial


@dataclass
class StreamState(HarnessState):
    """What the reader thread learns from Claude Code's event stream."""

    session_id: str | None = None
    total_cost_usd: float | None = None
    result_is_error: bool = False
    result_subtype: str | None = None
    api_error_status: int | None = None
    result_error: str | None = None
    detected_skill: SkillInvocation | None = None
    # The tool a tool-target run was cut on. The kill lands before Claude Code
    # writes the call to the transcript.
    detected_tool: str | None = None

    # Internal cursor for the current tool_use being streamed.
    _cur_tool_name: str | None = None
    _cur_tool_use_id: str | None = None
    _cur_accumulated: str = ""
    # Whether the message being streamed calls a tool.
    _calls_tool: bool = False


def drain_stream(stdout: IO[bytes], state: StreamState) -> None:
    """Read NDJSON lines from `stdout`, extracting fields we care about.

    Runs in a reader thread. Claude Code emits one JSON object per line; we
    only care about a few fields (`session_id` early on, `total_cost_usd`
    and `is_error` from the final `result` event). Everything else is
    discarded so the pipe can't block the subprocess.
    """
    for line in iter_lines(stdout):
        _dispatch(line, state)


def _dispatch(line: str, state: StreamState) -> None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return
    sid = event.get("session_id")
    if sid and state.session_id is None:
        state.session_id = sid
    if event.get("type") == "system" and event.get("subtype") == "init":
        statuses = server_status_map(event.get("mcp_servers"))
        if statuses is not None:
            state.mcp_server_status = statuses
    elif event.get("type") == "result":
        state.total_cost_usd = event.get("total_cost_usd")
        state.result_is_error = bool(event.get("is_error"))
        state.result_subtype = event.get("subtype")
        status = event.get("api_error_status")
        if isinstance(status, int):
            state.api_error_status = status
        err = event.get("result") if state.result_is_error else None
        if isinstance(err, str):
            state.result_error = err
    elif state.skill_detection_enabled and event.get("type") == "stream_event":
        _dispatch_skill_detection(event.get("event") or {}, state)


def _dispatch_skill_detection(se: dict, state: StreamState) -> None:
    se_type = se.get("type")
    if se_type == "content_block_start":
        cb = se.get("content_block") or {}
        if cb.get("type") == "tool_use":
            name = cb.get("name", "")
            state._calls_tool = True
            if state.target_tool:
                # What follows the first detection, before the process is
                # gone, is not what settled the trigger.
                if state.detected_tool is None and settles_tool_trigger(
                    name, state.target_tool, state.negative_trigger_mode
                ):
                    state.detected_tool = name
                    state.kill_signal.set()
            elif name in ("Skill", "Read"):
                state._cur_tool_name = name
                state._cur_tool_use_id = cb.get("id", "")
                state._cur_accumulated = ""
            else:
                state._cur_tool_name = None
                state._cur_accumulated = ""
                # Negative-trigger mode: any non-Skill/Read tool use
                # means the agent routed elsewhere — settle now.
                if state.negative_trigger_mode:
                    state.kill_signal.set()
    elif se_type == "content_block_delta" and state._cur_tool_name:
        delta = se.get("delta") or {}
        if delta.get("type") == "input_json_delta":
            state._cur_accumulated += delta.get("partial_json", "")
            skill = detect_from_partial(state._cur_tool_name, state._cur_accumulated)
            if skill is not None and state.detected_skill is None:
                # Kill on ANY skill invocation, not just the target. Which
                # skill fired is a property of the run; the `first_skill` /
                # `skill_not_invoked` assertions decide pass/fail against
                # the target. Early-killing wrong-skill invocations avoids
                # burning the rest of the wall-clock budget after the
                # eval's answer is already determined.
                state.detected_skill = SkillInvocation(
                    skill_name=skill,
                    trigger_kind="skill_tool"
                    if state._cur_tool_name == "Skill"
                    else "skill_md_read",
                    triggered_by_tool_use_id=state._cur_tool_use_id,
                )
                state.kill_signal.set()
    elif se_type in ("content_block_stop", "message_stop"):
        state._cur_tool_name = None
        state._cur_tool_use_id = None
        state._cur_accumulated = ""
        if se_type == "message_stop":
            # Negative-trigger mode: a message that calls no tool ends the
            # turn, and with no skill fired that is a decisive "skill didn't
            # route here" signal. After a `Read` the agent goes on, and can
            # still fire one; any other tool has settled it by now. A tool
            # target settles on the target call or on the run ending of its
            # own accord, so message_stop decides nothing there.
            if (
                state.negative_trigger_mode
                and state.target_tool is None
                and not state._calls_tool
            ):
                state.kill_signal.set()
            state._calls_tool = False
