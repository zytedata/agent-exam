"""Trajectories built from the event stream of Copilot CLI.

The events have the fields that the schema shipped with Copilot CLI 1.0.37
(`schemas/session-events.schema.json`) gives them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_exam.assertions import first_skill, no_permission_errors
from agent_exam.providers.copilot_cli.stream_parser import StreamState, _dispatch
from agent_exam.providers.copilot_cli.transcripts import build_run_result
from agent_exam.trajectory_walk import iter_tool_calls


def _event(event_type: str, second: int = 0, agent: str | None = None, **data) -> dict:
    event = {
        "type": event_type,
        "timestamp": f"2026-08-18T10:00:{second:02}.000Z",
        "data": data,
    }
    if agent:
        event["agentId"] = agent
    return event


def _request(call_id: str, name: str, **arguments) -> dict:
    return {"toolCallId": call_id, "name": name, "arguments": arguments}


def _message(*requests: dict, second: int = 0, agent: str | None = None, **data):
    return _event(
        "assistant.message", second, agent, toolRequests=list(requests), **data
    )


def _done(call_id: str, second: int = 0, agent: str | None = None, content="ok"):
    return _event(
        "tool.execution_complete",
        second,
        agent,
        toolCallId=call_id,
        success=True,
        result={"content": content},
    )


def _failed(call_id: str, message: str, code: str) -> dict:
    return _event(
        "tool.execution_complete",
        toolCallId=call_id,
        success=False,
        error={"message": message, "code": code},
    )


def _state(*events: dict, **fields) -> StreamState:
    state = StreamState(**fields)
    for event in events:
        _dispatch(json.dumps(event), state)
    return state


def _build(*events: dict, **kwargs):
    return build_run_result(_state(*events), wall_time_seconds=1.0, **kwargs)


def _calls(run_result) -> dict:
    return {call.tool_use_id: call for call in iter_tool_calls(run_result.trajectory)}


# --- trigger settling -------------------------------------------------------


def _watch(*events: dict, negative: bool = False) -> StreamState:
    return _state(
        *events,
        skill_detection_enabled=True,
        target_skill="target",
        negative_trigger_mode=negative,
    )


def test_a_positive_case_settles_on_whichever_skill_fires_first(ctx):
    """Going on until the target fires would grade a wrong pick as a pass."""
    message = _message(_request("c1", "skill", skill="other"))
    state = _watch(message)
    assert state.kill_signal.is_set()

    # The target can still make it into the stream before the process is gone.
    _dispatch(json.dumps(_message(_request("c2", "skill", skill="target"))), state)
    result = build_run_result(state, wall_time_seconds=1.0)
    graded = first_skill.check(
        first_skill.FirstSkillConfig(skill="target"), result, Path(), ctx
    )
    assert not graded.pass_
    assert "other" in graded.reason


def test_a_positive_case_goes_on_without_a_skill():
    message = _message(_request("c1", "bash", command="ls"))
    assert not _watch(message, _event("assistant.turn_end")).kill_signal.is_set()


@pytest.mark.parametrize("event", [_message(), _event("assistant.turn_end")])
def test_a_negative_case_settles_on_the_first_message(event):
    assert _watch(event, negative=True).kill_signal.is_set()


def test_nothing_settles_when_not_watching():
    message = _message(_request("c1", "skill", skill="target"))
    assert not _state(message).kill_signal.is_set()


# --- tool calls -------------------------------------------------------------


def test_calls_keep_the_order_they_were_requested_in():
    result = _build(
        _event("assistant.turn_start"),
        _message(
            _request("c1", "bash", command="sleep 5"),
            _request("c2", "view", path="README.md"),
            content="Looking around.",
        ),
        _event("tool.execution_start", 1, toolCallId="c1"),
        _event("tool.execution_start", 1, toolCallId="c2"),
        _done("c2", 2, content="# Readme"),
        _done("c1", 6),
        _event("assistant.turn_end"),
    )
    (turn,) = result.trajectory
    assert turn.content[0].text == "Looking around."
    first, second = turn.content[1:]
    assert (first.tool_use_id, first.duration_ms) == ("c1", 5000)
    assert (second.tool_use_id, second.duration_ms) == ("c2", 1000)
    assert (second.status, second.result) == ("ok", "# Readme")


def test_a_call_that_never_returned_is_aborted():
    (call,) = _calls(_build(_message(_request("c1", "bash", command="top")))).values()
    assert (call.status, call.result) == ("aborted", "")


def test_a_call_of_unknown_origin_is_left_out():
    """Such as a command the user ran, which no message requests."""
    start = _event("tool.execution_start", toolCallId="c9")
    assert _build(start, _done("c9")).trajectory == []


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("denied", "Permission denied and could not request permission from user"),
        ("rejected", "Permission denied by user"),
    ],
)
def test_a_denied_call(cwd, code, message):
    result = _build(
        _message(_request("c1", "bash", command="git push")),
        _failed("c1", message, code),
    )
    (call,) = _calls(result).values()
    assert (call.status, call.result) == ("permission_denied", message)
    assert result.metrics.n_permission_denied == 1
    graded = no_permission_errors.check(
        no_permission_errors.NoPermissionErrorsConfig(), result, cwd
    )
    assert not graded.pass_


def test_a_failed_call_says_why():
    """What a command prints on its way out is not Copilot CLI's own denial."""
    message = "cat: /etc/shadow: Permission denied"
    result = _build(
        _message(_request("c1", "bash", command="cat /etc/shadow")),
        _failed("c1", message, "failure"),
    )
    (call,) = _calls(result).values()
    assert (call.status, call.result) == ("error", message)
    assert result.metrics.n_tool_errors == 1


def test_free_form_input_is_kept_as_a_mapping():
    request = {"toolCallId": "c1", "name": "apply_patch", "arguments": "*** Begin"}
    (call,) = _calls(_build(_message(request))).values()
    assert call.input == {"input": "*** Begin"}


# --- turns ------------------------------------------------------------------


def test_the_prompt_leads_when_the_stream_lacks_it():
    message = _message(content="hello")
    skill_context = _event("user.message", content="<skill-context name='x'>")
    roles = [
        [turn.role for turn in _build(*events, user_prompt="hi").trajectory]
        for events in (
            [message],
            [_event("user.message"), message],
            [_event("user.message", content="hi"), message],
        )
    ]
    assert roles == [["user", "assistant"]] * 3
    texts = [
        turn.content[0].text
        for turn in _build(message, skill_context, user_prompt="hi").trajectory
    ]
    assert texts == ["hi", "hello", "<skill-context name='x'>"]


def test_a_turn_without_an_answer_is_left_out():
    assert _build(_event("assistant.turn_start")).trajectory == []


# --- subagents --------------------------------------------------------------


def test_subagents_go_under_the_call_that_spawned_them():
    outer, inner = "agent-1", "agent-2"
    result = _build(
        _event("assistant.turn_start"),
        _message(_request("c1", "task", prompt="look it up"), outputTokens=10),
        _event("subagent.started", agent=outer, toolCallId="c1"),
        _message(
            _request("c2", "web_fetch"),
            _request("c3", "task"),
            agent=outer,
            outputTokens=20,
        ),
        _done("c2", agent=outer),
        _event("subagent.started", agent=inner, toolCallId="c3"),
        _message(_request("c4", "bash"), agent=inner, outputTokens=30),
        _message(agent=outer, content="found it", outputTokens=40),
        # Of a subagent whose call the stream does not have.
        _event("subagent.started", agent="agent-3", toolCallId="c99"),
        _done("c1"),
        _event("assistant.turn_end"),
        _event("assistant.turn_start"),
        _message(content="Here it is.", outputTokens=50),
    )

    assert [turn.role for turn in result.trajectory] == ["assistant", "assistant"]
    calls = _calls(result)
    assert list(calls) == ["c1", "c2", "c3", "c4"]
    first, second = calls["c1"].subagent
    assert [block.name for block in first.content] == ["web_fetch", "task"]
    assert second.content[0].text == "found it"
    ((nested,),) = [turn.content for turn in calls["c3"].subagent]
    assert nested.name == "bash"

    assert result.metrics.n_tool_calls == 4
    assert result.metrics.tokens.output == 150
    assert result.metrics.turn_count == 2


def test_events_that_say_little():
    """An empty message is no turn, and a call can lack timestamps."""
    state = StreamState()
    untimed = {
        "type": "tool.execution_complete",
        "data": {"toolCallId": "c1", "success": True, "result": {"content": "ok"}},
    }
    for event in (
        _event("session.tools_updated", model="first"),
        _event("session.tools_updated", model="second"),
        _event("user.message", content="hi"),
        _event("user.message", content=""),
        _message(_request("c1", "bash", command="ls")),
        untimed,
    ):
        _dispatch(json.dumps(event), state)
    result = build_run_result(state, 1.0, user_prompt="hi")
    assert result.model == "first"
    assert [turn.role for turn in result.trajectory] == ["user", "assistant"]
    (call,) = iter_tool_calls(result.trajectory)
    assert (call.status, call.result, call.duration_ms) == ("ok", "ok", None)
