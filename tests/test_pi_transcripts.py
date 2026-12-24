"""Trajectories and metrics built from pi's event stream.

The two streams under `data/` are recorded runs, minus the partial events, the
system prompt and the paths of the machine they ran on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_exam.providers.pi.stream_parser import StreamState, _dispatch
from agent_exam.providers.pi.tool_names import ToolNames
from agent_exam.providers.pi.transcripts import build_run_result
from agent_exam.schemas import TextBlock, ThinkingBlock, ToolCallBlock

_DATA = Path(__file__).parent / "data"


def _load(name: str, servers=()):
    state = StreamState(tool_names=ToolNames(servers))
    for line in (_DATA / name).read_text().splitlines():
        _dispatch(line, state)
    return build_run_result(state, 12.5, "the prompt")


def _build(*events: dict, servers=("my-files",)):
    state = StreamState(tool_names=ToolNames(servers))
    for event in events:
        _dispatch(json.dumps(event), state)
    return build_run_result(state, 1.0, "the prompt")


def _message(role: str, *blocks: dict, **fields) -> dict:
    message = {"role": role, "content": list(blocks), **fields}
    return {"type": "message_end", "message": message}


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _call(call_id: str, name: str, **arguments) -> dict:
    return {"type": "toolCall", "id": call_id, "name": name, "arguments": arguments}


def _end(call_id: str, name: str, *content: dict, **fields) -> dict:
    return {
        "type": "tool_execution_end",
        "toolCallId": call_id,
        "toolName": name,
        "result": {"content": list(content), "details": {}},
        "isError": False,
        **fields,
    }


def _tool_calls(result) -> list[ToolCallBlock]:
    return [
        block
        for turn in result.trajectory
        for block in turn.content
        if isinstance(block, ToolCallBlock)
    ]


def test_skill_run():
    result = _load("pi_skill_stream.jsonl")

    roles = [turn.role for turn in result.trajectory]
    assert roles == ["user", "assistant", "assistant", "assistant", "assistant"]
    assert result.model == "opencode-go/deepseek-v4.1-flash"
    assert [
        (skill.skill_name, skill.trigger_kind)
        for turn in result.trajectory
        for skill in turn.skill_invocations
    ] == [("release-notes", "skill_md_read")]

    calls = _tool_calls(result)
    assert [c.name for c in calls] == ["read", "read", "bash", "write"]
    assert {c.status for c in calls} == {"ok"}
    assert calls[1].result == "fix crash on empty input\n"
    assert calls[2].duration_ms == 25
    assert isinstance(result.trajectory[2].content[0], ThinkingBlock)
    assert isinstance(result.trajectory[-1].content[-1], TextBlock)

    # Everything on the same clock, and in order.
    times = [turn.started_at for turn in result.trajectory]
    assert times == sorted(times)
    assert times[1] < calls[0].started_at < times[2]


def test_skill_run_metrics():
    result = _load("pi_skill_stream.jsonl")
    usages = [
        event["message"]["usage"]
        for event in map(
            json.loads, (_DATA / "pi_skill_stream.jsonl").read_text().splitlines()
        )
        if (event.get("message") or {}).get("role") == "assistant"
    ]

    metrics = result.metrics

    assert metrics.wall_time_seconds == 12.5
    assert metrics.turn_count == 4
    assert metrics.n_tool_calls == 4
    assert metrics.tokens.output == sum(u["output"] for u in usages)
    assert metrics.tokens.cache_read == sum(u["cacheRead"] for u in usages)
    assert metrics.cost_usd == pytest.approx(sum(u["cost"]["total"] for u in usages))
    assert metrics.peak_context == max(u["totalTokens"] for u in usages)


def test_mcp_run_shows_the_calls_a_script_made():
    """MCP tools are called from scripts, and renamed for the purpose."""
    result = _load("pi_mcp_stream.jsonl", servers=["my-files", "broken"])

    calls = _tool_calls(result)
    assert [c.name for c in calls] == [
        "codemode",
        "codemode",
        "mcp__my-files__search",
        "codemode",
        "mcp__my-files__get-doc",
    ]
    assert calls[2].input == {"query": "March invoice"}
    assert calls[2].result == "doc-7: March invoice"
    assert {c.status for c in calls} == {"ok"}


def test_nested_calls_stay_with_the_script_that_made_them():
    def start(call_id: str, parent: str) -> dict:
        return {
            "type": "tool_execution_start",
            "toolCallId": call_id,
            "toolName": "read",
            "args": {"path": call_id},
            "parentToolCallId": parent,
        }

    result = _build(
        _message("assistant", _call("a", "codemode"), _call("b", "codemode")),
        start("b/1", "b"),
        start("a/1", "a"),
        start("a/2", "a"),
        start("x/1", "unknown"),
    )

    ids = [c.tool_use_id for c in _tool_calls(result)]
    assert ids == ["a", "a/1", "a/2", "b", "b/1"]


def test_call_outcomes():
    result = _build(
        _message(
            "assistant",
            _call("ok", "read"),
            _call("error", "read"),
            _call("rejected", "raed"),
            _call("aborted", "bash"),
        ),
        _end("ok", "read", _text("a"), _text("b"), durationMs=2.6),
        _end("error", "read", _text("ENOENT"), isError=True, durationMs=1),
        # Only calls that ran are timed.
        _end("rejected", "raed", _text("Tool raed not found"), isError=True),
    )

    calls = _tool_calls(result)
    assert [c.status for c in calls] == [c.tool_use_id for c in calls]
    assert (calls[0].result, calls[0].duration_ms) == ("a\nb", 3)
    assert calls[1].result == "ENOENT"
    metrics = result.metrics
    assert (metrics.n_tool_calls, metrics.n_tool_errors) == (4, 1)
    assert metrics.n_tool_rejected == 1


def test_images_are_named_rather_than_inlined():
    image = {"type": "image", "data": "AAAA" * 4, "mimeType": "image/png"}

    result = _build(
        _message("assistant", _call("c", "read")),
        _end("c", "read", _text("Read image file"), image, durationMs=1),
    )

    (call,) = _tool_calls(result)
    assert call.result == "Read image file\n[image: image/png, 12 bytes]"


def test_ids_reused_across_turns_do_not_mix_up_results():
    """Some models number the calls of each response from zero."""
    result = _build(
        _message("assistant", _call("call_0", "read", path="a")),
        _end("call_0", "read", _text("A"), durationMs=1),
        _message("assistant", _call("call_0", "read", path="b")),
        _end("call_0", "read", _text("B"), durationMs=1),
    )

    calls = [(c.input["path"], c.result) for c in _tool_calls(result)]
    assert calls == [("a", "A"), ("b", "B")]


@pytest.mark.parametrize(
    ("stop_reason", "retry"),
    [
        ("error", {"type": "auto_retry_start", "attempt": 1}),
        ("length", {"type": "compaction_end", "reason": "overflow", "willRetry": True}),
    ],
)
def test_a_retried_response_leaves_the_trajectory_but_not_the_bill(stop_reason, retry):
    usage = {"input": 10, "output": 5, "totalTokens": 15, "cost": {"total": 0.25}}

    result = _build(
        _message("user", _text("hi")),
        _message("assistant", _text("partial"), stopReason=stop_reason, usage=usage),
        retry,
        _message("assistant", _text("whole"), stopReason="stop", usage=usage),
    )

    texts = [turn.content[0].text for turn in result.trajectory]
    assert texts == ["hi", "whole"]
    assert result.metrics.turn_count == 1
    assert result.metrics.tokens.output == 10
    assert result.metrics.cost_usd == 0.5


def test_calls_to_the_model_outside_of_turns_are_paid_for_too():
    """Those that a tool made, that summarized a long conversation, and that kept
    the prompt cache warm."""

    def usage(tokens: int) -> dict:
        return {"input": tokens, "totalTokens": tokens, "cost": {"total": tokens / 8}}

    result = _build(
        _message("assistant", _call("c", "codemode"), usage=usage(10)),
        _end("c", "codemode", _text("ok"), durationMs=1),
        _message("toolResult", _text("ok"), toolCallId="c", usage=usage(200)),
        {"type": "compaction_end", "result": {"summary": "…", "usage": usage(20)}},
        {"type": "compaction_end", "aborted": True, "willRetry": False},
        {"type": "entry_appended", "entry": {"type": "usage", "usage": usage(8)}},
        {"type": "entry_appended", "entry": {"type": "custom", "data": {}}},
        _message("assistant", _text("done"), usage=usage(2)),
    )

    assert result.metrics.tokens.input == 240
    assert result.metrics.cost_usd == 30
    assert result.metrics.peak_context == 10
    assert result.metrics.turn_count == 2


def test_events_about_nothing_known_are_passed_over():
    result = _build(
        {"type": "auto_retry_start", "attempt": 1},
        _message("system", _text("be helpful")),
        _message("user", content="hi"),
        _message("assistant", {"type": "from-the-future"}, _text("hello")),
        _end("x", "read", _text("?"), durationMs=1),
        _message("toolResult", _text("?"), toolCallId="x", timestamp=1),
    )

    assert [turn.content for turn in result.trajectory] == [
        [TextBlock(text="hi")],
        [TextBlock(text="hello")],
    ]


def test_cost_is_unknown_when_pi_reports_none():
    assert _build(_message("assistant", _text("hi"))).metrics.cost_usd is None


def test_an_explicit_skill_command_is_an_invocation():
    location = "/tmp/x/.pi/skills/my-dir/SKILL.md"
    text = f'<skill name="declared" location="{location}">\n# Hi\n</skill>\n\ngo'

    result = _build(_message("user", _text(text)))

    (skill,) = result.trajectory[0].skill_invocations
    assert (skill.skill_name, skill.trigger_kind) == ("my-dir", "explicit_skill")


def test_the_prompt_stands_in_for_a_missing_user_message():
    result = _build(_message("assistant", _text("hi")))

    assert [turn.role for turn in result.trajectory] == ["user", "assistant"]
    assert result.trajectory[0].content[0].text == "the prompt"


def test_a_failed_mcp_call_is_still_named_after_its_server():
    """Without a result to spell it out, only the server can be restored."""
    result = _build(
        _message("assistant", _call("c", "mcp__my_files__get_doc")),
        _end("c", "mcp__my_files__get_doc", _text("id: missing"), isError=True),
    )

    assert [c.name for c in _tool_calls(result)] == ["mcp__my-files__get_doc"]
