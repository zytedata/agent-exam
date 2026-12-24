from __future__ import annotations

import contextlib
import json
import re
import sqlite3

import pytest

from agent_exam.errors import FrameworkError
from agent_exam.providers.opencode.provider import OpenCodeProvider
from agent_exam.providers.opencode.stream_parser import StreamState
from agent_exam.providers.opencode.transcripts import build_run_result
from agent_exam.schemas import SkillInvocation, TextBlock, ThinkingBlock
from agent_exam.trajectory_walk import iter_tool_calls

_START = 1777228884000


def _write_database(path, sessions: dict[str, list[tuple[dict, list[dict]]]]) -> None:
    """Write an OpenCode database with *sessions*: session id -> messages, each
    with its parts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE session_message (id, session_id, type, seq, data)")
        conn.execute(
            "CREATE TABLE session_part (message_id, session_id, ordinal, data)"
        )
        for session_id, messages in sessions.items():
            for seq, (message, parts) in enumerate(messages):
                message_id = f"msg_{session_id}_{seq}"
                data = dict(message)
                conn.execute(
                    "INSERT INTO session_message VALUES (?, ?, ?, ?, ?)",
                    (message_id, session_id, data.pop("type"), seq, json.dumps(data)),
                )
                for ordinal, part in enumerate(parts):
                    conn.execute(
                        "INSERT INTO session_part VALUES (?, ?, ?, ?)",
                        (message_id, session_id, ordinal, json.dumps(part)),
                    )
        conn.commit()


def _message(*parts: dict, **fields) -> tuple[dict, list[dict]]:
    message = {
        "type": "assistant",
        "time": {"created": _START},
        "model": {"id": "m", "providerID": "p", "variant": "default"},
        "content": [],
        "cost": 0.5,
        "tokens": {
            "input": 10,
            "output": 1,
            "reasoning": 2,
            "cache": {"read": 30, "write": 4},
        },
        **fields,
    }
    return message, list(parts)


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _said(text: str, type_: str = "user") -> tuple[dict, list[dict]]:
    return {"type": type_, "time": {"created": _START}, "text": text}, []


def _call(tool: str, call_id: str = "c1", input_: dict | str = "", **state) -> dict:
    state = {"status": "completed", "input": input_ or {}, "content": [], **state}
    return {
        "type": "tool",
        "id": call_id,
        "name": tool,
        "state": state,
        "time": {
            "created": _START,
            "ran": _START + 1000,
            "completed": _START + 1250,
        },
    }


def _failed(type_: str, message: str = "no", **state) -> dict:
    error = {"type": type_, "message": message}
    return _call("shell", status="error", error=error, **state)


def _subagent(call_id: str, session_id: str) -> dict:
    metadata = {"sessionID": session_id, "status": "running"}
    return _call("subagent", call_id, metadata=metadata)


def _result(tmp_path, *messages, prompt="go", subagents=None, **kwargs):
    data_home = tmp_path / "data"
    _write_database(
        data_home / "opencode" / "opencode.db",
        {"ses_main": list(messages), **(subagents or {})},
    )
    state = StreamState(provider=OpenCodeProvider(), session_id="ses_main")
    return build_run_result(
        state,
        wall_time_seconds=1.0,
        user_prompt=prompt,
        env={"XDG_DATA_HOME": str(data_home)},
        **kwargs,
    )


def _tool_call(tmp_path, part: dict):
    (call,) = iter_tool_calls(_result(tmp_path, _message(part)).trajectory)
    return call


def test_messages_become_turns(tmp_path):
    result = _result(
        tmp_path,
        _said("go\n"),
        _said("instructions changed", type_="system"),
        _message({"type": "reasoning", "text": "hm"}, _text("Running"), _call("shell")),
        _message(_text("done")),
        _said("", type_="idle"),
    )

    prompt, first, second = result.trajectory
    # As it was given, whatever OpenCode made of it.
    assert (prompt.role, prompt.content) == ("user", [TextBlock(text="go")])
    assert first.content[:2] == [ThinkingBlock(text="hm"), TextBlock(text="Running")]
    assert first.content[2].name == "shell"
    assert first.started_at == _START / 1000
    assert first.model == result.model == "p/m"
    assert first.context == 47
    assert (first.tokens.input, first.tokens.output) == (10, 1)
    assert first.tokens.cache_read == 30
    assert second.content == [TextBlock(text="done")]


def test_metrics_cover_all_requests(tmp_path):
    compaction = _message(type="compaction", cost=0.25)
    metrics = _result(
        tmp_path, _message(_call("shell")), compaction, _message(_text("done"))
    ).metrics

    assert (metrics.tokens.input, metrics.tokens.output) == (30, 3)
    assert metrics.tokens.cache_read == 90
    assert metrics.raw == {"cache_write": 12, "reasoning": 6}
    assert metrics.cost_usd == 1.25
    assert metrics.peak_context == 47
    assert metrics.turn_count == 2
    assert metrics.n_tool_calls == 1


def test_a_free_model_costs_nothing(tmp_path):
    result = _result(tmp_path, _message(_text("done"), cost=0))
    assert result.metrics.cost_usd == 0


def test_a_step_that_was_cut_short_has_no_usage(tmp_path):
    message, parts = _message(_text("Let me"))
    del message["cost"], message["tokens"]
    result = _result(tmp_path, (message, parts), interrupted=True)

    assert result.trajectory[1].tokens is None
    assert result.trajectory[1].context is None
    assert result.metrics.cost_usd is None
    assert result.metrics.peak_context == 0


def test_completed_call(tmp_path):
    content = [_text("out"), {"type": "file", "uri": "x"}, _text("Exit code: 3")]
    call = _tool_call(
        tmp_path, _call("shell", "c7", {"command": "ls"}, content=content)
    )
    assert (call.tool_use_id, call.name, call.input) == (
        "c7",
        "shell",
        {"command": "ls"},
    )
    assert (call.status, call.result) == ("ok", "out\nExit code: 3")
    assert call.started_at == _START / 1000 + 1
    assert call.duration_ms == 250


@pytest.mark.parametrize(
    ("part", "status"),
    [
        (_failed("tool.execution"), "error"),
        (_failed("permission.rejected"), "permission_denied"),
        (_failed("aborted"), "aborted"),
        (_failed("tool.execution", metadata={"interrupted": True}), "aborted"),
    ],
)
def test_status_of_a_failed_call(tmp_path, part, status):
    call = _tool_call(tmp_path, part)
    assert (call.status, call.result) == (status, "no")


@pytest.mark.parametrize(
    ("status", "input_"), [("streaming", '{"comm'), ("running", {"command": "ls"})]
)
def test_unfinished_call_is_aborted(tmp_path, status, input_):
    part = _call("shell", input_=input_, status=status)
    part["time"] = {"created": _START}
    call = _tool_call(tmp_path, part)
    assert (call.status, call.result, call.duration_ms) == ("aborted", "", None)
    assert call.input == ({} if status == "streaming" else input_)


def test_skill_calls_are_invocations_and_not_tool_calls(tmp_path):
    result = _result(
        tmp_path,
        # Reading about a skill is not using it.
        _message(_call("read", "c1", {"path": "/x/skills/other/SKILL.md"})),
        _message(_call("skill", "c2", {"id": "demo"})),
    )
    assert [
        (inv.skill_name, inv.trigger_kind, inv.triggered_by_tool_use_id)
        for turn in result.trajectory
        for inv in turn.skill_invocations
    ] == [("demo", "skill_tool", "c2")]
    assert result.metrics.n_tool_calls == 1


def test_skill_that_only_the_stream_has_is_recorded():
    """The kill can beat the database."""
    result = build_run_result(
        StreamState(provider=OpenCodeProvider()),
        wall_time_seconds=1.0,
        stream_detected_skill=SkillInvocation("demo", "skill_tool", "c1"),
    )
    (turn,) = result.trajectory
    assert [inv.skill_name for inv in turn.skill_invocations] == ["demo"]


def test_skill_used_by_a_subagent_is_recorded_on_its_turn(tmp_path):
    result = _result(
        tmp_path,
        _message(_subagent("c1", "ses_sub")),
        subagents={
            "ses_sub": [_said("p"), _message(_call("skill", "c2", {"id": "s"}))]
        },
        stream_detected_skill=SkillInvocation("s", "skill_tool", "c2"),
    )

    call = result.trajectory[1].content[0]
    assert result.trajectory[1].skill_invocations == []
    assert [inv.skill_name for inv in call.subagent[1].skill_invocations] == ["s"]


def test_agent_hears_from_its_subagent_in_a_turn_of_its_own(tmp_path):
    """The call returns before the subagent has done anything."""
    result = _result(
        tmp_path,
        _said("go"),
        _message(_subagent("c1", "ses_sub")),
        _said("<background-result>42</background-result>", type_="synthetic"),
        _message(_text("It is 42")),
        subagents={"ses_sub": [_message(_text("42"))]},
    )
    assert [turn.role for turn in result.trajectory] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "42" in result.trajectory[2].content[0].text


def test_nested_subagent_is_attached_and_counted(tmp_path):
    result = _result(
        tmp_path,
        _message(_subagent("c1", "ses_sub")),
        subagents={
            "ses_sub": [_message(_subagent("c2", "ses_nested"))],
            "ses_nested": [_message(_call("shell", "c3"))],
        },
    )

    names = [call.name for call in iter_tool_calls(result.trajectory)]
    assert names == ["subagent", "subagent", "shell"]
    assert result.metrics.n_tool_calls == 3
    assert result.metrics.tokens.input == 30
    assert result.metrics.cost_usd == 1.5


def test_subagent_with_a_follow_up_is_counted_once(tmp_path):
    """Both calls name the same session, which holds the turns of both."""
    result = _result(
        tmp_path,
        _message(_subagent("c1", "ses_sub")),
        _message(_subagent("c2", "ses_sub")),
        subagents={
            "ses_sub": [
                _said("one"),
                _message(_text("done")),
                _said("two"),
                _message(_text("done")),
            ]
        },
    )

    first, second = iter_tool_calls(result.trajectory, include_subagents=False)
    assert [(turn.role, turn.content[0].text) for turn in first.subagent] == [
        ("user", "one"),
        ("assistant", "done"),
        ("user", "two"),
        ("assistant", "done"),
    ]
    assert second.subagent is None
    assert result.metrics.tokens.input == 40


def test_subagent_without_a_recorded_turn_is_left_out(tmp_path):
    result = _result(tmp_path, _message(_subagent("c1", "ses_sub")))
    assert result.trajectory[1].content[0].subagent is None


def test_database_rows_that_are_not_objects_are_skipped(tmp_path):
    result = _result(tmp_path, _message(_call("ls")))
    db = tmp_path / "data" / "opencode" / "opencode.db"
    with contextlib.closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT INTO session_part VALUES ('msg_ses_main_0', '', 1, '[]')")
        conn.execute("UPDATE session_part SET session_id = 'ses_main'")
        conn.execute("UPDATE session_message SET data = '{'")
        conn.commit()
    state = StreamState(provider=OpenCodeProvider(), session_id="ses_main")

    without_data = build_run_result(
        state, 1.0, env={"XDG_DATA_HOME": str(tmp_path / "data")}
    )
    assert result.metrics.n_tool_calls == without_data.metrics.n_tool_calls == 1
    assert without_data.model is None


@pytest.mark.parametrize(
    ("env", "path"),
    [
        ({}, "home/.local/share/opencode/opencode.db"),
        ({"XDG_DATA_HOME": "{tmp}/xdg"}, "xdg/opencode/opencode.db"),
        (
            {"XDG_DATA_HOME": "{tmp}/xdg", "OPENCODE_DB": "other.db"},
            "xdg/opencode/other.db",
        ),
        ({"OPENCODE_DB": "{tmp}/a b/x.db"}, "a b/x.db"),
    ],
)
def test_database_is_the_one_opencode_uses_under_its_own_environment(
    tmp_path, env, path
):
    _write_database(tmp_path / path, {"ses_main": [_message(_call("ls"))]})
    env = {name: value.format(tmp=tmp_path) for name, value in env.items()}
    state = StreamState(provider=OpenCodeProvider(), session_id="ses_main")

    result = build_run_result(state, 1.0, env={"HOME": str(tmp_path / "home"), **env})

    assert result.metrics.n_tool_calls == 1


def test_run_without_a_readable_database_is_an_error(tmp_path):
    """An empty trajectory would satisfy every assertion that something did
    not happen."""
    state = StreamState(provider=OpenCodeProvider(), session_id="ses_main")
    env = {"XDG_DATA_HOME": str(tmp_path)}
    path = str(tmp_path / "opencode" / "opencode.db")

    with pytest.raises(FrameworkError, match=re.escape(path)):
        build_run_result(state, 1.0, env=env)

    # One that was killed can have got no further than starting.
    result = build_run_result(state, 1.0, env=env, user_prompt="go", interrupted=True)
    assert [turn.role for turn in result.trajectory] == ["user"]


def test_finished_run_without_a_response_is_an_error(tmp_path):
    """As when OpenCode keeps the content somewhere else than it used to."""
    with pytest.raises(FrameworkError, match="has no response in session ses_main"):
        _result(tmp_path, _said("go"), _message())
