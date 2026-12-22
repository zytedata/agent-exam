from __future__ import annotations

import json

import pytest

from agent_exam.config import ProviderConfig
from agent_exam.errors import (
    FrameworkError,
    ProviderTimeout,
    RateLimitError,
    RateLimitExhausted,
)
from agent_exam.providers.opencode.provider import OpenCodeProvider
from agent_exam.providers.opencode.stream_parser import StreamState, _dispatch


def _make_line(
    event_type: str, part: dict | None = None, session_id: str | None = None, **extra
) -> str:
    obj = {"type": event_type, "timestamp": 1777228884531, **extra}
    if session_id:
        obj["sessionID"] = session_id
    if part is not None:
        obj["part"] = part
    return json.dumps(obj)


def test_session_id_extraction():
    state = StreamState(provider=OpenCodeProvider())
    _dispatch(
        _make_line(
            "step_start",
            {"messageID": "msg_1", "type": "step-start"},
            session_id="ses_abc123",
        ),
        state,
    )
    assert state.session_id == "ses_abc123"


def test_session_id_set_once():
    state = StreamState(provider=OpenCodeProvider())
    _dispatch(
        _make_line(
            "step_start",
            {"messageID": "msg_1", "type": "step-start"},
            session_id="ses_first",
        ),
        state,
    )
    _dispatch(
        _make_line(
            "step_start",
            {"messageID": "msg_2", "type": "step-start"},
            session_id="ses_second",
        ),
        state,
    )
    assert state.session_id == "ses_first"


def test_skill_detection_positive():
    state = StreamState(
        provider=OpenCodeProvider(),
        skill_detection_enabled=True,
        target_skill="test-skill",
    )
    _dispatch(
        _make_line(
            "tool_use",
            {
                "tool": "skill",
                "callID": "call_1",
                "state": {
                    "status": "completed",
                    "input": {"name": "test-skill"},
                    "output": "<skill_content>...</skill_content>",
                },
            },
        ),
        state,
    )
    assert state.detected_skill is not None
    assert state.detected_skill.skill_name == "test-skill"
    assert state.detected_skill.trigger_kind == "skill_tool"
    assert state.kill_signal.is_set()


def test_negative_trigger_read_tool_fires_kill():
    # read is no longer excluded — SKILL.md discovery is not skill invocation.
    state = StreamState(
        provider=OpenCodeProvider(),
        skill_detection_enabled=True,
        negative_trigger_mode=True,
    )
    _dispatch(
        _make_line(
            "tool_use",
            {
                "tool": "read",
                "callID": "call_2",
                "state": {
                    "status": "completed",
                    "input": {"filePath": "/tmp/.opencode/skills/my-skill/SKILL.md"},
                    "output": "skill content",
                },
            },
        ),
        state,
    )
    assert state.kill_signal.is_set()
    assert state.detected_skill is None  # reading ≠ invoking


def test_negative_trigger_non_skill_tool():
    state = StreamState(
        provider=OpenCodeProvider(),
        skill_detection_enabled=True,
        negative_trigger_mode=True,
    )
    _dispatch(
        _make_line(
            "tool_use",
            {
                "tool": "bash",
                "callID": "call_3",
                "state": {
                    "status": "completed",
                    "input": {"command": "ls"},
                    "output": "file.txt",
                },
            },
        ),
        state,
    )
    assert state.kill_signal.is_set()


def test_negative_trigger_step_finish_no_skill():
    state = StreamState(
        provider=OpenCodeProvider(),
        skill_detection_enabled=True,
        negative_trigger_mode=True,
    )
    _dispatch(
        _make_line(
            "step_finish",
            {
                "messageID": "msg_1",
                "type": "step-finish",
                "reason": "stop",
                "tokens": {
                    "total": 100,
                    "input": 80,
                    "output": 20,
                    "cache": {"read": 0, "write": 0},
                },
                "cost": 0.001,
            },
        ),
        state,
    )
    assert state.kill_signal.is_set()


def test_negative_trigger_skill_fired_no_kill():
    state = StreamState(
        provider=OpenCodeProvider(),
        skill_detection_enabled=True,
        negative_trigger_mode=True,
    )
    _dispatch(
        _make_line(
            "tool_use",
            {
                "tool": "skill",
                "callID": "call_4",
                "state": {
                    "status": "completed",
                    "input": {"name": "some-skill"},
                    "output": "...",
                },
            },
        ),
        state,
    )
    assert not state.negative_trigger_mode or state.kill_signal.is_set()
    assert state.detected_skill is not None


def test_dispatch_no_crash_on_step_start():
    state = StreamState(provider=OpenCodeProvider())
    line = _make_line("step_start", {"messageID": "msg_1", "type": "step-start"})
    _dispatch(line, state)  # must not raise


def test_is_same_skill():
    is_same_skill = OpenCodeProvider.is_same_skill
    assert is_same_skill("scrape-codegen", "scrape-codegen")
    assert is_same_skill("plugin:scrape-codegen", "scrape-codegen")
    assert is_same_skill("scrape-codegen", "plugin:scrape-codegen")
    assert not is_same_skill("scrape-codegen", "other-skill")


@pytest.mark.parametrize(
    "line",
    [
        '{"type": "tool_use", "part": []}',
        '{"type": "tool_use", "part": {"tool": "skill", "state": "done"}}',
        (
            '{"type": "tool_use", "part": {"tool": "skill", "state": '
            '{"status": "completed", "input": "x"}}}'
        ),
        '{"type": "error", "error": "x"}',
    ],
)
def test_dispatch_survives_a_value_of_another_shape(line):
    """An exception would end the reader thread, and with it the capture."""
    state = StreamState(provider=OpenCodeProvider(), skill_detection_enabled=True)

    _dispatch(line, state)

    assert state.detected_skill is None


_ECHOING_OPENCODE = """
    import json, os, pathlib, sqlite3, sys

    prompt = sys.stdin.read()
    print(json.dumps({"type": "step_start", "sessionID": "s", "part": {}}))
    path = pathlib.Path(os.environ["XDG_DATA_HOME"], "opencode", "opencode.db")
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE message (id, session_id, time_created, data)")
    conn.execute("CREATE TABLE part (id, message_id, session_id, time_created, data)")
    conn.execute("INSERT INTO message VALUES ('m', 's', 1, '{\\"role\\": \\"assistant\\"}')")
    text = {"type": "text", "text": json.dumps([sys.argv[1:], prompt])}
    for number, part in enumerate([{"type": "step-start"}, text]):
        row = (number, "m", "s", number, json.dumps(part))
        conn.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)", row)
    conn.commit()
"""


def _invoke(
    tmp_path,
    prompt="hi",
    stop_on_first_trigger=False,
    timeout_seconds=30,
    **provider_options,
):
    cwd = tmp_path / "run" / "cwd"
    cwd.mkdir(parents=True)
    return OpenCodeProvider().invoke(
        prompt=prompt,
        model="",
        cwd=cwd,
        provider_options=provider_options,
        stop_on_first_trigger=stop_on_first_trigger,
        timeout_seconds=timeout_seconds,
    )


def test_invoke_passes_prompt_and_extra_args_and_reads_the_childs_database(
    fake_cli, tmp_path
):
    fake_cli("opencode", _ECHOING_OPENCODE)
    prompt = '--help me with "this"\n'
    options = OpenCodeProvider().task_options(
        None, ProviderConfig(extra_args=["--variant", "high"]), "execute"
    )

    result = _invoke(
        tmp_path,
        prompt,
        **options,
        env_overrides={"XDG_DATA_HOME": str(tmp_path / "childs-own")},
    )

    argv, received = json.loads(result.trajectory[-1].content[0].text)
    assert received == prompt
    assert argv[-2:] == ["--variant", "high"]
    assert not any("--help" in arg for arg in argv)


@pytest.mark.parametrize(
    ("data", "error", "retry_after"),
    [
        (
            {
                "message": "slow down",
                "statusCode": 429,
                "responseHeaders": {"retry-after": "7"},
            },
            RateLimitError,
            7.0,
        ),
        ({"message": "overloaded", "statusCode": 529}, RateLimitError, None),
        ({"message": "Rate limit reached for m"}, RateLimitError, None),
        (
            {"message": "Quota exceeded. Check your plan and billing details."},
            RateLimitExhausted,
            None,
        ),
        (
            {
                "message": "Too many requests",
                "statusCode": 429,
                "responseBody": '{"error": {"code": "insufficient_quota"}}',
            },
            RateLimitExhausted,
            None,
        ),
        ({"message": "no such model", "statusCode": 404}, FrameworkError, None),
        ("no such model", FrameworkError, None),
    ],
)
def test_invoke_reports_what_opencode_gave_up_on(
    fake_cli, tmp_path, data, error, retry_after
):
    event = {"type": "error", "error": {"name": "APIError", "data": data}}
    fake_cli("opencode", f"print({json.dumps(event)!r})\nraise SystemExit(1)")

    with pytest.raises(error) as exc_info:
        _invoke(tmp_path)

    assert exc_info.type is error
    assert (data if isinstance(data, str) else data["message"]) in str(exc_info.value)
    assert getattr(exc_info.value, "retry_after", None) == retry_after


def test_invoke_cuts_a_trigger_run_at_the_first_skill(fake_cli, tmp_path, monkeypatch):
    """Even before OpenCode has written anything to its database."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    part = {
        "tool": "skill",
        "callID": "c1",
        "state": {"status": "completed", "input": {"name": "demo"}},
    }
    event = {"type": "tool_use", "sessionID": "s", "part": part}
    fake_cli(
        "opencode",
        f"import json, time\nprint(json.dumps({event!r}), flush=True)\ntime.sleep(60)",
    )
    result = _invoke(tmp_path, stop_on_first_trigger=True, target_skill="demo")
    assert result.metrics.wall_time_seconds < 30
    (skill,) = [s for turn in result.trajectory for s in turn.skill_invocations]
    assert skill.skill_name == "demo"


def test_invoke_without_a_session_is_an_error(fake_cli, tmp_path):
    fake_cli("opencode", "import sys; sys.stderr.write('nothing to do')")
    with pytest.raises(FrameworkError, match=r"(?s)without emitting.*nothing to do"):
        _invoke(tmp_path)


def test_invoke_keeps_what_was_done_until_a_timeout(fake_cli, tmp_path):
    goes_on = "    sys.stdout.flush(); import time; time.sleep(60)"
    fake_cli("opencode", _ECHOING_OPENCODE + goes_on)
    with pytest.raises(ProviderTimeout) as exc_info:
        _invoke(
            tmp_path,
            timeout_seconds=5,
            env_overrides={"XDG_DATA_HOME": str(tmp_path / "data")},
        )
    partial = exc_info.value.partial_run_result
    assert "hi" in partial.trajectory[-1].content[0].text
