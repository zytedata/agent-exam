"""Claude Code runs against a stand-in for the CLI."""

from __future__ import annotations

import os

import pytest

from agent_exam.errors import FrameworkError, ProviderTimeout, RateLimitError
from agent_exam.providers.claude_code.provider import ClaudeCodeProvider

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX executables")

_SESSION = """
import json, os, sys, time
from pathlib import Path

def emit(**event):
    print(json.dumps({"session_id": "s1", **event}), flush=True)

emit(type="system", subtype="init")
"""

_ANSWER = """
config = os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"
transcript = Path(config) / "projects" / "-encoded-cwd" / "s1.jsonl"
transcript.parent.mkdir(parents=True)
message = {"id": "m1", "content": [{"type": "text", "text": "hello"}], "usage": {}}
entry = {
    "type": "assistant", "timestamp": "2026-08-18T10:00:00Z", "message": message
}
transcript.write_text(json.dumps(entry))
"""


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)


def _invoke(cwd, timeout_seconds=30, stop_on_first_trigger=False, **provider_options):
    return ClaudeCodeProvider().invoke(
        prompt="hi",
        model="",
        cwd=cwd,
        provider_options=provider_options,
        stop_on_first_trigger=stop_on_first_trigger,
        timeout_seconds=timeout_seconds,
    )


def _text(run_result) -> str:
    return run_result.trajectory[0].content[0].text


def test_the_transcript_is_in_the_home_directory(fake_cli, cwd, tmp_path):
    fake_cli("claude", _SESSION + _ANSWER)
    result = _invoke(cwd)
    assert _text(result) == "hello"
    projects = tmp_path / "home" / ".claude" / "projects"
    assert result.raw_transcript_path == projects / "-encoded-cwd" / "s1.jsonl"


def test_the_transcript_is_in_the_configured_directory(
    fake_cli, cwd, tmp_path, monkeypatch
):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    fake_cli("claude", _SESSION + _ANSWER)
    assert _text(_invoke(cwd)) == "hello"


def test_a_task_can_configure_the_directory(fake_cli, cwd, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    fake_cli("claude", _SESSION + _ANSWER)
    own = tmp_path / "own"
    result = _invoke(cwd, env_overrides={"CLAUDE_CONFIG_DIR": str(own)})
    assert own in result.raw_transcript_path.parents


def test_a_missing_transcript_is_reported_with_where_it_was_expected(
    fake_cli, cwd, tmp_path
):
    fake_cli("claude", _SESSION)
    projects = tmp_path / "home" / ".claude" / "projects"
    with pytest.raises(FrameworkError, match="transcript not found") as exc_info:
        _invoke(cwd)
    assert str(projects) in str(exc_info.value)


def test_a_failure_says_what_claude_code_reported(fake_cli, cwd):
    fake_cli(
        "claude",
        _SESSION
        + """
emit(type="result", is_error=True, result="API Error: 500 Overloaded")
sys.stderr.write("some diagnostic")
sys.exit(1)
""",
    )
    with pytest.raises(FrameworkError) as exc_info:
        _invoke(cwd)
    assert "exited with 1: API Error: 500 Overloaded" in str(exc_info.value)
    assert "some diagnostic" in str(exc_info.value)


def test_a_rate_limit_is_told_apart(fake_cli, cwd):
    fake_cli(
        "claude",
        _SESSION
        + """
emit(type="result", is_error=True, api_error_status=429, result="Too many requests")
sys.exit(1)
""",
    )
    with pytest.raises(RateLimitError, match="Too many requests"):
        _invoke(cwd)


def test_a_timeout_keeps_what_was_done(fake_cli, cwd):
    fake_cli("claude", _SESSION + _ANSWER + "time.sleep(60)")
    with pytest.raises(ProviderTimeout) as exc_info:
        _invoke(cwd, timeout_seconds=5)
    assert _text(exc_info.value.partial_run_result) == "hello"


_SKILL_CALL = """
def stream(**event):
    emit(type="stream_event", event=event)

call = {"type": "tool_use", "id": "t1", "name": "Skill"}
stream(type="content_block_start", content_block=call)
delta = {"type": "input_json_delta", "partial_json": '{"skill": "demo"}'}
stream(type="content_block_delta", delta=delta)
time.sleep(60)
"""


def test_a_trigger_run_is_cut_at_the_first_skill(fake_cli, cwd):
    fake_cli("claude", _SESSION + _ANSWER + _SKILL_CALL)
    result = _invoke(cwd, stop_on_first_trigger=True, target_skill="demo")
    assert result.metrics.wall_time_seconds < 30
    (skill,) = [s for turn in result.trajectory for s in turn.skill_invocations]
    assert skill.skill_name == "demo"
