"""Copilot CLI runs against a stand-in for the CLI."""

from __future__ import annotations

import json
import os

import pytest

from agent_exam.errors import FrameworkError, ProviderTimeout, RateLimitError
from agent_exam.providers.copilot_cli.provider import CopilotCliProvider

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX executables")

_EMIT = """
import json, sys, time

def emit(type, **data):
    print(json.dumps({"type": type, "data": data}), flush=True)
"""


@pytest.fixture(autouse=True)
def _no_personal_servers(monkeypatch):
    monkeypatch.setattr(
        "agent_exam.providers.copilot_cli.provider.personal_mcp_servers", list
    )


def _invoke(cwd, prompt="hi", timeout_seconds=30, stop_on_first_trigger=False):
    return CopilotCliProvider().invoke(
        prompt=prompt,
        model="",
        cwd=cwd,
        provider_options={},
        stop_on_first_trigger=stop_on_first_trigger,
        timeout_seconds=timeout_seconds,
    )


@pytest.fixture
def cwd(tmp_path):
    cwd = tmp_path / "attempt"
    cwd.mkdir()
    return cwd


def test_the_prompt_goes_over_stdin(fake_cli, cwd):
    """A judge prompt can be longer than a command line may be."""
    fake_cli(
        "copilot",
        """
        import json, sys
        with open("seen.json", "w") as fh:
            json.dump({"argv": sys.argv[1:], "stdin": sys.stdin.read()}, fh)
        """,
    )
    prompt = "x" * 200_000
    result = _invoke(cwd, prompt)
    seen = json.loads((cwd / "seen.json").read_text())
    assert seen["stdin"] == prompt
    # With this option Copilot CLI ignores its stdin.
    assert "-p" not in seen["argv"]
    assert prompt not in seen["argv"]
    assert result.trajectory[0].content[0].text == prompt


def test_a_timeout_keeps_what_was_done(fake_cli, cwd):
    fake_cli(
        "copilot",
        _EMIT
        + """
request = {"toolCallId": "c1", "name": "bash", "arguments": {"command": "top"}}
emit("assistant.message", content="On it.", toolRequests=[request])
time.sleep(60)
""",
    )
    with pytest.raises(ProviderTimeout) as exc_info:
        _invoke(cwd, timeout_seconds=5)
    partial = exc_info.value.partial_run_result
    text, call = partial.trajectory[-1].content
    assert text.text == "On it."
    assert call.status == "aborted"
    assert partial.raw_transcript_path.is_file()


def _fail_with(error_type: str) -> str:
    return (
        _EMIT
        + f"""
emit("session.error", errorType={error_type!r}, message="Reported by the session")
sys.stderr.write("some diagnostic")
sys.exit(1)
"""
    )


def test_a_failure_says_what_the_session_reported(fake_cli, cwd):
    fake_cli("copilot", _fail_with("quota"))
    with pytest.raises(FrameworkError) as exc_info:
        _invoke(cwd)
    assert "exited with 1: Reported by the session" in str(exc_info.value)
    assert "some diagnostic" in str(exc_info.value)


def test_a_rate_limit_is_told_apart(fake_cli, cwd):
    fake_cli("copilot", _fail_with("rate_limit"))
    with pytest.raises(RateLimitError, match="Reported by the session"):
        _invoke(cwd)


def test_a_trigger_run_is_cut_at_the_first_skill(fake_cli, cwd):
    request = {"toolCallId": "c1", "name": "skill", "arguments": {"skill": "demo"}}
    fake_cli(
        "copilot",
        _EMIT
        + f"emit('assistant.message', content='', toolRequests=[{request!r}])\n"
        + "time.sleep(60)",
    )
    result = _invoke(cwd, stop_on_first_trigger=True)
    assert result.metrics.wall_time_seconds < 30
    (skill,) = [s for turn in result.trajectory for s in turn.skill_invocations]
    assert skill.skill_name == "demo"
