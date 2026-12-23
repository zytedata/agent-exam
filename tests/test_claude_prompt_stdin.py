from __future__ import annotations

import json

import pytest

from agent_exam.errors import FrameworkError
from agent_exam.providers.claude_code.provider import ClaudeCodeProvider


def test_prompt_is_fed_over_stdin_not_argv(fake_cli, cwd):
    fake_cli(
        "claude",
        """
        import json, sys
        with open("seen.json", "w") as fh:
            json.dump({"argv": sys.argv, "stdin": sys.stdin.read()}, fh)
        """,
    )
    # Larger than a pipe buffer.
    prompt = "x" * 200_000

    with pytest.raises(FrameworkError, match="session_id"):
        ClaudeCodeProvider().invoke(
            prompt=prompt,
            model="",
            cwd=cwd,
            provider_options={},
            stop_on_first_trigger=False,
            timeout_seconds=30,
        )

    seen = json.loads((cwd / "seen.json").read_text())
    assert prompt not in seen["argv"]
    assert seen["stdin"] == prompt
