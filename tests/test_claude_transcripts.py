from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from agent_exam.providers.claude_code.transcripts import (
    _collect_tool_results,
    build_trajectory,
    classify_tool_error,
    load_run_result,
)
from agent_exam.trajectory_walk import iter_tool_calls

if TYPE_CHECKING:
    from pathlib import Path


def _tool_result(content) -> list[dict]:
    return [
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": content}
                ]
            },
        }
    ]


def test_image_block_is_summarized_alongside_text():
    entries = _tool_result(
        [
            {"type": "text", "text": '{"url":"https://example.com/"}'},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": "x" * 16,
                },
            },
        ]
    )
    assert _collect_tool_results(entries)["t1"]["result"] == (
        '{"url":"https://example.com/"}\n[image: image/jpeg, 12 bytes]'
    )


def test_mcp_flat_block_is_summarized():
    entries = _tool_result(
        [{"type": "audio", "mimeType": "audio/wav", "data": "x" * 8}]
    )
    assert (
        _collect_tool_results(entries)["t1"]["result"] == "[audio: audio/wav, 6 bytes]"
    )


def test_unknown_block_still_leaves_a_marker():
    entries = _tool_result([{"type": "resource"}])
    assert _collect_tool_results(entries)["t1"]["result"] == "[resource]"


def _write(path: Path, *entries: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(entry, ensure_ascii=False) for entry in entries]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _at(second: int) -> str:
    return f"2026-08-18T10:00:{second:02}.000Z"


def _user(second: int, text: str = "go") -> dict:
    return {"type": "user", "timestamp": _at(second), "message": {"content": text}}


def _assistant(
    second: int, *blocks: dict, message_id: str | None = None, output_tokens: int = 1
) -> dict:
    message = {
        "model": "claude-haiku-5-5",
        "usage": {"input_tokens": 3, "output_tokens": output_tokens},
        "content": list(blocks),
    }
    if message_id:
        message["id"] = message_id
    return {"type": "assistant", "timestamp": _at(second), "message": message}


def _call(tool_use_id: str, name: str, **arguments) -> dict:
    return {"type": "tool_use", "id": tool_use_id, "name": name, "input": arguments}


def _result(second: int, tool_use_id: str, agent_id: str | None = None) -> dict:
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": "done"}
    return {
        "type": "user",
        "timestamp": _at(second),
        "message": {"content": [block]},
        "toolUseResult": {"agentId": agent_id} if agent_id else {},
    }


def _tree(trajectory) -> dict:
    """The names of the calls, those of subagents nested under theirs."""
    return {
        f"{call.tool_use_id}:{call.name}": _tree(call.subagent or [])
        for call in iter_tool_calls(trajectory, include_subagents=False)
    }


@pytest.mark.parametrize(
    "result",
    [
        "Permission for this action has been denied. Reason: it deletes data",
        "Permission to use Bash with command git push\n--force has been denied.",
        "WebFetch has been denied because Claude Code is running in don't ask mode.",
        "Agent type 'Explore' has been denied by permission rule 'Agent(Explore)'",
    ],
)
def test_denials_by_rule_and_mode(result):
    assert classify_tool_error(result) == "permission_denied"


def test_a_failure_that_mentions_a_denial_is_the_tools_own():
    assert classify_tool_error("HTTP 403: access has been denied") == "error"


def test_subagents_of_subagents_are_nested(tmp_path):
    main = _write(
        tmp_path / "s.jsonl",
        _user(0),
        _assistant(1, _call("A1", "Agent"), message_id="m1"),
        _result(20, "A1", agent_id="outer"),
    )
    _write(
        tmp_path / "s" / "subagents" / "agent-outer.jsonl",
        _user(2),
        _assistant(3, _call("A2", "Agent"), message_id="m2"),
        _result(10, "A2", agent_id="inner"),
    )
    _write(
        tmp_path / "s" / "subagents" / "agent-inner.jsonl",
        _user(4),
        # The call that spawned this subagent, repeated from its parent.
        _assistant(5, _call("A2", "Agent"), message_id="m2"),
        _assistant(6, _call("W1", "WebFetch"), message_id="m3"),
    )

    result = load_run_result(main, wall_time_seconds=1.0)

    inner = {"A2:Agent": {}, "W1:WebFetch": {}}
    assert _tree(result.trajectory) == {"A1:Agent": {"A2:Agent": inner}}
    assert result.metrics.n_tool_calls == 4


def test_subagents_still_running_at_the_end_are_kept(tmp_path):
    """Their calls have no result, which is what would have named them."""
    main = _write(
        tmp_path / "s.jsonl",
        _user(0),
        _assistant(
            1,
            _call("A1", "Agent", description="read the docs"),
            _call("A2", "Agent", description="search the web"),
            _call("S1", "Skill", skill="unrelated"),
            message_id="m1",
        ),
        _assistant(9, _call("A3", "Agent", description="wrap up"), message_id="m2"),
    )
    subagents = tmp_path / "s" / "subagents"
    for agent_id, tool, meta in (
        ("a", "WebSearch", {"description": "search the web"}),
        ("b", "Read", {}),
        # With no call left that could have spawned it.
        ("c", "Bash", {}),
    ):
        _write(
            subagents / f"agent-{agent_id}.jsonl",
            _user(2),
            _assistant(3, _call(f"T-{agent_id}", tool), message_id=f"m-{agent_id}"),
        )
        _write(subagents / f"agent-{agent_id}.meta.json", meta)

    result = load_run_result(main, wall_time_seconds=1.0)

    assert _tree(result.trajectory) == {
        "A1:Agent": {"T-b:Read": {}},
        "A2:Agent": {"T-a:WebSearch": {}},
        "S1:Skill": {},
        "A3:Agent": {},
    }


def test_turn_tokens_are_those_of_the_whole_message(tmp_path):
    transcript = _write(
        tmp_path / "s.jsonl",
        _user(0),
        _assistant(1, {"type": "text", "text": "a"}, message_id="m1", output_tokens=2),
        _assistant(2, _call("t1", "Read"), message_id="m1", output_tokens=850),
    )
    _user_turn, turn = build_trajectory(str(transcript))
    assert len(turn.content) == 2
    assert turn.tokens.output == 850


def test_a_message_without_an_id(tmp_path):
    transcript = _write(
        tmp_path / "s.jsonl", _assistant(1, {"type": "text", "text": "hi"})
    )
    (turn,) = build_trajectory(str(transcript))
    assert turn.content[0].text == "hi"


def test_transcripts_are_read_as_utf8_whatever_the_locale(tmp_path):
    listing = {"type": "skill_listing", "content": "- demo: Draws → arrows."}
    transcript = _write(
        tmp_path / "s.jsonl",
        {"type": "attachment", "attachment": listing},
        _user(0, "→"),
    )
    source = """
import sys
from pathlib import Path
from agent_exam.providers.claude_code.doctor_probes import hermetic_check
from agent_exam.providers.claude_code.transcripts import (
    build_trajectory, skill_listing
)

path = Path(sys.argv[1])
assert build_trajectory(str(path))[0].content[0].text == "\\u2192"
assert "\\u2192" in skill_listing(path)
assert hermetic_check(path).status == "OK"
"""
    locale = {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    subprocess.run(
        [sys.executable, "-c", source, str(transcript)],
        env={**os.environ, **locale, "CLAUDE_CONFIG_DIR": str(tmp_path)},
        check=True,
    )
