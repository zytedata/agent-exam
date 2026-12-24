"""When a pi trigger run is settled, and what counts as loading a skill."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_exam.providers.pi.skill_detect import skills_read_by
from agent_exam.providers.pi.stream_parser import StreamState, _dispatch
from agent_exam.providers.pi.tool_names import ToolNames
from agent_exam.providers.pi.transcripts import build_run_result
from agent_exam.trajectory_walk import iter_tool_calls

_DATA = Path(__file__).parent / "data"
_SKILL = "/tmp/x/.pi/skills/probe/SKILL.md"


def _state(negative=False, target_tool=None) -> StreamState:
    return StreamState(
        tool_names=ToolNames(["my-files"], target_tool),
        skill_detection_enabled=True,
        negative_trigger_mode=negative,
        target_tool=target_tool,
    )


def _request(state: StreamState, *calls: tuple[str, dict], **fields) -> bool:
    """Emit a message requesting *calls*; return whether that settled it."""
    content = [
        {"type": "toolCall", "id": f"c{i}", "name": name, "arguments": args}
        for i, (name, args) in enumerate(calls)
    ]
    message = {
        "role": "assistant",
        "content": content,
        "stopReason": "toolUse",
        **fields,
    }
    return _emit(state, {"type": "message_end", "message": message})


def _nested(state: StreamState, name: str, args: dict) -> bool:
    return _emit(
        state,
        {
            "type": "tool_execution_start",
            "toolCallId": "c0/1",
            "toolName": name,
            "args": args,
            "parentToolCallId": "c0",
        },
    )


def _emit(state: StreamState, event: dict) -> bool:
    _dispatch(json.dumps(event), state)
    return state.kill_signal.is_set()


@pytest.mark.parametrize(
    ("tool", "args", "expected"),
    [
        ("read", {"path": _SKILL}, ["probe"]),
        ("read", {"path": ".pi/skills/probe/SKILL.md"}, ["probe"]),
        ("read", {"path": ".agents/skills/probe/SKILL.md"}, ["probe"]),
        ("read", {"path": ".pi/skills/group/probe/SKILL.md"}, ["probe"]),
        ("read", {"path": r"C:\x\.pi\skills\probe\SKILL.md"}, ["probe"]),
        ("read", {"path": "/a dir/.pi/skills/probe/SKILL.md"}, ["probe"]),
        ("read", {"path": ".pi/skills/probe/references/x.md"}, []),
        ("read", {"path": "src/skills/probe/SKILL.md"}, []),
        ("read", {}, []),
        ("read", None, []),
        ("write", {"path": _SKILL}, []),
        ("bash", {"command": f"cat {_SKILL}"}, ["probe"]),
        ("bash", {"command": f"cat '{_SKILL}' 2>/dev/null"}, ["probe"]),
        ("bash", {"command": f"ls -la && sed -n 1,80p {_SKILL}"}, ["probe"]),
        ("bash", {"command": f"echo '-- a; b' && cat {_SKILL}"}, ["probe"]),
        ("bash", {"command": "cd .pi/skills/probe && cat SKILL.md"}, ["probe"]),
        ("bash", {"command": f"cat {_SKILL} .pi/skills/b/SKILL.md"}, ["probe", "b"]),
        ("bash", {"command": f"x=$(cat {_SKILL})"}, []),
        ("bash", {"command": f"echo $(cat {_SKILL})"}, ["probe"]),
        ("bash", {"command": f"cat notes.md > {_SKILL}"}, []),
        ("bash", {"command": "cat .pi/skills/*/SKILL.md"}, []),
        ("bash", {"command": f"cat < {_SKILL}"}, ["probe"]),
        ("bash", {"command": f"echo `cat {_SKILL}`"}, ["probe"]),
        ("bash", {"command": f"# let's see\ncat {_SKILL}"}, ["probe"]),
        ("bash", {"command": f"cat \\\n  {_SKILL}"}, ["probe"]),
        ("bash", {"command": "cat .pi/skills/{a,b}/SKILL.md"}, ["a", "b"]),
        ("bash", {"command": "cat .pi/skills/$s/SKILL.md"}, []),
        (
            "bash",
            {"command": "for s in a b; do cat .pi/skills/$s/SKILL.md; done"},
            ["a", "b"],
        ),
        (
            "bash",
            {"command": 'for s in a\ndo\n cat ".pi/skills/${s}/SKILL.md"\ndone'},
            ["a"],
        ),
        (
            "bash",
            {"command": "for s in $(ls); do cat .pi/skills/$s/SKILL.md; done"},
            [],
        ),
        ("bash", {"command": f"ls {_SKILL}"}, []),
    ],
)
def test_loading_a_skill_means_reading_its_skill_md(tool, args, expected):
    assert skills_read_by(tool, args) == expected


def test_any_skill_settles_a_positive_case():
    """Which one it was is for the assertions to judge."""
    assert _request(_state(), ("ls", {"path": "."}), ("read", {"path": _SKILL}))


def test_a_skill_loaded_from_a_script_settles_the_case():
    state = _state()

    assert not _request(state, ("codemode", {"code": "await tools.read(…)"}))
    assert _nested(state, "read", {"path": _SKILL})


def test_a_positive_case_waits_through_other_work():
    state = _state()

    assert not _request(state, ("write", {"path": "a.txt", "content": ""}))
    assert not _request(state, ("bash", {"command": "make"}))


@pytest.mark.parametrize(
    ("call", "settled"),
    [
        (("read", {"path": "README.md"}), False),
        (("bash", {"command": "ls -la && cat README.md | head -5"}), False),
        (("codemode", {"code": "…"}), False),
        (("bash", {"command": "git tag v2.1"}), True),
        (("bash", {"command": "ls; git tag v2.1"}), True),
        (("bash", {"command": "ls 2>/dev/null; ls missing 2>&1"}), False),
        (("bash", {"command": "grep '->' a.py; awk -F \">\" 1 b"}), False),
        (("bash", {"command": "for f in *; do head $f; done"}), False),
        (("bash", {"command": "echo '# 2.1' > CHANGELOG.md"}), True),
        (("bash", {"command": "echo '# 2.1' >& CHANGELOG.md"}), True),
        (("bash", {"command": "> CHANGELOG.md"}), True),
        (("bash", {"command": "sed -n 1,5p a.txt"}), False),
        (("bash", {"command": "sed -i.bak s/a/b/ a.txt"}), True),
        (("bash", {"command": "find . -exec grep x {} +"}), False),
        (("bash", {"command": "find . -exec rm {} +"}), True),
        (("bash", {"command": "find . -name '*.pyc' -delete"}), True),
        (("edit", {"path": "a.txt"}), True),
        (("mcp__my_files__search", {}), True),
    ],
)
def test_a_negative_case_settles_once_the_agent_gets_to_work(call, settled):
    assert _request(_state(negative=True), call) is settled


def test_work_done_from_a_script_settles_a_negative_case():
    state = _state(negative=True)

    assert not _nested(state, "read", {"path": "README.md"})
    assert _nested(state, "bash", {"command": "make"})


def test_calls_of_a_failed_response_settle_nothing():
    """They never run: the request is retried."""
    assert not _request(
        _state(), ("read", {"path": _SKILL}), stopReason="error", errorMessage="x"
    )


def test_an_explicit_skill_command_settles_the_case():
    text = f'<skill name="probe" location="{_SKILL}">\n# Probe\n</skill>\n\ngo'
    message = {"role": "user", "content": [{"type": "text", "text": text}]}

    assert _emit(_state(), {"type": "message_end", "message": message})


def test_partial_and_malformed_lines_are_skipped():
    state = _state()

    for line in (b"", b"not json\n", b"[1]\n", b'{"type":"message_update"}\n'):
        _dispatch(line, state)

    assert state.events == []


# --- tool targets, on a recorded run ------------------------------------------


@pytest.mark.parametrize(
    ("target", "negative", "names"),
    [
        # Cut on `get-doc`, before the result that spells its name out.
        (
            "mcp__my-files__get-doc",
            True,
            ["mcp__my-files__search", "mcp__my-files__get-doc"],
        ),
        ("mcp__my-files__search", False, ["mcp__my-files__search"]),
        # Reaching for another tool first answers a positive case too.
        ("mcp__my-files__get-doc", False, ["mcp__my-files__search"]),
    ],
)
def test_a_tool_trigger_is_cut_on_the_call_that_decides_it(target, negative, names):
    state = _state(negative=negative, target_tool=target)

    for line in (_DATA / "pi_mcp_stream.jsonl").read_text().splitlines():
        _dispatch(line, state)
        if state.kill_signal.is_set():
            break

    assert state.kill_signal.is_set()
    calls = list(iter_tool_calls(build_run_result(state, 0.0, "").trajectory))
    assert [c.name for c in calls if c.name != "codemode"] == names
    assert calls[-1].status == "aborted"


_LONG_TOOL = "fetch-" + "very-" * 12 + "long"
# What `createMcpToolName` of pi 1.11.0 makes of it, on `my-files`.
_LONG_TOOL_IN_PI = "mcp__my_files__fetch_very_very_very_very_very_very_very_102f6584"


@pytest.mark.parametrize("server", ["my-files", "*"])
@pytest.mark.parametrize("negative", [False, True])
def test_a_shortened_target_is_recognized_as_it_is_called(server, negative):
    """Pi cuts names at 64 characters and ends them in a hash."""
    state = _state(negative=negative, target_tool=f"mcp__{server}__{_LONG_TOOL}")

    assert _nested(state, _LONG_TOOL_IN_PI, {})

    assert state.tool_names.canonical(_LONG_TOOL_IN_PI) == (
        f"mcp__my-files__{_LONG_TOOL}"
    )


def test_another_shortened_name_is_recognized_by_the_result():
    names = ToolNames(["my-files"])

    names.learn(_LONG_TOOL_IN_PI, {"server": "my-files", "tool": _LONG_TOOL})

    assert names.canonical(_LONG_TOOL_IN_PI) == f"mcp__my-files__{_LONG_TOOL}"
