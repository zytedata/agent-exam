"""The pi adapter's process handling, against a stand-in `pi` that records how
it was run and then replays a stream."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_exam.config import load_config
from agent_exam.errors import (
    FrameworkError,
    ProviderTimeout,
    RateLimitError,
    UsageError,
)
from agent_exam.providers.pi.provider import PiProvider, _wait_for_trigger
from agent_exam.providers.pi.stream_parser import StreamState
from agent_exam.runner import RunRequest, run
from agent_exam.schemas import ToolCallBlock

_DATA = Path(__file__).parent / "data"

_FAKE_PI = """\
#!{python}
import json, os, sys, time
from pathlib import Path

here = Path(__file__).parent
agent_dir = Path(os.environ["PI_CODING_AGENT_DIR"])
(here / "seen.json").write_text(json.dumps({{
    "argv": sys.argv[1:],
    "prompt": sys.stdin.read(),
    "agent_dir": str(agent_dir),
    "links": {{p.name: os.readlink(p) for p in agent_dir.iterdir() if p.is_symlink()}},
    "files": {{p.name: p.read_text() for p in agent_dir.iterdir() if p.is_file()}},
    "dirs": {{p.name: os.listdir(p) for p in agent_dir.iterdir() if p.is_dir()}},
}}))
sys.stdout.write((here / "stream.jsonl").read_text())
sys.stdout.flush()
sys.stderr.write((here / "stderr.txt").read_text())
time.sleep(float((here / "hang.txt").read_text()))
sys.exit(int((here / "exit.txt").read_text()))
"""


class _FakePi:
    def __init__(self, bin_dir: Path, home: Path) -> None:
        self._dir = bin_dir
        self.agent_dir = home / ".pi" / "agent"
        self.agent_dir.mkdir(parents=True)
        script = bin_dir / "pi"
        script.write_text(_FAKE_PI.format(python=sys.executable))
        script.chmod(0o755)
        self.behave()

    def behave(self, *messages: dict, stream="", stderr="", hang=0, exit_code=0):
        events = [{"type": "message_end", "message": m} for m in messages]
        lines = "".join(json.dumps(e) + "\n" for e in events)
        (self._dir / "stream.jsonl").write_text(stream + lines)
        (self._dir / "stderr.txt").write_text(stderr)
        (self._dir / "hang.txt").write_text(str(hang))
        (self._dir / "exit.txt").write_text(str(exit_code))

    @property
    def seen(self) -> dict:
        return json.loads((self._dir / "seen.json").read_text())


@pytest.fixture
def cwd(tmp_path):
    path = tmp_path / "run" / "attempt"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def pi(tmp_path, monkeypatch):
    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    fake = _FakePi(bin_dir, home)
    fake.behave(_reply("ok"))
    return fake


def _reply(text: str = "", **fields) -> dict:
    content = [{"type": "text", "text": text}] if text else []
    return {"role": "assistant", "content": content, "stopReason": "stop", **fields}


def _failure(error: str) -> dict:
    return _reply(stopReason="error", errorMessage=error)


def _invoke(cwd: Path, prompt="hi", model="", stop=False, timeout=30, **options):
    return PiProvider()._invoke_once(
        prompt=prompt,
        model=model,
        cwd=cwd,
        provider_options=options,
        stop_on_first_trigger=stop,
        timeout_seconds=timeout,
    )


def _option(argv: list[str], name: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == name]


# --- how pi is run ------------------------------------------------------------


def test_the_prompt_goes_over_stdin(pi, cwd):
    """On pi's command line a leading `@` attaches a file."""
    prompt = "@ada: " + "x" * 200_000

    _invoke(cwd, prompt=prompt)

    assert pi.seen["prompt"] == prompt
    assert prompt not in pi.seen["argv"]


def test_an_unset_model_is_left_to_pi(pi, cwd):
    _invoke(cwd)
    assert "--model" not in pi.seen["argv"]

    _invoke(cwd, model="opencode-go/deepseek-v4.1-flash")
    assert _option(pi.seen["argv"], "--model") == ["opencode-go/deepseek-v4.1-flash"]


def test_only_the_attempts_own_skills_are_loaded(pi, cwd):
    _invoke(cwd)
    assert "--no-skills" in pi.seen["argv"]
    assert "--skill" not in pi.seen["argv"]

    (cwd / ".pi" / "skills" / "probe").mkdir(parents=True)
    (cwd / ".agents" / "skills" / "from-fixture").mkdir(parents=True)
    _invoke(cwd)
    assert _option(pi.seen["argv"], "--skill") == [".pi/skills", ".agents/skills"]


@pytest.mark.parametrize(
    ("allowed", "servers", "expected"),
    [
        (["bash"], [], "bash,read"),
        (["bash", "read"], [], "bash,read"),
        (["bash"], ["files"], "bash,read,codemode"),
        (["-bash"], ["files"], "-bash,+read,+codemode"),
        (["+codemode", "-bash"], ["files"], "+codemode,-bash,+read"),
    ],
)
def test_an_allowlist_keeps_skills_and_mcp_reachable(
    pi, cwd, allowed, servers, expected
):
    (cwd / ".pi" / "skills" / "probe").mkdir(parents=True)

    _invoke(cwd, allowed_tools=allowed, mcp_server_names=servers)

    assert _option(pi.seen["argv"], "--tools") == [expected]


def test_the_judge_gets_exactly_the_read_only_tools(pi, cwd):
    _invoke(cwd, **PiProvider().judge_agent_options())

    assert _option(pi.seen["argv"], "--tools") == ["read,grep,find,ls"]


# --- the agent directory ------------------------------------------------------


def test_a_run_sees_none_of_the_developers_customizations(pi, cwd):
    for name in ("AGENTS.md", "SYSTEM.md", "mcp.json", "keybindings.json"):
        (pi.agent_dir / name).write_text("mine")
    (pi.agent_dir / "extensions").mkdir()
    (pi.agent_dir / "auth.json").write_text("{}")
    (pi.agent_dir / "models.json").write_text("{}")
    (pi.agent_dir / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "zai",
                "defaultModel": "glm-5.3",
                "packages": ["npm:my-extension"],
            }
        )
    )

    _invoke(cwd)

    seen = pi.seen
    assert set(seen["files"]) == {"auth.json", "models.json", "settings.json"}
    assert json.loads(seen["files"]["settings.json"]) == {
        "defaultProvider": "zai",
        "defaultModel": "glm-5.3",
    }


def test_credentials_are_linked_so_a_token_refresh_reaches_the_original(pi, cwd):
    auth = pi.agent_dir / "auth.json"
    auth.write_text('{"zai": {}}')

    _invoke(cwd)

    assert pi.seen["links"] == {"auth.json": str(auth.resolve())}
    assert not Path(pi.seen["agent_dir"]).exists()
    assert auth.read_text() == '{"zai": {}}'


def test_a_relocated_agent_dir_is_where_credentials_come_from(pi, cwd, tmp_path):
    moved = tmp_path / "moved"
    moved.mkdir()
    (moved / "auth.json").write_text('{"moved": {}}')

    _invoke(cwd, env_overrides={"PI_CODING_AGENT_DIR": str(moved)})

    assert pi.seen["files"]["auth.json"] == '{"moved": {}}'


@pytest.mark.parametrize("settings", ["{ not json", "[]"])
def test_unusable_settings_do_not_stop_a_run(pi, cwd, settings):
    (pi.agent_dir / "settings.json").write_text(settings)

    _invoke(cwd)

    assert json.loads(pi.seen["files"]["settings.json"]) == {}


def test_the_agent_dir_is_copied_where_links_need_a_privilege(pi, cwd, monkeypatch):
    """As they do on Windows."""

    def refuse(self, target, target_is_directory=False):
        raise OSError("A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    (pi.agent_dir / "auth.json").write_text('{"zai": {}}')
    (pi.agent_dir / "bin").mkdir()
    (pi.agent_dir / "bin" / "rg").write_text("")

    _invoke(cwd)

    assert pi.seen["links"] == {}
    assert pi.seen["files"]["auth.json"] == '{"zai": {}}'
    assert pi.seen["dirs"] == {"bin": ["rg"]}


# --- MCP servers --------------------------------------------------------------


def _config(root: Path, servers: str):
    (root / "evals").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[tool.agent-exam]\nevals_dir = "evals"\n')
    (root / "evals" / "config.yaml").write_text(
        "default_harness: pi\nmcp_servers:\n" + servers
    )
    return load_config(root)


def test_servers_reach_pi_with_secrets_it_will_not_expand(
    pi, cwd, tmp_path, monkeypatch
):
    monkeypatch.setenv("FILES_TOKEN", "a$HOME")
    monkeypatch.setenv("REMOTE_TOKEN", "!rm $x")
    cfg = _config(
        tmp_path / "proj",
        "  files:\n"
        "    command: sh\n"
        '    args: ["$1"]\n'
        '    env: {TOKEN: "${FILES_TOKEN}"}\n'
        "  remote:\n"
        "    url: https://example.test/mcp\n"
        '    headers: {X-Token: "${REMOTE_TOKEN}"}\n',
    )

    options = PiProvider().stage_mcp_config(cwd.parent, cfg)
    _invoke(cwd, **options)

    assert options["mcp_server_names"] == ["files", "remote"]
    servers = json.loads(pi.seen["files"]["mcp.json"])["mcpServers"]
    assert servers["files"]["env"] == {"TOKEN": "a$$HOME"}
    assert servers["files"]["args"] == ["$1"]
    assert servers["remote"]["headers"] == {"X-Token": "$!rm $$x"}


def test_only_the_selected_servers_are_staged(tmp_path):
    cfg = _config(tmp_path, "  one: {command: sh}\n  two: {command: sh}\n")
    provider = PiProvider()

    assert provider.stage_mcp_config(tmp_path, cfg, []) == {}
    options = provider.stage_mcp_config(tmp_path, cfg, ["two"])
    assert options["mcp_server_names"] == ["two"]


@pytest.mark.parametrize(
    ("servers", "problem"),
    [
        ("  old: {type: sse, url: https://example.test/sse}\n", "sse"),
        ("  my-files: {command: sh}\n  my_files: {command: sh}\n", "my-files"),
    ],
)
def test_servers_pi_would_skip_are_refused(tmp_path, servers, problem):
    cfg = _config(tmp_path, servers)

    assert len(PiProvider().validate_mcp_servers(cfg.mcp_servers)) == 1
    with pytest.raises(UsageError, match=problem):
        PiProvider().stage_mcp_config(tmp_path, cfg)


# --- outcomes -----------------------------------------------------------------


def test_the_raw_stream_is_kept_verbatim(pi, cwd):
    stream = (_DATA / "pi_skill_stream.jsonl").read_text()
    pi.behave(stream=stream)

    result = _invoke(cwd)

    assert result.raw_transcript_path.read_text() == stream
    assert not result.raw_transcript_path.is_relative_to(cwd)


def test_a_failed_start_reports_stderr(pi, cwd):
    pi.behave(stderr="No API key found for zai.", exit_code=1)

    with pytest.raises(FrameworkError, match="No API key found for zai"):
        _invoke(cwd)


def test_a_failed_request_is_an_error_despite_the_zero_exit(pi, cwd):
    pi.behave(_failure("401: invalid credential"))

    with pytest.raises(FrameworkError, match="invalid credential"):
        _invoke(cwd)


@pytest.mark.parametrize(
    "error", ["429: slow down", "529: busy", "Rate limit reached", "Overloaded"]
)
def test_rate_limits_are_told_apart_for_the_retry_loop(pi, cwd, error):
    pi.behave(_failure(error))

    with pytest.raises(RateLimitError):
        _invoke(cwd)


def test_a_request_id_is_not_taken_for_a_rate_limit(pi, cwd):
    pi.behave(_failure("500: internal error (request 429529)"))

    with pytest.raises(FrameworkError):
        _invoke(cwd)


def test_no_response_at_all_is_an_error(pi, cwd):
    pi.behave(stderr="something odd")

    with pytest.raises(FrameworkError, match="something odd"):
        _invoke(cwd)


def test_a_timeout_keeps_what_the_agent_did(pi, cwd):
    pi.behave(_reply("working on it"), hang=60)

    with pytest.raises(ProviderTimeout) as exc_info:
        _invoke(cwd, timeout=2)

    partial = exc_info.value.partial_run_result
    assert partial.trajectory[-1].content[0].text == "working on it"


def test_a_timeout_before_any_event_has_nothing_to_keep(pi, cwd):
    pi.behave(hang=60)

    with pytest.raises(ProviderTimeout) as exc_info:
        _invoke(cwd, timeout=0.5)

    assert exc_info.value.partial_run_result is None


def test_a_trigger_run_is_cut_once_a_skill_loads(pi, cwd):
    path = "/tmp/x/.pi/skills/probe/SKILL.md"
    call = {"type": "toolCall", "id": "c1", "name": "read", "arguments": {"path": path}}
    pi.behave(_reply(content=[call], stopReason="toolUse"), hang=60)
    started = time.monotonic()

    result = _invoke(cwd, stop=True)

    assert time.monotonic() - started < 15
    turn = result.trajectory[-1]
    assert [s.skill_name for s in turn.skill_invocations] == ["probe"]
    assert isinstance(turn.content[0], ToolCallBlock)
    assert turn.content[0].status == "aborted"


def test_a_trigger_run_that_loads_nothing_ends_with_the_agent(pi, cwd):
    assert _invoke(cwd, stop=True).trajectory[-1].content[0].text == "ok"


def test_a_trigger_run_can_time_out(pi, cwd):
    pi.behave(hang=60)

    with pytest.raises(ProviderTimeout):
        _invoke(cwd, stop=True, timeout=0.5)


def test_an_interrupted_trigger_run_leaves_no_process_behind():
    class _Interrupted:
        def wait(self, timeout=None):
            raise KeyboardInterrupt

    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        with pytest.raises(KeyboardInterrupt):
            _wait_for_trigger(process, StreamState(kill_signal=_Interrupted()), 30)
        assert process.wait(timeout=10) != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_a_task_runs_and_is_graded(pi, tmp_path):
    """From the task's `pi:` block to the verdict, staged skill included."""
    root = tmp_path / "proj"
    tasks = root / "evals" / "suites" / "s" / "tasks"
    tasks.mkdir(parents=True)
    (root / "skills" / "release-notes").mkdir(parents=True)
    (root / "skills" / "release-notes" / "SKILL.md").write_text("# Release notes")
    (root / "pyproject.toml").write_text('[tool.agent-exam]\nevals_dir = "evals"\n')
    (root / "evals" / "config.yaml").write_text("default_harness: pi\n")
    task = (
        "kind: execute\n"
        "prompt: Write release notes from changes.txt\n"
        "assertions:\n"
        "  - skill_invoked: release-notes\n"
        "  - tool_called: write\n"
    )
    (tasks / "limited.yaml").write_text(task + "pi: {allowed_tools: [bash, write]}\n")
    (tasks / "plain.yaml").write_text(task)
    pi.behave(stream=(_DATA / "pi_skill_stream.jsonl").read_text())

    def grade(name: str) -> int:
        request = RunRequest(
            specs=[("s", name)],
            provider="pi",
            model="",
            k=1,
            n_parallel=1,
            without_skill=False,
        )
        return run(load_config(root), request)

    assert grade("limited") == 0
    assert _option(pi.seen["argv"], "--skill") == [".pi/skills"]
    assert _option(pi.seen["argv"], "--tools") == ["bash,write,read"]

    assert grade("plain") == 0
    assert "--tools" not in pi.seen["argv"]


# --- doctor -------------------------------------------------------------------


def test_doctor_says_which_model_answered(pi, cwd):
    pi.behave(_reply("ok", provider="zai", model="glm-5.3"))

    (check,) = PiProvider().probe_checks(_invoke(cwd))

    assert (check.status, check.hint) == ("OK", "zai/glm-5.3")


def test_preflight_reports_a_missing_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))

    (check,) = PiProvider().preflight()

    assert (check.status, check.hint) == ("FAIL", "pi not on PATH")


@pytest.mark.parametrize(("exit_code", "status"), [(0, "OK"), (3, "FAIL")])
def test_preflight_runs_the_binary(tmp_path, monkeypatch, exit_code, status):
    script = tmp_path / "pi"
    script.write_text(f"#!/bin/sh\necho 1.11.0\nexit {exit_code}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    (check,) = PiProvider().preflight()

    assert check.status == status
    assert ("1.11.0" in check.hint) == (status == "OK")
