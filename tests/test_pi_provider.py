"""The pi adapter's process handling, against a stand-in `pi` that records how
it was run and then replays a stream."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from agent_exam.config import load_config
from agent_exam.errors import (
    FrameworkError,
    ProviderTimeout,
    RateLimitError,
    RateLimitExhausted,
    UsageError,
)
from agent_exam.judge.dispatch import JudgeCall, call_judge
from agent_exam.providers.pi.provider import PiProvider, PiTaskConfig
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
    return PiProvider().invoke(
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


@pytest.mark.parametrize(
    ("servers", "expected"),
    [([], ["--no-tools"]), (["files"], ["--tools", "codemode"])],
)
def test_an_empty_allowlist_leaves_no_tools_of_pis_own(pi, cwd, servers, expected):
    options = PiProvider().task_options(PiTaskConfig(allowed_tools=[]), None, "execute")

    _invoke(cwd, mcp_server_names=servers, **options)

    assert pi.seen["argv"][-len(expected) :] == expected


def test_an_empty_allowlist_still_lets_skills_load(pi, cwd):
    (cwd / ".pi" / "skills" / "probe").mkdir(parents=True)

    _invoke(cwd, allowed_tools=[])

    assert _option(pi.seen["argv"], "--tools") == ["read"]


def test_a_judge_is_not_swayed_by_the_files_it_looks_at(pi, cwd):
    """The agent it judges may have left extensions or instructions there."""
    (cwd / ".pi" / "skills" / "planted").mkdir(parents=True)

    _invoke(cwd, **PiProvider().judge_agent_options())

    argv = pi.seen["argv"]
    assert _option(argv, "--tools") == ["read,grep,find,ls"]
    assert {"--no-approve", "--no-context-files", "--no-skills"} <= set(argv)
    assert not {"--approve", "--skill"} & set(argv)


def test_a_judge_that_only_answers_has_no_tools(pi):
    pi.behave(_reply("YES"))

    assert (
        call_judge(JudgeCall(PiProvider(), "", {"extra_args": ["--x"]}), "?") == "YES"
    )

    argv = pi.seen["argv"]
    assert argv[-2:] == ["--no-tools", "--x"]
    assert "--no-approve" in argv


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
                "enabledModels": ["zai/*"],
                "httpProxy": "http://proxy:3128",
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
        "enabledModels": ["zai/*"],
        "httpProxy": "http://proxy:3128",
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


def test_of_the_binaries_only_the_search_tools_are_shared(pi, cwd):
    """A managed install keeps its `pi` launcher there too, which looks for the
    rest of the install next to it."""
    (pi.agent_dir / "bin").mkdir()
    for name in ("rg", "fd", "pi"):
        (pi.agent_dir / "bin" / name).write_text("")

    _invoke(cwd)

    assert sorted(pi.seen["dirs"]["bin"]) == ["fd", "rg"]


@pytest.mark.parametrize("settings", ["{ not json", "[]"])
def test_unusable_settings_do_not_stop_a_run(pi, cwd, settings):
    (pi.agent_dir / "settings.json").write_text(settings)

    _invoke(cwd)

    assert json.loads(pi.seen["files"]["settings.json"]) == {}


def test_the_agent_dir_is_where_the_run_cleans_up(pi, cwd):
    """A worker that is told to stop exits without removing it."""
    _invoke(cwd)
    assert Path(pi.seen["agent_dir"]).parent == cwd.parent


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
    "error",
    [
        "429: slow down",
        "529: busy",
        "Rate limit reached",
        "Overloaded",
        "Throttling error: Too many tokens, please wait before trying again.",
        'OpenAI API error (429): {"code":"slow_down"}',
        "Request rate increased too quickly",
        '503: {"message":"The model is at capacity"}',
        # These have a word on quotas and billing, but are over in no time.
        (
            "429: You exceeded your current quota, please check your plan and "
            "billing details. Quota exceeded for metric: requests. Please retry in "
            "43.6s."
        ),
        (
            "429: Rate limit reached for m. Please try again in 6m0s. You can add a "
            "payment method at https://platform.openai.com/account/billing."
        ),
    ],
)
def test_rate_limits_are_told_apart_for_the_retry_loop(pi, cwd, error):
    pi.behave(_failure(error))

    with pytest.raises(RateLimitError):
        _invoke(cwd)


@pytest.mark.parametrize(
    "error",
    [
        '429: {"type":"GoUsageLimitError","message":"Monthly usage limit reached."}',
        '429: {"code":"1308","message":"Your limit will reset at 18:00"}',
        '429: {"code":"insufficient_quota","message":"You exceeded your quota"}',
        "You've reached your ChatGPT workspace's usage limit.",
        "Usage limit reached. Try again in 3 hours.",
        "429 You've reached your monthly Google AI Ultra allowance.",
        '402: {"message":"Insufficient Balance"}',
        "OpenAI API error (402): pay first",
    ],
)
def test_a_used_up_plan_ends_the_run(pi, cwd, error):
    pi.behave(_failure(error))

    with pytest.raises(RateLimitExhausted):
        _invoke(cwd)


def test_an_aborted_request_is_not_graded(pi, cwd):
    pi.behave(_reply("half an ans", stopReason="aborted"))

    with pytest.raises(FrameworkError, match="request aborted"):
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
