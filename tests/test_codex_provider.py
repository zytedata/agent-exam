from __future__ import annotations

import json
import os
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent_exam.config import ProviderConfig
from agent_exam.errors import (
    FrameworkError,
    ProviderTimeout,
    RateLimitError,
    RateLimitExhausted,
    UsageError,
)
from agent_exam.providers.codex_cli.provider import (
    CodexCliProvider,
    CodexCliTaskConfig,
    _poll_session_for_skill,
    _render_prefix_rules,
    _stage_codex_home,
    _toml_value,
)
from agent_exam.providers.codex_cli.stream_parser import StreamState
from agent_exam.schemas import SkillInvocation


def test_build_cmd_defaults_to_headless_exec(tmp_path):
    cmd = CodexCliProvider()._build_cmd(
        model="gpt-test",
        cwd=tmp_path,
        provider_options={"sandbox": "workspace-write"},
    )
    assert cmd[:5] == ["codex", "--ask-for-approval", "never", "--model", "gpt-test"]
    assert "--sandbox" in cmd
    assert cmd[cmd.index("--sandbox") + 1] == "workspace-write"
    assert "exec" in cmd
    assert "--json" in cmd
    assert "--ignore-user-config" in cmd
    assert "--ignore-rules" in cmd
    # The prompt is read from stdin.
    assert cmd[-2:] == ["--", "-"]


def test_run_that_names_no_sandbox_is_read_only(tmp_path):
    """Trials always name one; what does not is a judge or a doctor probe."""
    cmd = CodexCliProvider()._build_cmd(model="", cwd=tmp_path, provider_options={})

    assert cmd[cmd.index("--sandbox") + 1] == "read-only"
    assert "sandbox_workspace_write.network_access=false" in cmd
    assert 'web_search="disabled"' in cmd


def test_build_cmd_applies_network_override(tmp_path):
    cmd = CodexCliProvider()._build_cmd(
        model="",
        cwd=tmp_path,
        provider_options={"network_access": True},
    )
    assert "-c" in cmd
    assert "sandbox_workspace_write.network_access=true" in cmd


def test_build_cmd_applies_writable_roots(tmp_path):
    cmd = CodexCliProvider()._build_cmd(
        model="",
        cwd=tmp_path,
        provider_options={"writable_roots": ["~/.cache/uv", "/opt/data"]},
    )
    assert 'sandbox_workspace_write.writable_roots=["~/.cache/uv", "/opt/data"]' in cmd


def test_permission_profiles_silently_ignore_writable_roots(tmp_path):
    """A run-wide writable_roots default must not break profile tasks."""
    cmd = CodexCliProvider()._build_cmd(
        model="",
        cwd=tmp_path,
        provider_options={
            "writable_roots": ["~/.cache/uv"],
            "config_overrides": {"default_permissions": ":workspace"},
        },
    )
    assert not any("writable_roots" in arg for arg in cmd)


def test_judge_allowed_tools_force_readonly_no_network(tmp_path):
    cmd = CodexCliProvider()._build_cmd(
        model="",
        cwd=tmp_path,
        provider_options={"allowed_tools": ["command_execution"]},
    )
    assert cmd[cmd.index("--sandbox") + 1] == "read-only"
    assert "sandbox_workspace_write.network_access=false" in cmd
    assert 'web_search="disabled"' in cmd


def test_permission_profile_config_omits_sandbox_flag(tmp_path):
    cmd = CodexCliProvider()._build_cmd(
        model="",
        cwd=tmp_path,
        provider_options={
            "config_overrides": {
                "default_permissions": "judge",
                "permissions": {
                    "judge": {
                        "filesystem": {
                            ":minimal": "read",
                            ":workspace_roots": {".": "read"},
                        },
                        "network": {"enabled": False},
                    }
                },
            }
        },
    )

    assert "--sandbox" not in cmd
    assert 'default_permissions="judge"' in cmd
    permissions_arg = next(arg for arg in cmd if arg.startswith("permissions="))
    assert '"judge" = {' in permissions_arg
    assert '":minimal" = "read"' in permissions_arg
    assert '":workspace_roots" = {"." = "read"}' in permissions_arg
    assert '"network" = {"enabled" = false}' in permissions_arg


def test_permission_profiles_reject_network_access_shortcut(tmp_path):
    with pytest.raises(UsageError, match=r"network_access.*permission profiles"):
        CodexCliProvider()._build_cmd(
            model="",
            cwd=tmp_path,
            provider_options={
                "network_access": True,
                "config_overrides": {"default_permissions": ":workspace"},
            },
        )


def test_task_options_use_small_codex_surface():
    task_cfg = CodexCliTaskConfig.model_validate(
        {"sandbox": "read-only", "network_access": False}
    )
    framework_cfg = ProviderConfig(extra_args=["--oss"])

    options = CodexCliProvider().task_options(task_cfg, framework_cfg, "execute")

    assert options["sandbox"] == "read-only"
    assert options["network_access"] is False
    assert options["ask_for_approval"] == "never"
    assert options["ignore_user_config"] is True
    assert options["ignore_rules"] is True
    assert options["extra_args"] == ["--oss"]
    assert "config_overrides" not in options


def test_task_options_network_access_task_overrides_framework():
    framework_cfg = ProviderConfig(network_access=True)

    inherited = CodexCliProvider().task_options(None, framework_cfg, "execute")
    assert inherited["network_access"] is True

    task_cfg = CodexCliTaskConfig.model_validate({"network_access": False})
    overridden = CodexCliProvider().task_options(task_cfg, framework_cfg, "execute")
    assert overridden["network_access"] is False

    # No framework default → option absent, codex's own default applies.
    assert "network_access" not in CodexCliProvider().task_options(
        None, ProviderConfig(), "execute"
    )


def test_task_options_writable_roots_task_overrides_framework():
    framework_cfg = ProviderConfig(writable_roots=["~/.cache/uv"])

    inherited = CodexCliProvider().task_options(None, framework_cfg, "execute")
    assert inherited["writable_roots"] == ["~/.cache/uv"]

    task_cfg = CodexCliTaskConfig.model_validate({"writable_roots": ["/opt/data"]})
    overridden = CodexCliProvider().task_options(task_cfg, framework_cfg, "execute")
    assert overridden["writable_roots"] == ["/opt/data"]


def test_judge_agent_options_use_base_allowed_tools():
    """No codex-specific override: the base Provider's allowed_tools bridge
    is used, and _build_cmd's existing allowed_tools handling (tested in
    test_judge_allowed_tools_force_readonly_no_network above) maps it to
    --sandbox read-only + no network + no web search."""
    options = CodexCliProvider().judge_agent_options()

    assert options == {"allowed_tools": ["command_execution"]}


_FAKE_CODEX = """
    import json, os, pathlib, sys

    home = pathlib.Path(os.environ["CODEX_HOME"])
    record = {
        "argv": sys.argv[1:],
        "prompt": sys.stdin.buffer.read().decode(),
        "home": str(home),
        "rules": {p.name: p.read_text() for p in home.glob("rules/*")},
        "config": (home / "config.toml").read_text(),
    }
    print(json.dumps({"type": "thread.started", "thread_id": "t1"}))
    print(json.dumps({"type": "record", "record": record}))
    session = home / "sessions" / "rollout-t1.jsonl"
    session.parent.mkdir()
    message = {"type": "message", "role": "assistant", "content": "done"}
    session.write_text(json.dumps({"type": "response_item", "payload": message}))
"""


def _invoke(cwd: Path, provider_options: dict | None = None, **kwargs):
    cwd.mkdir(parents=True, exist_ok=True)
    return CodexCliProvider().invoke(
        **{
            "prompt": "x",
            "model": "",
            "cwd": cwd,
            "provider_options": provider_options or {},
            "stop_on_first_trigger": False,
            "timeout_seconds": 30,
            **kwargs,
        }
    )


def _recorded(result) -> dict:
    """What `_FAKE_CODEX` was run with."""
    lines = Path(result.raw_transcript_path).read_text().splitlines()
    return json.loads(lines[1])["record"]


@pytest.fixture
def developer_home(monkeypatch, tmp_path):
    """The developer's own CODEX_HOME."""
    home = tmp_path / "developer-codex-home"
    (home / "rules").mkdir(parents=True)
    (home / "rules" / "default.rules").write_text("developer's own")
    (home / "config.toml").write_text("developer's own")
    (home / "auth.json").write_text("{}")
    (home / ".env").write_text("A=b")
    monkeypatch.setenv("CODEX_HOME", str(home))
    return home


def _rule(program: str, decision: str = "allow") -> dict:
    return {"pattern": [program], "decision": decision, "justification": "why"}


def test_prefix_rules_reach_codex_in_a_home_of_the_attempts_own(
    fake_cli, developer_home, tmp_path
):
    fake_cli("codex", _FAKE_CODEX)
    cwd = tmp_path / "run" / "triggers"

    # Attempts of fixtureless triggers share a cwd.
    with ThreadPoolExecutor() as pool:
        results = list(
            pool.map(
                lambda rule: _invoke(cwd, {"prefix_rules": [rule]}),
                [_rule("one", "forbidden"), _rule("two")],
            )
        )

    records = [_recorded(result) for result in results]
    assert [record["rules"] for record in records] == [
        {"task.rules": _render_prefix_rules([_rule("one", "forbidden")])},
        {"task.rules": _render_prefix_rules([_rule("two")])},
    ]
    assert records[0]["home"] != records[1]["home"]
    for record in records:
        assert Path(record["home"]).parent == cwd.parent.resolve()
        assert record["config"] == ""
        assert "--ignore-rules" not in record["argv"]
        assert not any("trust_level" in arg for arg in record["argv"])
    assert list(cwd.iterdir()) == []
    # The session is looked up in the staged home too.
    assert results[0].trajectory[-1].content[0].text == "done"


def test_prefix_rules_join_the_config_of_a_staged_home(
    fake_cli, developer_home, tmp_path
):
    fake_cli("codex", _FAKE_CODEX)
    shared = _stage_codex_home(tmp_path / "run", config="[mcp_servers]\n")

    result = _invoke(
        tmp_path / "run" / "cwd",
        {"codex_home": str(shared), "prefix_rules": [_rule("one")]},
    )

    record = _recorded(result)
    assert record["config"] == "[mcp_servers]\n"
    assert list(record["rules"]) == ["task.rules"]
    # Every attempt with these servers uses that one.
    assert not (shared / "rules").exists()


def test_staged_home_without_rules_still_ignores_rules(
    fake_cli, developer_home, tmp_path
):
    fake_cli("codex", _FAKE_CODEX)
    home = _stage_codex_home(tmp_path / "run", config="[mcp_servers]\n")

    record = _recorded(_invoke(tmp_path / "run" / "cwd", {"codex_home": str(home)}))

    assert "--ignore-rules" in record["argv"]
    assert "--ignore-user-config" not in record["argv"]


def test_staged_home_takes_the_login_of_the_home_it_replaces(
    fake_cli, developer_home, tmp_path
):
    """A task's own `env:` can name another home to sign in from."""
    fake_cli("codex", _FAKE_CODEX)
    task_home = tmp_path / "task-home"
    task_home.mkdir()
    (task_home / "auth.json").write_text("{}")

    result = _invoke(
        tmp_path / "run" / "cwd",
        {
            "prefix_rules": [_rule("one")],
            "env_overrides": {"CODEX_HOME": str(task_home)},
        },
    )

    home = Path(_recorded(result)["home"])
    assert (home / "auth.json").resolve() == (task_home / "auth.json").resolve()


def test_login_refreshed_in_a_staged_home_is_the_developers_own(
    developer_home, tmp_path
):
    home = _stage_codex_home(tmp_path)
    (home / "auth.json").write_text("refreshed")

    assert (developer_home / "auth.json").read_text() == "refreshed"
    assert (home / ".env").read_text() == "A=b"


def test_prompt_reaches_codex_verbatim(fake_cli, developer_home, tmp_path):
    fake_cli("codex", _FAKE_CODEX)
    prompt = '--verbose mode:\n"quoted" \u20ac\n'

    result = _invoke(
        tmp_path / "cwd", {"extra_args": ["--image", "a.png"]}, prompt=prompt
    )

    record = _recorded(result)
    assert record["prompt"] == prompt
    assert record["argv"][-4:] == ["--image", "a.png", "--", "-"]


def test_strings_keep_their_characters_in_config_and_rules():
    text = 'caf\u00e9 \U0001f600 \x7f "q" \n'

    assert tomllib.loads(f"k = {_toml_value({text: text})}") == {"k": {text: text}}
    rules = _render_prefix_rules([{"pattern": [text]}])
    assert "caf\u00e9 \U0001f600 \\u007f" in rules


def test_task_config_accepts_prefix_rules():
    cfg = CodexCliTaskConfig.model_validate(
        {
            "prefix_rules": [
                {
                    "pattern": ["git", ["status", "diff"]],
                    "decision": "prompt",
                }
            ]
        }
    )

    assert cfg.prefix_rules is not None
    assert cfg.prefix_rules[0].pattern == ["git", ["status", "diff"]]


def test_render_prefix_rules_defaults_to_allow():
    assert _render_prefix_rules([{"pattern": ["rg"]}]) == (
        'prefix_rule(\n    pattern = ["rg"],\n    decision = "allow",\n)\n'
    )


def test_render_prefix_rules_with_alternatives_and_a_justification():
    rule = {
        "pattern": ["shub", ["schedule", "deploy"]],
        "decision": "allow",
        "justification": "task needs Scrapy Cloud",
    }
    assert _render_prefix_rules([rule]) == (
        "prefix_rule(\n"
        '    pattern = ["shub", ["schedule", "deploy"]],\n'
        '    decision = "allow",\n'
        '    justification = "task needs Scrapy Cloud",\n'
        ")\n"
    )


def test_stage_run_env_uses_agents_skills(tmp_path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "probe-skill").mkdir(parents=True)
    (skills_dir / "probe-skill" / "SKILL.md").write_text("# skill")

    class Cfg:
        skills_dirs = [skills_dir]

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    CodexCliProvider().stage_run_env(run_dir, Cfg())
    staged = run_dir / ".agents" / "skills" / "probe-skill"
    assert staged.is_dir()
    assert not staged.is_symlink()
    assert (staged / "SKILL.md").is_file()


def test_get_global_skills_uses_codex_home(monkeypatch, tmp_path):
    codex_home = tmp_path / "custom-codex-home"
    skill_dir = codex_home / "skills" / "probe-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# skill")
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "regular-home")

    assert CodexCliProvider().get_global_skills() == ["probe-skill"]


_FAILING_CODEX = """
    import json

    print(json.dumps({{"type": "error", "message": {message!r}}}))
    raise SystemExit(1)
"""


@pytest.mark.parametrize(
    ("message", "error"),
    [
        (
            "exceeded retry limit, last status: 429 Too Many Requests, request id: 1",
            RateLimitError,
        ),
        (
            (
                "stream disconnected before completion: Rate limit reached for gpt-test "
                "in organization o on tokens per min. Please try again in 11s."
            ),
            RateLimitError,
        ),
        (
            "Selected model is at capacity. Please try a different model.",
            RateLimitError,
        ),
        ("You've hit your usage limit. Try again at 3:00 PM.", RateLimitExhausted),
        (
            "Quota exceeded. Check your plan and billing details.",
            RateLimitExhausted,
        ),
        ("model not supported", FrameworkError),
    ],
)
def test_invoke_tells_a_passing_limit_from_a_used_up_plan(
    fake_cli, monkeypatch, tmp_path, message, error
):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    fake_cli("codex", _FAILING_CODEX.format(message=message))

    with pytest.raises(error, match="codex exec exited with 1") as exc_info:
        _invoke(tmp_path / "cwd")

    assert exc_info.type is error


@pytest.mark.parametrize("reads_skill", [True, False])
def test_invoke_keeps_what_an_interrupted_run_streamed(
    fake_cli, developer_home, tmp_path, reads_skill
):
    """The session may not be written yet when the run is cut short."""
    command = "cat skills/probe-skill/SKILL.md" if reads_skill else "sleep 60"
    item = {"id": "i1", "type": "command_execution", "command": command}
    fake_cli(
        "codex",
        f"""
        import json, time

        print(json.dumps({{"type": "thread.started", "thread_id": "t1"}}))
        print(json.dumps({{"type": "item.started", "item": {item!r}}}), flush=True)
        time.sleep(60)
        """,
    )

    if reads_skill:
        result = _invoke(tmp_path / "cwd", stop_on_first_trigger=True)
        (skill,) = result.trajectory[-1].skill_invocations
        assert skill.skill_name == "probe-skill"
    else:
        with pytest.raises(ProviderTimeout) as exc_info:
            _invoke(tmp_path / "cwd", timeout_seconds=5)
        result = exc_info.value.partial_run_result
    assert command in Path(result.raw_transcript_path).read_text()


def test_skill_in_the_prompt_does_not_settle_a_run_that_waits_for_a_tool(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "agent_exam.providers.codex_cli.provider.find_session_explicit_skill_invocation",
        lambda thread_id, env: SkillInvocation("probe-skill", "explicit"),
    )
    state = StreamState(thread_id="t1", target_tool="mcp__files__read")

    _poll_session_for_skill(state, {})
    assert not state.kill_signal.is_set()

    state.target_tool = None
    _poll_session_for_skill(state, {})
    assert state.kill_signal.is_set()


def test_invoke_failure_reports_stream_errors_and_preserves_raw(monkeypatch, tmp_path):
    """A fatal codex exit must quote the JSON-stream error events (the only
    place codex reports why it died) and rescue the raw stream out of the
    ephemeral cwd tree before the runner deletes it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_codex = bin_dir / "codex"
    fake_codex.write_text(
        "#!/bin/sh\n"
        'echo \'{"type":"thread.started","thread_id":"t1"}\'\n'
        'echo \'{"type":"error","message":"Not signed in."}\'\n'
        "echo 'Reading additional input from stdin...' >&2\n"
        "exit 1\n"
    )
    fake_codex.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    stable_tmp = tmp_path / "stable-tmp"
    stable_tmp.mkdir()
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(stable_tmp))
    cwd = tmp_path / "run" / "attempt-cwd"
    cwd.mkdir(parents=True)

    with pytest.raises(FrameworkError) as exc_info:
        CodexCliProvider().invoke(
            prompt="x",
            model="",
            cwd=cwd,
            provider_options={},
            stop_on_first_trigger=False,
            timeout_seconds=30,
        )

    message = str(exc_info.value)
    assert "Not signed in." in message
    assert "raw stream preserved at" in message
    preserved = next(
        line.split(": ", 1)[1]
        for line in message.splitlines()
        if line.startswith("raw stream preserved at")
    )
    assert Path(preserved).is_file()
    assert "Not signed in." in Path(preserved).read_text()


def test_preflight_checks_binary(monkeypatch):
    def fake_run(*a, **kw):
        class _Out:
            returncode = 0
            stdout = "codex-cli 0.133.0"
            stderr = ""

        return _Out()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(CodexCliProvider, "get_global_skills", lambda self: [])
    results = CodexCliProvider().preflight(cfg=None)
    assert results[0].name == "codex binary"
    assert results[0].status == "OK"


def test_a_session_that_names_no_skill_goes_on(tmp_path):
    state = StreamState(thread_id="t1")
    _poll_session_for_skill(state, {"CODEX_HOME": str(tmp_path)})
    assert not state.kill_signal.is_set()


def test_stream_detected_skill_survives_user_only_rollout(tmp_path, ctx):
    """If Codex is stopped right after a skill read before writing an assistant
    turn to its rollout JSONL, the stream-detected skill must still be kept."""
    from agent_exam.assertions import first_skill, skill_not_invoked
    from agent_exam.providers.codex_cli.transcripts import build_run_result

    sessions_dir = tmp_path / "sessions" / "2026" / "12" / "29"
    sessions_dir.mkdir(parents=True)
    rollout = sessions_dir / "rollout-2026-12-29T00-00-00-t-user-only.jsonl"
    rollout.write_text(
        '{"type":"session_meta","payload":{"id":"t-user-only"}}\n'
        '{"type":"event_msg","payload":{"type":"user_message","message":"hi"}}\n',
        encoding="utf-8",
    )
    inv = SkillInvocation(
        skill_name="demo",
        trigger_kind="skill_md_read",
        triggered_by_tool_use_id="item_1",
    )
    state = StreamState(thread_id="t-user-only")
    result = build_run_result(
        state,
        wall_time_seconds=0.5,
        stream_detected_skill=inv,
        interrupted=True,
        env={"CODEX_HOME": str(tmp_path)},
    )
    assert [s.skill_name for t in result.trajectory for s in t.skill_invocations] == [
        "demo"
    ]
    assert first_skill.check(
        first_skill.FirstSkillConfig(skill="demo"), result, tmp_path, ctx
    ).pass_
    assert not skill_not_invoked.check(
        skill_not_invoked.SkillNotInvokedConfig(skill="demo"), result, tmp_path, ctx
    ).pass_
