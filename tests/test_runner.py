"""A run from its start to its report: what refuses it, what one attempt that
breaks down costs, and what is left of a run that is cut short."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

from agent_exam import pool
from agent_exam.config import load_config
from agent_exam.errors import (
    FrameworkError,
    ProviderTimeout,
    RateLimitExhausted,
    RunError,
    UsageError,
)
from agent_exam.providers.dummy import DummyProvider
from agent_exam.runner import RunRequest, run
from agent_exam.schemas import CheckResult

if TYPE_CHECKING:
    from pathlib import Path


def _project(root: Path, config: str = "", **tasks: str) -> Path:
    """A project with the skill and the suite `demo`, a task for every keyword."""
    for directory in ("evals/suites/demo/tasks", "skills/demo"):
        (root / directory).mkdir(parents=True)
    (root / "skills" / "demo" / "SKILL.md").write_text("# demo")
    (root / "pyproject.toml").write_text('[tool.agent-exam]\nevals_dir = "evals"\n')
    (root / "evals" / "config.yaml").write_text(
        config or "providers: {claude_code: {default_model: haiku}}\n"
    )
    for name, text in (tasks or {"t": "prompt: x\n"}).items():
        (root / "evals" / "suites" / "demo" / "tasks" / f"{name}.yaml").write_text(text)
    return root


def _run(root: Path, **request) -> int:
    fields = {
        "specs": [("demo", None)],
        "provider": "dummy",
        "model": "",
        "k": 1,
        "n_parallel": 1,
        "without_skill": False,
        **request,
    }
    return run(load_config(root), RunRequest(**fields))


def _run_dirs(root: Path) -> list[Path]:
    runs = root / "evals" / "runs"
    return sorted(runs.iterdir()) if runs.is_dir() else []


def _results(root: Path) -> tuple[dict, dict[str, str]]:
    """The run.json of the only run, and the verdict of every attempt in its
    report."""
    [run_dir] = _run_dirs(root)
    [report] = (run_dir / "reports").iterdir()
    return json.loads((run_dir / "run.json").read_text()), {
        f"{a['task']}/{a['attempt']}": a["verdict"]
        for a in json.loads(report.read_text())["attempts"]
    }


@pytest.fixture
def failing_prompts(monkeypatch) -> dict[str, BaseException]:
    """What the dummy harness raises, by prompt."""
    errors: dict[str, BaseException] = {}
    invoke = DummyProvider.invoke

    def invoke_or_fail(self, prompt, **kwargs):
        if prompt in errors:
            raise errors[prompt]
        return invoke(self, prompt, **kwargs)

    monkeypatch.setattr(DummyProvider, "invoke", invoke_or_fail)
    return errors


_THREE_TASKS = {"a": "prompt: fine\n", "b": "prompt: bad\n", "c": "prompt: fine\n"}


def test_a_complete_run_says_so(tmp_path):
    root = _project(tmp_path)
    assert _run(root) == 0
    run_json, verdicts = _results(root)
    assert run_json["incomplete"] is None
    assert verdicts == {"t/1": "pass"}


@pytest.mark.parametrize("error", [FrameworkError("harness died"), OSError("disk")])
def test_an_attempt_that_breaks_down_costs_only_itself(
    tmp_path, failing_prompts, error, capsys
):
    failing_prompts["bad"] = error
    root = _project(tmp_path, **_THREE_TASKS)
    assert _run(root) == 1
    run_json, verdicts = _results(root)
    assert run_json["incomplete"] is None
    assert verdicts == {"a/1": "pass", "b/1": "error", "c/1": "pass"}
    assert "attempt error demo::b attempt-1" in capsys.readouterr().err


def test_a_reality_check_with_an_errored_attempt_fails(tmp_path, failing_prompts):
    """Its verdicts are informational, but this one informs of nothing."""
    failing_prompts["bad"] = FrameworkError("harness died")
    root = _project(tmp_path, **_THREE_TASKS)
    assert _run(root, no_skills=True) == 1


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RateLimitExhausted("no budget left"), "no budget left"),
        (KeyboardInterrupt(), "interrupted"),
        (SystemExit(143), "terminated"),
    ],
)
def test_a_run_cut_short_reports_what_finished(
    tmp_path, failing_prompts, capsys, error, reason
):
    failing_prompts["bad"] = error
    root = _project(tmp_path, **_THREE_TASKS)
    with pytest.raises(type(error)):
        _run(root)
    run_json, verdicts = _results(root)
    assert run_json["incomplete"] == {
        "reason": reason,
        "attempts_planned": 3,
        "attempts_finished": 1,
    }
    assert verdicts == {"a/1": "pass"}
    assert "Incomplete:  1 of 3 attempts finished" in capsys.readouterr().out


def test_a_judge_out_of_rate_limit_ends_the_run(tmp_path, monkeypatch):
    def score(*args, **kwargs):
        raise RateLimitExhausted("judge")

    monkeypatch.setattr("agent_exam.runner.score_attempt", score)
    root = _project(tmp_path, **_THREE_TASKS)
    with pytest.raises(RateLimitExhausted):
        _run(root)
    run_json, verdicts = _results(root)
    assert run_json["incomplete"]["attempts_finished"] == 0
    assert verdicts == {}


def test_an_attempt_that_cannot_be_scored_is_an_error(tmp_path, monkeypatch, capsys):
    from agent_exam import runner

    score_attempt = runner.score_attempt

    def score(task, attempt_n, run_result, attempt_cwd, **kwargs):
        if task.name == "b" and run_result is not None:
            raise ValueError("judge crashed")
        return score_attempt(task, attempt_n, run_result, attempt_cwd, **kwargs)

    monkeypatch.setattr(runner, "score_attempt", score)
    root = _project(tmp_path, **_THREE_TASKS)
    assert _run(root) == 1
    assert _results(root)[1] == {"a/1": "pass", "b/1": "error", "c/1": "pass"}
    assert "judge crashed" in capsys.readouterr().err


def test_what_a_session_reveals_is_told_once(
    tmp_path, failing_prompts, monkeypatch, capsys
):
    """By the first attempt that has something to tell."""
    failing_prompts["fine"] = ProviderTimeout("too slow")
    checks = [CheckResult("skills", "OK"), CheckResult("plugins", "WARN", "one is on")]
    monkeypatch.setattr(DummyProvider, "session_checks", lambda *args, **kwargs: checks)
    root = _project(tmp_path, **_THREE_TASKS)
    assert _run(root, k=2) == 1
    assert _results(root)[1] == {
        "a/1": "timeout",
        "a/2": "timeout",
        "b/1": "pass",
        "b/2": "pass",
        "c/1": "timeout",
        "c/2": "timeout",
    }
    err = capsys.readouterr().err
    assert err.count("[WARN] plugins: one is on") == 1
    assert "[OK]" not in err


def test_a_trigger_that_timed_out_with_its_answer_is_graded(tmp_path, failing_prompts):
    """The agent went to work without the skill, which is a miss."""
    partial = DummyProvider().invoke(
        "x",
        model="",
        cwd=tmp_path,
        provider_options={},
        stop_on_first_trigger=True,
        timeout_seconds=1,
    )
    partial.metrics.n_tool_calls = 1
    failing_prompts["bad"] = ProviderTimeout("too slow", partial_run_result=partial)
    root = _project(tmp_path, t="kind: trigger\nskill: demo\npositive: [bad]\n")
    assert _run(root) == 1
    assert _results(root)[1] == {"t-0/1": "fail"}


def test_a_session_is_not_checked_for_the_skills_left_out(tmp_path, monkeypatch):
    left_out = []

    def session_checks(self, run_result, cfg, skills_excluded):
        left_out.append(skills_excluded)
        return []

    monkeypatch.setattr(DummyProvider, "session_checks", session_checks)
    root = _project(tmp_path)
    assert _run(root, without_skill=True) == 0
    assert left_out == [{"demo"}]


def test_an_archive_cut_short_does_not_cost_the_attempt(tmp_path, monkeypatch, capsys):
    def mirror(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("agent_exam.pool._mirror_cwd", mirror)
    root = _project(tmp_path)
    assert _run(root) == 0
    assert "archiving cwd failed" in capsys.readouterr().err


def test_a_token_endpoint_failing_mid_run_costs_the_attempts_it_fails(
    tmp_path, monkeypatch, capsys
):
    budgets = []

    def renew(cfg, names, budget):
        budgets.append(budget)
        if len(budgets) == 2:
            raise UsageError("token endpoint: HTTP 503")

    monkeypatch.setattr("agent_exam.pool.renew_tokens", renew)
    tasks = {**_THREE_TASKS, "a": "prompt: x\ntimeout_seconds: 42\n"}
    root = _project(tmp_path, **tasks)
    assert _run(root) == 1
    assert _results(root)[1] == {"a/1": "pass", "b/1": "error", "c/1": "pass"}
    assert "cannot attach the MCP servers: token endpoint" in capsys.readouterr().err
    assert budgets[0] == 42


def test_an_attempt_gets_its_token_once_it_is_its_turn(tmp_path, monkeypatch):
    """Attempts of a concurrency group can wait for longer than one lives."""
    events = []

    @contextlib.contextmanager
    def group():
        events.append("turn")
        yield
        events.append("over")

    monkeypatch.setitem(pool._WORKER_SEMAPHORES, "api", group())
    monkeypatch.setattr(pool, "renew_tokens", lambda *args: events.append("token"))
    monkeypatch.setattr(pool, "utc_now_iso", lambda: events.append("clock"))
    root = _project(
        tmp_path,
        "concurrency_groups: {api: 1}\n",
        t="prompt: x\nconcurrency_group: api\n",
    )
    assert _run(root) == 0
    assert events == ["turn", "clock", "token", "over", "clock"]


def test_the_attempts_start_time_is_their_own(tmp_path, monkeypatch):
    ticks = iter(range(100))
    monkeypatch.setattr("agent_exam.pool.utc_now_iso", lambda: next(ticks))
    root = _project(tmp_path)
    assert _run(root, k=2) == 0
    [run_dir] = _run_dirs(root)
    times = [
        json.loads((run_dir / f"artifacts/demo/t/attempt-{n}/attempt.json").read_text())
        for n in (1, 2)
    ]
    assert [(t["started_at"], t["finished_at"]) for t in times] == [(0, 1), (2, 3)]


@pytest.mark.parametrize(
    ("config", "request_fields", "message"),
    [
        ("skills_dirs: [./skillz]\n", {}, r"no such directory: \S+skillz"),
        ("", {"provider": "claude-code"}, "unknown harness 'claude-code'"),
        ("mcp_servers: {s: {command: no-such-command}}\n", {}, "not on PATH"),
        ("judge: {provider: nope}\n", {}, "unknown harness 'nope'"),
    ],
)
def test_a_run_that_cannot_start_leaves_no_run_behind(
    tmp_path, monkeypatch, config, request_fields, message
):
    """It would be the `latest` one, with nothing in it."""
    monkeypatch.setattr(DummyProvider, "supports_mcp", True, raising=False)
    root = _project(tmp_path, config)
    with pytest.raises(UsageError, match=message):
        _run(root, **request_fields)
    assert _run_dirs(root) == []


def test_a_project_with_neither_skills_nor_servers_is_refused(tmp_path):
    root = _project(tmp_path)
    shutil.rmtree(root / "skills")
    with pytest.raises(UsageError, match="nothing to evaluate"):
        _run(root)
    assert _run_dirs(root) == []


@pytest.mark.parametrize("no_mcp", [False, True])
def test_a_project_with_only_mcp_servers_runs(tmp_path, monkeypatch, no_mcp):
    monkeypatch.setattr(DummyProvider, "supports_mcp", True, raising=False)
    root = _project(tmp_path, "mcp_servers: {s: {command: sh}}\n")
    shutil.rmtree(root / "skills")
    assert _run(root, no_mcp=no_mcp) == 0
    assert len(_run_dirs(root)) == 1


def test_a_hook_can_build_the_server_and_supply_no_skills(tmp_path, monkeypatch):
    monkeypatch.setattr(DummyProvider, "supports_mcp", True, raising=False)
    config = "mcp_servers: {s: {command: '${PROJECT_ROOT}/server'}}\n"
    root = _project(tmp_path, config)
    shutil.rmtree(root / "skills")

    def build(*args):
        shutil.copy(sys.executable, root / "server")

    monkeypatch.setattr("agent_exam.runner.call_pre_run_hook", build)
    assert _run(root) == 0


@pytest.mark.parametrize(
    ("suite_yml", "task", "skill"),
    [
        ("evaluated_skills: [a]\n", "prompt: x\n", "a"),
        ("", "kind: trigger\nskill: b\nnegative: [x]\n", "b"),
        ("", "prompt: x\nassertions: [{skill_invoked: c}]\n", "c"),
        ("", "prompt: x\nassertions: [{first_skill: d}]\n", "d"),
    ],
)
def test_a_suite_about_a_skill_needs_skills(
    tmp_path, monkeypatch, suite_yml, task, skill
):
    """MCP servers do not make up for them there."""
    monkeypatch.setattr(DummyProvider, "supports_mcp", True, raising=False)
    root = _project(tmp_path, "mcp_servers: {s: {command: sh}}\n", t=task)
    shutil.rmtree(root / "skills")
    (root / "evals" / "suites" / "demo" / "suite.yml").write_text(suite_yml)
    with pytest.raises(UsageError, match=f"demo is about {skill}, but there are no"):
        _run(root)
    assert _run_dirs(root) == []


def test_no_skills_is_refused_when_there_are_none(tmp_path):
    root = _project(tmp_path, "mcp_servers: {s: {command: sh}}\n")
    shutil.rmtree(root / "skills")
    with pytest.raises(UsageError, match="identical to a normal one"):
        _run(root, no_skills=True)
    assert _run_dirs(root) == []


def test_nor_does_one_whose_servers_cannot_be_staged(tmp_path, monkeypatch):
    def stage(*args, **kwargs):
        raise UsageError("the token endpoint is down")

    monkeypatch.setattr("agent_exam.pool._stage_mcp", stage)
    root = _project(tmp_path)
    with pytest.raises(UsageError, match="endpoint is down"):
        _run(root)
    assert _run_dirs(root) == []


def test_a_suite_without_tasks_is_refused(tmp_path):
    root = _project(tmp_path)
    (root / "evals" / "suites" / "demo" / "tasks" / "t.yaml").unlink()
    with pytest.raises(UsageError, match="no tasks matched: demo"):
        _run(root)


def test_without_skill_needs_a_skill_to_withhold(tmp_path):
    root = _project(tmp_path)
    (root / "evals" / "suites" / "demo" / "suite.yml").write_text(
        "evaluated_skills: [dmeo]\n"
    )
    with pytest.raises(UsageError, match=r"suite 'demo' evaluates dmeo.*suite\.yml"):
        _run(root, without_skill=True)


@pytest.mark.parametrize("model", ["", "small"])
def test_an_alias_names_a_model_wherever_it_comes_from(tmp_path, model):
    root = _project(
        tmp_path,
        "providers:\n  dummy:\n    default_model: small\n"
        "    model_aliases: {small: full-model-id}\n",
    )
    assert _run(root, model=model) == 0
    assert _results(root)[0]["config"]["models"] == ["full-model-id"]


# --- The command itself, with harness processes ----------------------------

_CLAUDE = """
import os, pathlib, signal, subprocess, sys, time
prompt = sys.stdin.read()
log = pathlib.Path(os.environ["HARNESS_LOG"])
(log / f"{prompt}-{os.getpid()}").touch()
if prompt == "kill worker":
    # Not before the attempt that is to finish has.
    while not any(p.name.startswith("crash") for p in log.iterdir()):
        time.sleep(0.02)
    time.sleep(0.5)
    os.kill(os.getppid(), signal.SIGKILL)
if prompt == "wait":
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)

    def stop(*args):
        time.sleep(0.3)
        child.kill()
        sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    (log / f"child-{child.pid}").touch()
    time.sleep(60)
sys.exit(1)
"""


# A shell may start its background jobs with SIGINT ignored.
_MAIN = """
import shutil
import signal
signal.signal(signal.SIGINT, signal.default_int_handler)
from agent_exam.cli import main
main()
"""


@pytest.fixture
def harness_log(tmp_path, fake_cli, monkeypatch) -> Path:
    """The directory where the fake Claude Code leaves a file per session."""
    fake_cli("claude", _CLAUDE)
    log = tmp_path / "log"
    log.mkdir()
    monkeypatch.setenv("HARNESS_LOG", str(log))
    return log


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(condition) -> bool:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")


@posix_only
@pytest.mark.parametrize(
    ("signum", "n_parallel", "exit_code", "reason"),
    [
        (signal.SIGINT, 1, 130, "interrupted"),
        (signal.SIGINT, 3, 130, "interrupted"),
        (signal.SIGTERM, 1, 143, "terminated"),
        (signal.SIGTERM, 3, 143, "terminated"),
        # Only the workers are there to notice this one.
        (signal.SIGKILL, 3, -signal.SIGKILL, None),
    ],
)
def test_nothing_outlives_a_stopped_run(
    tmp_path, harness_log, signum, n_parallel, exit_code, reason
):
    root = _project(
        tmp_path / "proj",
        "mcp_servers: {files: {command: sh, env: {TOKEN: secret}}}\n",
        **{f"t{i}": "prompt: wait\n" for i in range(6)},
    )
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _MAIN,
            *("run", "demo", "--provider", "claude_code", "-n", str(n_parallel)),
        ],
        cwd=root,
        env={**os.environ, "TMPDIR": str(tmp)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        assert _wait_for(lambda: len(list(harness_log.glob("child-*"))) == n_parallel)
        assert list(tmp.glob("*/*.mcp.json"))
        # A terminal sends Ctrl-C to the whole group, `kill` to the one process.
        send = os.killpg if signum == signal.SIGINT else os.kill
        send(process.pid, signum)
        output, _ = process.communicate(timeout=20)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert process.returncode == exit_code
    assert "Traceback" not in output

    def started() -> list[int]:
        return [int(p.name.rsplit("-", 1)[1]) for p in harness_log.iterdir()]

    assert _wait_for(lambda: not any(map(_alive, started())))
    # A harness and its child each.
    assert len(started()) == 2 * n_parallel
    if reason is not None:
        assert _results(root)[0]["incomplete"]["reason"] == reason
        assert list(tmp.iterdir()) == []


@posix_only
@pytest.mark.parametrize(
    ("tasks", "k"),
    [
        (
            {
                "a": "prompt: crash\n",
                "b": "prompt: kill worker\n",
                "c": "prompt: wait\n",
            },
            1,
        ),
        # The second attempts are submitted once all the first ones are in.
        (
            {"t": "kind: trigger\nskill: demo\npositive: [crash, kill worker, wait]\n"},
            2,
        ),
    ],
)
def test_a_worker_that_dies_ends_the_run(tmp_path, harness_log, tasks, k):
    """What finished before is still reported, and the others are stopped."""
    root = _project(tmp_path / "proj", **tasks)
    with pytest.raises(RunError, match="a worker process died"):
        _run(root, provider="claude_code", n_parallel=3, k=k)
    run_json, verdicts = _results(root)
    assert run_json["incomplete"]["attempts_planned"] == 3 * k
    assert set(verdicts.values()) == {"error"}
    assert len(verdicts) == run_json["incomplete"]["attempts_finished"] == 1
    others = [
        int(p.name.rsplit("-", 1)[1])
        for pattern in ("wait-*", "child-*")
        for p in harness_log.glob(pattern)
    ]
    assert _wait_for(lambda: not any(map(_alive, others)))


def test_no_attempts_is_not_a_number_of_attempts(tmp_path, monkeypatch, capsys):
    from agent_exam import cli

    monkeypatch.chdir(_project(tmp_path))
    monkeypatch.setattr("sys.argv", ["agent-exam", "demo", "-k", "0"])
    monkeypatch.setattr("agent_exam.cli.signal.signal", lambda *args: None)
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 2
    assert "0 is not in the range" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "exit_code", "message"),
    [
        (KeyboardInterrupt(), 130, "interrupted"),
        (UsageError("bad config"), 2, "error: bad config"),
        (RateLimitExhausted("no budget"), 3, "error: no budget"),
    ],
)
def test_exit_codes_of_the_command(
    tmp_path, monkeypatch, capsys, error, exit_code, message
):
    from agent_exam import cli

    def stop(*args, **kwargs):
        raise error

    handlers = {}
    monkeypatch.chdir(_project(tmp_path))
    monkeypatch.setattr("sys.argv", ["agent-exam", "demo", "--provider", "dummy"])
    monkeypatch.setattr("agent_exam.cli.signal.signal", handlers.__setitem__)
    monkeypatch.setattr("agent_exam.runner.run_plan", stop)
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == exit_code
    assert capsys.readouterr().err.strip().endswith(message)

    with pytest.raises(SystemExit) as excinfo:
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert excinfo.value.code == 143
