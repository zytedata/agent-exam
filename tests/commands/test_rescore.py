"""End-to-end tests for `agent-exam rescore`.

Each builds a minimal project root (pyproject.toml + evals/ tree + one run dir
with frozen attempt artifacts) inside tmp_path, swaps in a stub provider
so no real LLM calls happen, then drives `commands.rescore.run()`
directly and inspects the new report file.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from fixtures.run_dirs import entry, write_attempt, write_report, write_run

from agent_exam.commands import rescore
from agent_exam.commands._loader import load_run
from agent_exam.errors import RateLimitExhausted, UsageError
from agent_exam.providers.base import Provider
from agent_exam.schemas import Metrics, RunResult, TextBlock, Tokens, Turn

if TYPE_CHECKING:
    from pathlib import Path


class _StubJudgeProvider(Provider):
    """Provider stub: routes `invoke()` through a verdict map, records calls.

    Used so rescore tests can drive `commands.rescore.run()` end-to-end
    without spawning a real harness — `get_provider` is monkey-patched
    to return an instance of this class.
    """

    name = "claude_code"

    def __init__(
        self,
        verdict_map: dict[str, str | Exception],
        calls: list[tuple[str, str]],
    ):
        self.verdict_map = verdict_map
        self.calls = calls

    def invoke(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        provider_options: dict,
        stop_on_first_trigger: bool,
        timeout_seconds: int,
    ) -> RunResult:
        response = self._response_for(prompt)
        return RunResult(
            trajectory=[
                Turn(role="user", content=[TextBlock(text=prompt)]),
                Turn(
                    role="assistant",
                    content=[TextBlock(text=response)],
                    model=model,
                    tokens=Tokens(input=0, output=0, cache_read=0),
                    context=0,
                ),
            ],
            metrics=Metrics(
                wall_time_seconds=0.0,
                tokens=Tokens(input=0, output=0, cache_read=0),
                cost_usd=0.0,
                peak_context=0,
                turn_count=1,
                raw={"provider": "stub"},
            ),
        )

    def _response_for(self, prompt: str) -> str:
        for key, response in self.verdict_map.items():
            if key in prompt:
                self.calls.append((key, prompt))
                if isinstance(response, Exception):
                    raise response
                if response in ("YES", "NO", "UNCLEAR"):
                    return f"reasoning cites {key}\nVERDICT: {response}"
                return response
        self.calls.append(("(default)", prompt))
        return "default reasoning\nVERDICT: YES"


_PYPROJECT = """\
[tool.agent-exam]
evals_dir = "evals"
"""

_CONFIG = """\
default_harness: claude_code
providers:
  claude_code:
    judge_model: haiku-test
judge:
  timeout_seconds: 10
"""


RUN = "run-2026-04-23-1500"


@pytest.fixture
def evals(tmp_path, monkeypatch) -> Path:
    """The evals dir of an empty project, which is the current directory."""
    root = tmp_path / "project"
    (root / "evals" / "suites" / "s" / "tasks").mkdir(parents=True)
    (root / "pyproject.toml").write_text(_PYPROJECT)
    (root / "evals" / "config.yaml").write_text(_CONFIG)
    monkeypatch.chdir(root)
    return root / "evals"


def _write_task(evals: Path, *assertions: str, task: str = "t", **fields: str) -> None:
    lines = ["kind: execute", "prompt: do the thing"]
    lines += [f"{name}: {value}" for name, value in fields.items()]
    lines += ["assertions:", *(f"  - {a}" for a in assertions)]
    (evals / "suites" / "s" / "tasks" / f"{task}.yaml").write_text("\n".join(lines))


def _write_trigger(evals: Path, positive: list[str], negative: list[str]) -> None:
    lines = ["kind: trigger", "skill: my-skill"]
    lines += ["positive:", *(f"  - {prompt}" for prompt in positive)]
    lines += ["negative:", *(f"  - {prompt}" for prompt in negative)]
    (evals / "suites" / "s" / "tasks" / "trigger.yaml").write_text("\n".join(lines))


def _stub_judge(
    monkeypatch, verdict_map: dict[str, str | Exception]
) -> list[tuple[str, str]]:
    r"""Replace `commands.rescore.get_provider` with one that hands back
    a stub provider — every judge LLM call routes through it.

    `verdict_map` is `{prompt_substring_match: "YES"|"NO"|raw_response|exception}`.
    Default when no key matches: "reasoning\\nVERDICT: YES".
    """
    calls: list[tuple[str, str]] = []  # (criterion_key, prompt)
    stub_provider = _StubJudgeProvider(verdict_map, calls)
    monkeypatch.setattr(
        "agent_exam.commands.rescore.get_provider", lambda _name: stub_provider
    )
    return calls


def _rescored(evals: Path) -> dict[tuple[str, int], dict]:
    """The attempts in the newest report, by task and number."""
    return {
        (a["task"], a["attempt"]): a for a in load_run(evals, RUN).reports[-1].attempts
    }


def _verdicts(evals: Path) -> dict[tuple[str, int], str]:
    return {key: a["verdict"] for key, a in _rescored(evals).items()}


def test_rescore_unchanged_yaml_hits_cache(evals, monkeypatch):
    """A second rescore with the same YAML hits the cache and skips LLM calls."""
    _write_task(evals, "judge: The response reports success.")
    write_run(evals, RUN, entry())
    calls = _stub_judge(monkeypatch, {})

    assert rescore.run(evals, RUN) == 0
    assert _rescored(evals)["t", 1]["assertions"][0]["details"]["cache"] == "miss"
    assert len(calls) == 1

    assert rescore.run(evals, RUN) == 0
    [graded] = _rescored(evals)["t", 1]["assertions"]
    assert graded["details"]["cache"] == "hit"
    assert graded["details"]["verdict"] == "YES"
    assert len(calls) == 1


def test_rescore_changed_criterion_is_cache_miss(evals, monkeypatch):
    """Tightening the criterion between two gradings forces a fresh judge call."""
    _write_task(evals, "judge: The response reports success.")
    write_run(evals, RUN, entry())
    calls = _stub_judge(monkeypatch, {"NEW CRITERION": "NO"})
    assert rescore.run(evals, RUN) == 0

    _write_task(evals, "judge: NEW CRITERION that was never cached.")
    assert rescore.run(evals, RUN) == 1
    [graded] = _rescored(evals)["t", 1]["assertions"]
    assert graded["details"]["verdict"] == "NO"
    assert graded["details"]["cache"] == "miss"
    assert len(calls) == 2


def test_a_trigger_case_is_found_by_its_prompt(evals, monkeypatch, capsys):
    """Its index in the archive is from the lists as they were at the time."""
    _write_trigger(evals, ["Fire."], ["Do not fire.", "Nor here."])
    run = write_run(evals, RUN)
    write_attempt(evals, RUN, "trigger-0", prompt="Dropped since.")
    write_attempt(evals, RUN, "trigger-1", prompt="Fire.\n")
    write_attempt(evals, RUN, "trigger-2", prompt="Do not fire.")
    write_report(evals, RUN, "2026-04-23-150000", entry("trigger-0"))
    _stub_judge(monkeypatch, {})

    assert rescore.run(evals, RUN) == 1
    graded = _rescored(evals)
    assert {
        task: (a["verdict"], [x["type"] for x in a["assertions"]])
        for (task, _), a in graded.items()
    } == {
        "trigger-1": ("fail", ["first_skill"]),
        "trigger-2": ("pass", ["skill_not_invoked"]),
    }
    err = capsys.readouterr().err
    assert "skipped s::trigger-0 attempt-1" in err
    assert "prompt is no longer in the task file" in err

    reports = len(list(run.reports_dir.iterdir()))
    with pytest.raises(UsageError, match="can be graded with the task files"):
        rescore.run(evals, f"{RUN}::s::trigger-0")
    assert len(list(run.reports_dir.iterdir())) == reports


def test_a_trigger_case_is_found_though_the_harness_expanded_its_prompt(
    evals, monkeypatch
):
    _write_trigger(evals, ["/skill:demo now"], ["Do not fire."])
    write_run(evals, RUN)
    write_attempt(
        evals,
        RUN,
        "trigger-0",
        prompt='<skill name="demo">...</skill> now',
        sent_prompt="/skill:demo now",
    )
    _stub_judge(monkeypatch, {})

    rescore.run(evals, RUN)
    assert list(_rescored(evals)) == [("trigger-0", 1)]


# The last one has a file of that name, but one with the cases `trigger-<index>`.
@pytest.mark.parametrize("task", ["ghost", "ghost-1", "trigger"])
def test_rescore_errors_cleanly_when_yaml_missing(evals, monkeypatch, task):
    _write_trigger(evals, ["Fire."], ["Do not fire."])
    write_run(evals, RUN, entry(task))
    _stub_judge(monkeypatch, {})
    with pytest.raises(UsageError, match="task YAML not found"):
        rescore.run(evals, RUN)


@pytest.mark.parametrize(
    ("scope", "recorded"),
    [
        ("", None),
        ("::s", {"suite": "s"}),
        ("::s::t", {"suite": "s", "task": "t"}),
    ],
)
def test_rescore_scope_dict_written(evals, monkeypatch, scope, recorded):
    _write_task(evals, "judge: x.")
    write_run(evals, RUN, entry())
    _stub_judge(monkeypatch, {})

    rescore.run(evals, f"{RUN}{scope}")
    report = load_run(evals, RUN).reports[-1]
    assert json.loads(report.path.read_text())["scope"] == recorded


@pytest.mark.parametrize(
    ("scope", "message"),
    [
        ("", "no archived attempts in"),
        ("::nope", "no archived attempts for suite 'nope'"),
        ("::s::nope", "no archived attempts for s::nope"),
        ("::s::t::attempt-1", "does not accept ::attempt-N"),
    ],
)
def test_nothing_to_rescore(evals, scope, message):
    write_run(evals, RUN, *([entry()] if scope else []))
    with pytest.raises(UsageError, match=message):
        rescore.run(evals, f"{RUN}{scope}")


@pytest.mark.parametrize("verdict", ["timeout", "error"])
def test_an_attempt_that_did_not_finish_keeps_its_verdict(evals, monkeypatch, verdict):
    """However well what it left behind would grade."""
    _write_task(evals, "judge: x.")
    write_run(evals, RUN, entry(verdict=verdict), error_verdict=verdict)
    calls = _stub_judge(monkeypatch, {})

    assert rescore.run(evals, RUN) == 1
    assert _verdicts(evals) == {("t", 1): verdict}
    assert calls == []


@pytest.mark.parametrize(
    ("initial", "attempt", "expected"),
    [
        ("timeout", {}, "timeout"),
        ("error", {"mcp_server_status": {"files": "failed"}}, "error"),
        (
            "error",
            {"mcp_server_status": {}, "mcp_servers_attached": ["files"]},
            "error",
        ),
        # All was well until the scoring, which is being done over.
        ("error", {}, "pass"),
        ("error", {"mcp_server_status": {"files": "connected"}}, "pass"),
        ("fail", {}, "pass"),
        # An attempt.json with the field is the better source.
        ("error", {"error_verdict": None}, "pass"),
    ],
)
def test_without_an_error_verdict_the_runs_own_report_tells(
    evals, monkeypatch, initial, attempt, expected
):
    _write_task(evals, "judge: x.")
    write_run(evals, RUN, entry(verdict=initial), **attempt)
    _stub_judge(monkeypatch, {})

    for _ in range(2):  # the second time there is a newer report
        rescore.run(evals, RUN)
        assert _verdicts(evals) == {("t", 1): expected}


def test_a_known_issue_is_kept_with_a_carried_over_verdict(evals, monkeypatch):
    write_run(evals, RUN, entry(verdict="timeout", known_issue="#42"))
    _stub_judge(monkeypatch, {})
    rescore.run(evals, RUN)
    assert _rescored(evals)["t", 1]["known_issue"] == "#42"


def test_an_attempt_that_cannot_be_graded_is_an_error_of_its_own(
    evals, monkeypatch, capsys
):
    _write_task(evals, "judge: x.")
    run = write_run(evals, RUN, *(entry(attempt=n) for n in range(1, 6)))
    # The worker crashed, leaving nothing to archive.
    write_report(
        evals,
        RUN,
        "2026-04-23-150000",
        *(entry(attempt=n) for n in range(1, 6)),
        entry(attempt=6, verdict="error"),
    )
    run.attempt_json("s", "t", 2).unlink()
    run.trajectory_json("s", "t", 3).unlink()
    write_attempt(evals, RUN, attempt=4, output="An odd reply.")
    calls = _stub_judge(monkeypatch, {"An odd reply.": RuntimeError("judge is down")})

    assert rescore.run(evals, RUN) == 1
    assert _verdicts(evals) == {
        ("t", 1): "pass",
        ("t", 2): "error",
        ("t", 3): "error",
        ("t", 4): "error",
        ("t", 5): "pass",
        ("t", 6): "error",
    }
    assert len(calls) == 2  # attempt 5 ended like attempt 1, so it hits the cache
    err = capsys.readouterr().err
    assert "scoring error s::t attempt-2: " in err
    assert "needs both attempt.json and trajectory.json" in err
    assert "scoring error s::t attempt-4: RuntimeError('judge is down')" in err


def test_a_judge_without_a_reply_is_an_error(evals, monkeypatch):
    _write_task(evals, "judge: x.")
    write_run(evals, RUN, entry())
    _stub_judge(monkeypatch, {"do the thing": " "})
    assert rescore.run(evals, RUN) == 1
    assert _verdicts(evals) == {("t", 1): "error"}


def test_running_out_of_rate_limit_retries_ends_the_rescore(evals, monkeypatch):
    _write_task(evals, "judge: x.")
    run = write_run(evals, RUN, entry())
    _stub_judge(monkeypatch, {"do the thing": RateLimitExhausted("slow down")})
    with pytest.raises(RateLimitExhausted):
        rescore.run(evals, RUN)
    assert len(list(run.reports_dir.iterdir())) == 1


def test_an_interrupted_run_can_be_rescored(evals, monkeypatch):
    """Such a run has archived attempts but no report."""
    _write_task(evals, "judge: x.")
    run = write_run(evals, RUN)
    write_attempt(evals, RUN)
    # Not one of ours.
    (run.artifacts_dir / "s" / "t" / "attempt-1.bak").mkdir()
    for path in run.reports_dir.iterdir():
        path.unlink()
    _stub_judge(monkeypatch, {})
    assert rescore.run(evals, RUN) == 0
    assert _verdicts(evals) == {("t", 1): "pass"}


def test_exit_code_is_that_of_a_run(evals, monkeypatch):
    """Neither a known issue nor a reality check fails the command."""
    _write_task(evals, "judge: x.", known_issue="'#42'")
    write_run(evals, RUN, entry())
    _stub_judge(monkeypatch, {"x.": "NO"})
    assert rescore.run(evals, RUN) == 0
    assert _verdicts(evals) == {("t", 1): "known_issue"}

    _write_task(evals, "judge: x.")
    assert rescore.run(evals, RUN) == 1
    write_run(evals, RUN, entry(), mode="without-skill")
    assert rescore.run(evals, RUN) == 0
    assert _verdicts(evals) == {("t", 1): "fail"}


def test_assertions_are_graded_for_the_harness_that_ran(evals, monkeypatch):
    _write_task(evals, "{judge: x., providers: [claude_code]}")
    write_run(evals, RUN, entry(), provider="codex_cli")
    calls = _stub_judge(monkeypatch, {})
    assert rescore.run(evals, RUN) == 0
    assert _rescored(evals)["t", 1]["assertions"][0]["skipped_reason"]
    assert calls == []


def test_the_run_is_seen_whole_after_a_rescore_of_one_task(evals, monkeypatch):
    for task in ("t", "other"):
        _write_task(evals, "judge: x.", task=task)
    write_run(evals, RUN, entry(verdict="fail"), entry("other", verdict="fail"))
    _stub_judge(monkeypatch, {})
    assert rescore.run(evals, f"{RUN}::s::t") == 0

    latest = load_run(evals, RUN).latest_report
    assert latest is not None
    assert [(a["task"], a["verdict"]) for a in latest.attempts] == [
        ("other", "fail"),
        ("t", "pass"),
    ]
