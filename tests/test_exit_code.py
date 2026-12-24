"""What `run` and `rescore` make of the same attempts: their verdicts, and the
exit code that comes of those."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from agent_exam.commands import rescore
from agent_exam.config import load_config
from agent_exam.errors import ProviderTimeout
from agent_exam.providers.dummy import DummyProvider
from agent_exam.report import AttemptReport, exit_code
from agent_exam.runner import RunRequest, run

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("verdicts", "run_mode", "expected"),
    [
        (["pass", "known_issue", "unexpected_pass"], "run", 0),
        (["pass", "fail"], "run", 1),
        (["timeout"], "run", 1),
        (["error"], "run", 1),
        (["fail", "timeout"], "without-skill", 0),
        (["pass", "error"], "without-skill", 1),
        (["fail"], "no-mcp", 0),
        ([], "run", 0),
    ],
)
def test_exit_code(verdicts, run_mode, expected):
    reports = [AttemptReport("s", "t", 1, verdict, []) for verdict in verdicts]
    assert exit_code(reports, run_mode) == expected


def _run_and_rescore(root: Path, monkeypatch, **request) -> tuple[int, int, dict, list]:
    """The exit code of a run of `s::t` and that of its rescore, with the
    attempt.json and the verdict in each report."""
    evals = root / "evals"
    exit_code = run(
        load_config(root),
        RunRequest(
            specs=[("s", None)],
            provider="dummy",
            model="",
            k=1,
            n_parallel=1,
            cleanup_tmp_root=True,
            **{"without_skill": False, **request},
        ),
    )
    monkeypatch.chdir(root)
    rescored = rescore.run(evals, "latest")
    [run_dir] = (evals / "runs").iterdir()
    attempt = json.loads(
        (run_dir / "artifacts" / "s" / "t" / "attempt-1" / "attempt.json").read_text()
    )
    verdicts = [
        json.loads(path.read_text())["attempts"][0]["verdict"]
        for path in (run_dir / "reports").iterdir()
    ]
    return exit_code, rescored, attempt, verdicts


@pytest.fixture
def root(tmp_path) -> Path:
    tasks = tmp_path / "evals" / "suites" / "s" / "tasks"
    tasks.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[tool.agent-exam]\nevals_dir = "evals"\n')
    (tmp_path / "evals" / "config.yaml").write_text(
        "default_harness: dummy\nskills_dirs: []\n"
    )
    (tasks / "t.yaml").write_text(
        "kind: execute\nprompt: x\nassertions:\n  - file_exists: a.txt\n"
    )
    return tmp_path


def test_a_failure(root, monkeypatch):
    ran, rescored, attempt, verdicts = _run_and_rescore(root, monkeypatch)
    assert (ran, rescored) == (1, 1)
    assert attempt["error_verdict"] is None
    assert attempt["prompt"] == "x"
    assert verdicts == ["fail", "fail"]


def test_a_reality_check(root, monkeypatch):
    (root / "skills" / "s").mkdir(parents=True)
    (root / "skills" / "s" / "SKILL.md").write_text("# s")
    (root / "evals" / "config.yaml").write_text("default_harness: dummy\n")
    ran, rescored, _, verdicts = _run_and_rescore(root, monkeypatch, no_skills=True)
    assert (ran, rescored) == (0, 0)
    assert verdicts == ["fail", "fail"]


def test_a_timeout(root, monkeypatch):
    """The archive is of a session cut short, which is no result to grade."""
    (root / "evals" / "suites" / "s" / "tasks" / "t.yaml").write_text(
        "kind: execute\nprompt: x\nassertions: []\n"
    )
    invoke = DummyProvider.invoke

    def timed_out(self, **kwargs):
        raise ProviderTimeout("too slow", invoke(self, **kwargs))

    monkeypatch.setattr(DummyProvider, "invoke", timed_out)
    ran, rescored, attempt, verdicts = _run_and_rescore(root, monkeypatch)
    assert (ran, rescored) == (1, 1)
    assert attempt["error_verdict"] == "timeout"
    assert verdicts == ["timeout", "timeout"]
