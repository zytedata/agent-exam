from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.run_dirs import assertion, entry, write_attempt, write_report, write_run

from agent_exam.artifacts import RunPaths
from agent_exam.commands import diff
from agent_exam.errors import UsageError

if TYPE_CHECKING:
    from pathlib import Path

OLD, NEW = "run-2026-04-23-1500", "run-2026-04-23-1600"


def _diff(evals: Path, capsys, **kwargs) -> str:
    assert diff.run(evals, "prev", "latest", **kwargs) == 0
    return capsys.readouterr().out


def test_nothing_changed(tmp_path, capsys):
    write_run(tmp_path, OLD, entry())
    write_run(tmp_path, NEW, entry())
    assert _diff(tmp_path, capsys) == (
        f"Diff: {OLD} (2026-04-23-150000) → {NEW} (2026-04-23-160000)\n"
        "Mode: run → run\n"
        "Harness: claude_code (haiku) → claude_code (haiku)\n"
        "\n"
        "Verdict changes: none\n"
        "\n"
        "Metric deltas: none above threshold\n"
        "\n"
        "Grader changes: none\n"
    )


def test_changes(tmp_path, capsys):
    old = assertion("file_contains", {"path": "a.py", "pattern": "import"})
    kept = assertion("file_contains", {"path": "a.py", "pattern": "class"})
    new = assertion("tool_called", "Read")
    write_run(tmp_path, OLD, entry("t", 1, "fail", old, kept))
    write_run(tmp_path, NEW, entry("t", 1, "pass", kept, new), cost=0.02)
    out = _diff(tmp_path, capsys)
    assert "Verdict changes (1):\n  s::t attempt-1   FAIL → PASS\n" in out
    assert (
        "Metric deltas (1):\n"
        "  s::t attempt-1   cost $0.0100 → $0.0200  (+100%, threshold ±15%)\n"
    ) in out
    assert (
        "Grader changes (2):\n"
        "  s::t  [removed] file_contains:a.py\n"
        "  s::t  [added] tool_called:Read\n"
    ) in out
    assert "Not compared" not in out


def test_attempts_of_one_run_only_are_listed(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("t"), entry("gone", verdict="fail"))
    write_run(tmp_path, NEW, entry("t", 1), entry("t", 2))
    assert (
        "Not compared (2):\n"
        f"  s::gone attempt-1   only in {OLD}\n"
        f"  s::t attempt-2   only in {NEW}\n"
    ) in _diff(tmp_path, capsys)
    # A scope limits them too.
    assert "Not compared (1):\n" in _diff(tmp_path, capsys, scope="s::t")


@pytest.mark.parametrize(
    ("other", "label"),
    [
        ({"model": "opus"}, "claude_code (opus)"),
        ({"provider": "codex_cli", "model": None}, "codex_cli (default)"),
    ],
)
def test_another_harness_or_model_is_warned_about(tmp_path, capsys, other, label):
    write_run(tmp_path, OLD, entry())
    write_run(tmp_path, NEW, entry(), **other)
    out = _diff(tmp_path, capsys)
    assert f"Harness: claude_code (haiku) → {label}\n" in out
    assert "WARNING: comparing across harnesses or models." in out


def test_another_mode_is_warned_about(tmp_path, capsys):
    write_run(tmp_path, OLD, entry(), mode="without-skill")
    write_run(tmp_path, NEW, entry())
    out = _diff(tmp_path, capsys)
    assert "Mode: without-skill → run\n" in out
    assert "WARNING: comparing across modes" in out
    assert "harnesses or models" not in out


def test_no_warning_when_a_run_left_nothing_to_tell_the_harness_by(tmp_path, capsys):
    write_run(tmp_path, OLD, entry(verdict="error"))
    RunPaths(tmp_path, OLD).attempt_json("s", "t", 1).unlink()
    write_run(tmp_path, NEW, entry())
    out = _diff(tmp_path, capsys)
    assert "Harness: ? → claude_code (haiku)\n" in out
    assert "WARNING" not in out


def test_a_partial_rescore_leaves_the_whole_run_to_compare(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("a"), entry("b"))
    write_run(tmp_path, NEW, entry("a", verdict="fail"), entry("b", verdict="fail"))
    write_report(tmp_path, NEW, "2026-04-23-160500", entry("b"))
    out = _diff(tmp_path, capsys)
    assert "Verdict changes (1):\n  s::a attempt-1   PASS → FAIL\n" in out
    assert "Not compared" not in out
    # Unless one report was asked for.
    out = _diff(tmp_path, capsys, report_b="2026-04-23-160500")
    assert "Verdict changes: none\n" in out
    assert f"s::a attempt-1   only in {OLD}\n" in out


def test_scope(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("a"), entry("b"))
    write_run(tmp_path, NEW, entry("a", verdict="fail"), entry("b", verdict="fail"))
    out = _diff(tmp_path, capsys, scope="s::b")
    assert "Scope: s::b\n" in out
    assert "Verdict changes (1):\n  s::b attempt-1 " in out
    assert "Verdict changes (2):" in _diff(tmp_path, capsys, scope="s")
    with pytest.raises(UsageError, match="neither run has attempts in s::nope"):
        _diff(tmp_path, capsys, scope="s::nope")


@pytest.mark.parametrize("which", [OLD, NEW])
def test_a_run_without_a_report(tmp_path, capsys, which):
    write_run(tmp_path, OLD, entry())
    write_run(tmp_path, NEW, entry())
    write_attempt(tmp_path, which)
    for path in RunPaths(tmp_path, which).reports_dir.iterdir():
        path.unlink()
    with pytest.raises(UsageError, match=f"no report in run {which}"):
        _diff(tmp_path, capsys)
