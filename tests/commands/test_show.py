from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.run_dirs import assertion, entry, write_attempt, write_report, write_run

from agent_exam.commands import show
from agent_exam.errors import UsageError

if TYPE_CHECKING:
    from pathlib import Path

OLD, NEW = "run-2026-04-23-1500", "run-2026-04-23-1600"


def _rows(out: str, marker: str = "attempt-") -> list[list[str]]:
    """The cells of a table's rows, which are two spaces apart or more."""
    return [
        [cell.strip() for cell in line.split("  ") if cell.strip()]
        for line in out.splitlines()
        if marker in line and "::attempt-" not in line
    ]


def _deltas(evals: Path, capsys) -> dict[str, str]:
    """What `show latest` has under "Δ vs prev", by task and attempt."""
    assert show.run(evals, "latest") == 0
    rows = _rows(capsys.readouterr().out)
    return {
        f"{row[0].removeprefix('s::')} {row[1]}": row[-1]
        for row in rows
        if len(row) == 8
    }


def test_run_summary(tmp_path, capsys):
    run = write_run(
        tmp_path,
        NEW,
        entry("a", 1, "pass", assertion("judge", "x")),
        entry("b", 1, "fail", assertion("judge", "x", passed=False)),
    )
    assert show.run(tmp_path, "latest") == 0
    out = capsys.readouterr().out
    assert _rows(out) == [
        ["s::a", "attempt-1", "1/1", "$0.0100", "10.0s", "1.0k", "—"],
        ["s::b", "attempt-1", "0/1", "$0.0100", "10.0s", "1.0k", "—"],
    ]
    report = run.report_file("2026-04-23-160000")
    assert "Report:    2026-04-23-160000\n" in out
    assert f"Report:    {report}\n" in out
    assert f"Inspect:   uv run agent-exam show {NEW}::s::a\n" in out


def test_a_run_that_was_cut_short_says_so(tmp_path, capsys):
    cut = {
        "reason": "out of quota\nstderr tail:\n...",
        "attempts_planned": 3,
        "attempts_finished": 1,
    }
    write_run(tmp_path, NEW, entry(), incomplete=cut)
    assert show.run(tmp_path, "latest") == 0
    out = capsys.readouterr().out
    assert "\nCut short: 1 of 3 attempts finished (out of quota)\n" in out


def test_a_partial_rescore_leaves_the_other_attempts_in_view(tmp_path, capsys):
    failed = assertion("judge", "x", passed=False)
    entries = [entry("a", 1, "fail", failed), entry("b", 1, "fail", failed)]
    write_run(tmp_path, NEW, *entries)
    passed = entry("b", 1, "pass", assertion("judge", "x"))
    # Of the same second, and told apart by number.
    for n in range(2, 11):
        write_report(tmp_path, NEW, f"2026-04-23-160000-{n}", entries[1])
    write_report(tmp_path, NEW, "2026-04-23-160000-11", passed)

    assert show.run(tmp_path, "latest") == 0
    out = capsys.readouterr().out
    assert [row[:3] for row in _rows(out)] == [
        ["s::a", "attempt-1", "0/1"],
        ["s::b", "attempt-1", "1/1"],
    ]
    # Both reports it is from are named, the newest first.
    assert (
        "Report:    2026-04-23-160000-11, 2026-04-23-160000 "
        "(11 total; others: 2026-04-23-160000-10, "
    ) in out
    assert "use --report <ts> to pick)" in out

    # An attempt has the report that graded it.
    assert show.run(tmp_path, "latest::s::a") == 0
    assert "Report:   2026-04-23-160000 (11 total;" in capsys.readouterr().out

    # One report by name is only what is in it.
    assert show.run(tmp_path, "latest", report_ts="2026-04-23-160000-11") == 0
    out = capsys.readouterr().out
    assert [row[0] for row in _rows(out)] == ["s::b"]
    assert "Report:    2026-04-23-160000-11 (11 total; others: " in out


def test_all_reports_in_view(tmp_path, capsys):
    write_run(tmp_path, NEW, entry("a"), entry("b"))
    write_report(tmp_path, NEW, "2026-04-23-170000", entry("b"))
    assert show.run(tmp_path, "latest") == 0
    assert (
        "Report:    2026-04-23-170000, 2026-04-23-160000 "
        "(2 total; use --report <ts> to pick)\n"
    ) in capsys.readouterr().out


def test_deltas_are_attempt_by_attempt(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("t", 1), entry("t", 2))
    write_attempt(tmp_path, OLD, "t", 2, cost=0.02)
    write_run(tmp_path, NEW, *(entry("t", n) for n in (1, 2, 3)), cost=0.02)
    # The third has none to compare with, and the second changed nothing.
    assert _deltas(tmp_path, capsys) == {"t attempt-1": "cost +100%"}


def test_prev_is_the_previous_run_of_the_task(tmp_path, capsys):
    write_run(tmp_path, "run-2026-04-23-1400", entry("a"), entry("b"), cost=0.04)
    write_run(tmp_path, OLD, entry("b"), cost=0.01)
    # The archive of a run that was interrupted before its run.json.
    write_attempt(tmp_path, "run-2026-04-23-1501", "a")
    write_run(tmp_path, NEW, entry("a"), entry("b"), entry("c"), cost=0.02)
    assert _deltas(tmp_path, capsys) == {
        "a attempt-1": "cost -50%",
        "b attempt-1": "cost +100%",
    }


@pytest.mark.parametrize(
    "other",
    [
        {"model": "opus"},
        {"model": None},
        {"provider": "codex_cli"},
        {"mode": "without-skill"},
    ],
)
def test_prev_is_a_run_of_the_same_kind(tmp_path, capsys, other):
    write_run(tmp_path, "run-2026-04-23-1400", entry(), cost=0.01)
    write_run(tmp_path, OLD, entry(), cost=0.04, **other)
    write_run(tmp_path, NEW, entry(), cost=0.02)
    assert _deltas(tmp_path, capsys) == {"t attempt-1": "cost +100%"}


def test_an_attempt_that_never_learned_its_model_is_no_other_kind(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("t", 1), entry("t", 2), cost=0.01)
    write_attempt(tmp_path, OLD, "t", 2, model=None)
    write_run(tmp_path, NEW, entry("t", 1), cost=0.02)
    assert _deltas(tmp_path, capsys) == {"t attempt-1": "cost +100%"}


def test_suite_summary(tmp_path, capsys):
    write_run(tmp_path, NEW, entry("a"), entry("b", suite="other"))
    assert show.run(tmp_path, "latest::s") == 0
    out = capsys.readouterr().out
    assert "Suite:   s\n" in out
    assert "Report:  2026-04-23-160000\n" in out
    assert _rows(out) == [["a", "attempt-1", "PASS", "—"]]


def test_a_suite_that_is_not_in_the_run_is_an_error(tmp_path, capsys):
    write_run(tmp_path, NEW, entry())
    assert show.run(tmp_path, "latest::nope") == 2
    assert "no attempts for suite 'nope'" in capsys.readouterr().err


def _issue_tags(evals: Path, capsys, provider: str, *results: str) -> list[str]:
    calls = tuple(
        {
            "name": "Bash",
            "status": "error",
            "result": result,
            "input": {"command": "x"},
        }
        for result in results
    )
    write_run(evals, NEW, entry(), provider=provider, tool_calls=calls)
    assert show.run(evals, "latest::s::t") == 0
    out = capsys.readouterr().out
    return [line.split()[2] for line in out.splitlines() if line.startswith("turn ")]


_DENIED = "This command requires approval"


def test_tool_errors_are_read_the_way_the_harness_words_them(tmp_path, capsys):
    results = (_DENIED, "exit code 1")
    assert _issue_tags(tmp_path, capsys, "claude_code", *results) == [
        "[DENIED]",
        "[ERROR]",
    ]


@pytest.mark.parametrize("provider", ["codex_cli", "harness-of-a-newer-version"])
def test_the_wording_of_another_harness_is_no_denial(tmp_path, capsys, provider):
    assert _issue_tags(tmp_path, capsys, provider, _DENIED) == ["[ERROR]"]


def test_show_errors(tmp_path, capsys):
    with pytest.raises(UsageError, match="no runs found"):
        show.run(tmp_path, "latest")
    write_run(tmp_path, NEW, entry())
    assert show.run(tmp_path, "latest", report_ts="nope") == 2
    assert "no report 'nope'" in capsys.readouterr().err
    assert show.run(tmp_path, "s::t") == 2
    assert "needs a run context" in capsys.readouterr().err
