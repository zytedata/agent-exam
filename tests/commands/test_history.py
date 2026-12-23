from __future__ import annotations

from typing import TYPE_CHECKING

from fixtures.run_dirs import assertion, entry, write_attempt, write_report, write_run

from agent_exam.artifacts import RunPaths
from agent_exam.commands import history

if TYPE_CHECKING:
    from pathlib import Path

OLD, NEW = "run-2026-04-23-1500", "run-2026-04-23-1600"


def _history(evals: Path, capsys, scope: str, **kwargs) -> tuple[str, list[list[str]]]:
    """The header line, and the cells of each run but for its age."""
    assert history.run(evals, scope, **kwargs) == 0
    header, *lines = capsys.readouterr().out.splitlines()
    rows = [
        [cell.strip() for cell in line.split("  ") if cell.strip()]
        for line in lines
        if line.startswith("run-")
    ]
    assert all(row.pop().endswith("ago") for row in rows)
    return header, rows


def _write_attempts(evals: Path, run_id: str, *costs: float, **attempt) -> None:
    """A run of `s::t` with an attempt for each of *costs*, the first failing."""
    passed, failed = assertion("judge", "x"), assertion("judge", "x", passed=False)
    entries = [entry("t", 1, "fail", failed)]
    entries += [entry("t", n, "pass", passed) for n in range(2, len(costs) + 1)]
    write_run(evals, run_id, *entries, **attempt)
    for n, cost in enumerate(costs, start=1):
        write_attempt(evals, run_id, "t", n, cost=cost, wall=cost * 1000, **attempt)


def test_a_row_covers_all_attempts_at_the_task(tmp_path, capsys):
    _write_attempts(tmp_path, OLD, 0.01, 0.01)
    _write_attempts(tmp_path, NEW, 0.05, 0.02, 0.03)
    header, rows = _history(tmp_path, capsys, "s::t")
    assert header == "History of s::t (last 2 runs)"
    assert rows == [
        [
            NEW,
            "run",
            "claude_code (haiku)",
            "2/3",
            "0/1, 1/1, 1/1",
            "$0.0300 ($0.0200–$0.0500)",
            "30.0s (20.0s–50.0s)",
            "1.0k",
            "cost +200%, wall +200%",
        ],
        [
            OLD,
            "run",
            "claude_code (haiku)",
            "1/2",
            "0/1, 1/1",
            "$0.0100",
            "10.0s",
            "1.0k",
        ],
    ]


def test_deltas_are_to_a_run_of_the_same_kind(tmp_path, capsys):
    _write_attempts(tmp_path, "run-2026-04-23-1400", 0.01)
    _write_attempts(tmp_path, "run-2026-04-23-1430", 0.09, mode="without-skill")
    _write_attempts(tmp_path, OLD, 0.05, model="opus")
    _write_attempts(tmp_path, NEW, 0.02)
    header, rows = _history(tmp_path, capsys, "s::t")
    assert "1 reality-check run (verdicts informational" in header
    assert [(row[2], row[8:]) for row in rows] == [
        ("claude_code (haiku)", ["cost +100%, wall +100%"]),
        ("claude_code (opus)", []),
        ("claude_code (haiku)", []),
        ("claude_code (haiku)", []),
    ]


def test_an_attempt_without_an_archive_still_counts(tmp_path, capsys):
    write_run(tmp_path, NEW, entry("t", 1, "error"))
    RunPaths(tmp_path, NEW).attempt_json("s", "t", 1).unlink()
    _, rows = _history(tmp_path, capsys, "s::t")
    assert rows == [[NEW, "run", "?", "0/1", "ERROR", "?", "—", "—"]]


def test_a_partial_rescore_leaves_the_other_tasks_in_the_history(tmp_path, capsys):
    write_run(tmp_path, NEW, entry("a"), entry("b", verdict="fail"))
    write_report(tmp_path, NEW, "2026-04-23-160500", entry("b"))
    _, rows = _history(tmp_path, capsys, "s::a")
    assert [row[3] for row in rows] == ["1/1"]
    _, rows = _history(tmp_path, capsys, "s")
    assert [row[2] for row in rows] == ["2/2"]


def test_suite_history(tmp_path, capsys):
    write_run(tmp_path, OLD, entry("a"), entry("b"), mode="no-mcp")
    write_run(
        tmp_path,
        NEW,
        entry("a", 1),
        entry("a", 2, "timeout"),
        entry("b", 1, "known_issue"),
        entry("c", suite="other"),
        cost=None,
    )
    write_attempt(tmp_path, NEW, "a", 1, cost=0.03, wall=5)
    header, rows = _history(tmp_path, capsys, "s")
    assert header.startswith("History of s (last 2 runs) — 1 reality-check run ")
    assert rows == [
        [NEW, "run", "1/2 +1 known", "$0.0300", "10.0s", "1.0k"],
        [OLD, "no-mcp", "2/2", "$0.0200", "10.0s", "1.0k"],
    ]


def test_limit(tmp_path, capsys):
    ids = [f"run-2026-04-23-150{n}" for n in range(3)]
    for run_id in ids:
        write_run(tmp_path, run_id, entry())
    for scope in ("s", "s::t"):
        header, rows = _history(tmp_path, capsys, scope, limit=1)
        assert "(last 1 run)" in header
        assert [row[0] for row in rows] == ids[-1:]
        _, rows = _history(tmp_path, capsys, scope, limit=1, all_runs=True)
        assert [row[0] for row in rows] == ids[::-1]


def test_nothing_to_show(tmp_path, capsys):
    assert history.run(tmp_path, "s") == 0
    assert "no runs in" in capsys.readouterr().out
    write_run(tmp_path, NEW, entry())
    # A run that was interrupted has no run.json to load.
    write_attempt(tmp_path, OLD, "nope")
    assert history.run(tmp_path, "nope") == 0
    assert "no runs covered suite 'nope' yet" in capsys.readouterr().out
    assert history.run(tmp_path, "s::nope") == 0
    assert "no runs covered s::nope yet" in capsys.readouterr().out
