from __future__ import annotations

from fixtures.run_dirs import entry, write_attempt, write_report, write_run

from agent_exam.artifacts import RunPaths
from agent_exam.commands import runs


def test_runs(tmp_path, capsys):
    assert runs.run(tmp_path) == 0
    assert "no runs found" in capsys.readouterr().out

    ids = [f"run-2026-04-23-150{n}" for n in range(4)]
    write_run(tmp_path, ids[0], entry())
    for path in RunPaths(tmp_path, ids[0]).reports_dir.iterdir():
        path.unlink()
    write_attempt(tmp_path, ids[1])
    write_run(tmp_path, ids[2], entry(verdict="error"), cost=None)
    RunPaths(tmp_path, ids[2]).attempt_json("s", "t", 1).unlink()
    # A rescore of one task leaves the verdicts of the others as they were.
    write_run(
        tmp_path,
        ids[3],
        entry("a", verdict="fail"),
        entry("b", verdict="fail"),
        entry("c", verdict="timeout"),
        entry("d", verdict="unexpected_pass"),
    )
    write_report(tmp_path, ids[3], "2026-04-23-160000", entry("b"))

    def rows(**kwargs):
        assert runs.run(tmp_path, **kwargs) == 0
        lines = capsys.readouterr().out.splitlines()[1:]
        return [[c.strip() for c in line.split("  ") if c.strip()] for line in lines]

    listed = rows()
    assert [row[0] for row in listed] == ids[::-1]
    assert listed[0][2:] == ["run", "1/1/1/1", "$0.0400", "30.0s"]
    assert listed[1][2:] == ["run", "0/0/0/1", "?", "30.0s"]
    assert listed[2][-1].startswith("(unreadable: run.json missing")
    assert listed[3][2:] == ["run", "0/0/0/0", "?", "30.0s"]
    assert rows(limit=1) == listed[:1]


def test_a_run_that_was_cut_short_says_so(tmp_path, capsys):
    cut = {"reason": "interrupted", "attempts_planned": 3, "attempts_finished": 1}
    write_run(tmp_path, "run-2026-04-23-1500", entry(), incomplete=cut)
    assert runs.run(tmp_path) == 0
    assert "30.0s (cut short: 1 of 3 attempts)" in capsys.readouterr().out
