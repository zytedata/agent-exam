"""`agent-exam history <scope>` — trends across runs.

Scope shapes (mirroring `show`, with the run-id stripped):
- `<suite>::<task>` — per-run row aggregating this task's attempts in each run.
- `<suite>`         — per-run row aggregating all tasks in this suite.

(`runs` covers the empty scope — every run, no suite filter.)
"""

from __future__ import annotations

from statistics import median
from typing import TYPE_CHECKING

import click

from ..run_modes import compact_mode, is_reality_check
from ._format import (
    METRICS,
    fmt_attempt_ratio,
    fmt_cost,
    fmt_ctx,
    fmt_deltas,
    fmt_iso_age,
    fmt_pass_ratio,
    fmt_spread,
    fmt_wall,
    render_table,
)
from ._loader import RunData, list_runs, load_run, parse_task_spec, previous_runs

if TYPE_CHECKING:
    from pathlib import Path


def run(
    evals_dir: Path, scope_spec: str, limit: int = 10, all_runs: bool = False
) -> int:
    suite, task = parse_task_spec(scope_spec)
    run_ids = list_runs(evals_dir)
    if not run_ids:
        click.echo(f"no runs in {evals_dir / 'runs'}.")
        return 0

    if task is not None:
        return _history_task(evals_dir, suite, task, run_ids, limit, all_runs)
    return _history_suite(evals_dir, suite, run_ids, limit, all_runs)


# --- per-task history -------------------------------------------------------


def _history_task(
    evals_dir: Path,
    suite: str,
    task: str,
    run_ids: list[str],
    limit: int,
    all_runs: bool,
) -> int:
    """One row per run: how many of the task's attempts passed, the median and
    range of their metrics, and how the medians moved since the last run to
    compare with.
    """
    rows: list[list[str]] = []
    reality_check_count = 0
    for rid in reversed(run_ids):
        try:
            data = load_run(evals_dir, rid)
        except Exception:  # noqa: S112 -- a half-written or corrupt run dir is skipped, not fatal
            continue
        entries = _entries(data, suite, task)
        if not entries:
            continue
        if is_reality_check(data.run_mode):
            reality_check_count += 1
        metrics = _metric_values(data, entries)
        deltas = ""
        previous = previous_runs(evals_dir, data, [(suite, task)]).get((suite, task))
        if previous is not None:
            deltas = fmt_deltas(
                _medians(metrics),
                _medians(_metric_values(previous, _entries(previous, suite, task))),
            )
        rows.append(
            [
                rid,
                compact_mode(data.run_mode),
                data.harness_for(suite, task) or "?",
                fmt_attempt_ratio(entries),
                ", ".join(fmt_pass_ratio(a) for a in entries),
                fmt_spread(metrics["cost_usd"], fmt_cost),
                fmt_spread(metrics["wall_time_seconds"], fmt_wall),
                fmt_spread(metrics["peak_context"], fmt_ctx),
                deltas,
                fmt_iso_age(data.run_json.get("started_at", "")),
            ]
        )
        if not all_runs and len(rows) >= limit:
            break

    if not rows:
        click.echo(f"no runs covered {suite}::{task} yet.")
        return 0

    header = f"History of {suite}::{task} (last {len(rows)} run{'s' if len(rows) != 1 else ''})"
    header = _append_reality_check_note(header, reality_check_count)
    click.echo(header)
    click.echo("")
    click.echo(
        render_table(
            rows,
            [
                "RUN",
                "MODE",
                "HARNESS",
                "ATTEMPTS",
                "ASSERTIONS",
                "COST",
                "WALL",
                "CTX",
                "Δ vs prev",
                "AGE",
            ],
        )
    )
    return 0


# --- per-suite history ------------------------------------------------------


def _history_suite(
    evals_dir: Path, suite: str, run_ids: list[str], limit: int, all_runs: bool
) -> int:
    """One row per run: aggregate across all of that run's attempts in the
    suite. Columns surface how many passed, total cost, max wall + peak
    context.
    """
    rows: list[list[str]] = []
    reality_check_count = 0
    for rid in reversed(run_ids):
        try:
            data = load_run(evals_dir, rid)
        except Exception:  # noqa: S112 -- a half-written or corrupt run dir is skipped, not fatal
            continue
        entries = _entries(data, suite)
        if not entries:
            continue
        if is_reality_check(data.run_mode):
            reality_check_count += 1
        metrics = _metric_values(data, entries)
        rows.append(
            [
                rid,
                compact_mode(data.run_mode),
                fmt_attempt_ratio(entries),
                fmt_cost(sum(metrics["cost_usd"]) if metrics["cost_usd"] else None),
                fmt_wall(max(metrics["wall_time_seconds"], default=None)),
                fmt_ctx(max(metrics["peak_context"], default=None)),
                fmt_iso_age(data.run_json.get("started_at", "")),
            ]
        )
        if not all_runs and len(rows) >= limit:
            break

    if not rows:
        click.echo(f"no runs covered suite {suite!r} yet.")
        return 0

    header = f"History of {suite} (last {len(rows)} run{'s' if len(rows) != 1 else ''})"
    header = _append_reality_check_note(header, reality_check_count)
    click.echo(header)
    click.echo("")
    click.echo(
        render_table(
            rows,
            [
                "RUN",
                "MODE",
                "ATTEMPTS (pass/total)",
                "ΣCOST",
                "MAX WALL",
                "MAX CTX",
                "AGE",
            ],
        )
    )
    return 0


# --- shared helpers ---------------------------------------------------------


def _entries(data: RunData, suite: str, task: str | None = None) -> list[dict]:
    """The run's report entries for a suite, or for one of its tasks."""
    report = data.latest_report
    return [
        a
        for a in (report.attempts if report else [])
        if a["suite"] == suite and task in (None, a["task"])
    ]


def _metric_values(data: RunData, entries: list[dict]) -> dict[str, list[float]]:
    """What the attempts of *entries* measured, for each metric; an attempt
    that did not record one is left out of it.
    """
    values: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for a in entries:
        meta = data.load_attempt_metadata(a["suite"], a["task"], a["attempt"]) or {}
        for metric, found in values.items():
            value = (meta.get("metrics") or {}).get(metric)
            if value is not None:
                found.append(value)
    return values


def _medians(values: dict[str, list[float]]) -> dict[str, float]:
    return {metric: median(found) for metric, found in values.items() if found}


def _append_reality_check_note(header: str, count: int) -> str:
    if not count:
        return header
    return (
        header
        + f" — {count} reality-check run{'s' if count != 1 else ''} "
        + "(verdicts informational, metrics not comparable)"
    )
