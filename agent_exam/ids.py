from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .errors import UsageError

if TYPE_CHECKING:
    from pathlib import Path


def new_run_id(runs_dir: Path, now: datetime | None = None) -> str:
    """Generate a run id like `run-YYYY-MM-DD-HHMM`, adding `-2`, `-3`, ... on collision.

    Uses UTC so that daylight-saving transitions can't cause a later run to
    sort before an earlier one.
    """
    now = now or datetime.now(timezone.utc)
    base = now.strftime("run-%Y-%m-%d-%H%M")
    candidate = base
    suffix = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def chronological(name: str) -> tuple[str, int]:
    """Sort key for run ids and report names: the timestamp, then the `-2`,
    `-3`, ... told apart by number, so that `-10` comes after `-9`.
    """
    match = re.fullmatch(r"(.*\d{4}-\d{2}-\d{2}-\d+)-(\d+)", name)
    return (match[1], int(match[2])) if match else (name, 1)


def list_run_ids(runs_dir: Path) -> list[str]:
    """Every run directory, oldest first."""
    if not runs_dir.is_dir():
        return []
    ids = [
        p.name for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("run-")
    ]
    return sorted(ids, key=chronological)


def resolve_run_id(runs_dir: Path, spec: str) -> str:
    """Resolve `latest`, `prev`, or an explicit run id against runs_dir.

    The aliases pass over a run without a run.json, of which there is nothing
    to show.
    """
    ids = list_run_ids(runs_dir)
    if spec in ("latest", "prev"):
        recorded = [i for i in ids if (runs_dir / i / "run.json").exists()]
        if not recorded:
            raise UsageError(
                f"no runs found in {runs_dir}. Try 'uv run agent-exam <suite>' first."
            )
        if spec == "latest":
            return recorded[-1]
        if len(recorded) < 2:
            raise UsageError("no previous run (need at least 2 runs in evals/runs/).")
        return recorded[-2]
    if spec in ids:
        return spec
    if not ids:
        raise UsageError(f"run {spec!r} not found; no runs exist yet.")
    recent = ", ".join(ids[-5:])
    raise UsageError(f"run {spec!r} not found in {runs_dir}. Recent: {recent}")
