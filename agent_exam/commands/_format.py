"""Shared formatters for the inspection CLI.

Plain text, fixed-width columns. Stdlib only — no `rich`/`tabulate`.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from statistics import median
from typing import TYPE_CHECKING

import click

from ..report_compare import delta_marker

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visual_width(s: str) -> int:
    """Length as rendered to a terminal — excludes ANSI escape sequences."""
    return len(_ANSI_RE.sub("", s))


def fmt_cost(usd: float | None) -> str:
    if usd is None:
        return "   ?   "
    return f"${usd:.4f}"


def fmt_wall(seconds: float | None) -> str:
    if seconds is None:
        return "  —  "
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def fmt_ctx(tokens: float | None) -> str:
    if tokens is None:
        return "  —  "
    if tokens < 1000:
        return f"{tokens:.0f}"
    if tokens < 1_000_000:
        return f"{tokens / 1000:.1f}k"
    return f"{tokens / 1_000_000:.1f}M"


METRICS = {
    "cost_usd": ("cost", fmt_cost),
    "peak_context": ("ctx", fmt_ctx),
    "wall_time_seconds": ("wall", fmt_wall),
}
"""How to call and print each metric that is compared between runs."""


def fmt_deltas(new: dict, old: dict) -> str:
    """The metrics that changed notably from *old* to *new*, on one line."""
    markers = {
        label: delta_marker(new.get(metric), old.get(metric), metric)
        for metric, (label, _) in METRICS.items()
    }
    return ", ".join(f"{label} {marker}" for label, marker in markers.items() if marker)


def fmt_spread(values: list[float], fmt: Callable[[float | None], str]) -> str:
    """The median of *values*, with their range when they differ."""
    if not values:
        return fmt(None)
    low, high = fmt(min(values)), fmt(max(values))
    middle = fmt(median(values))
    return middle if low == high else f"{middle} ({low}–{high})"


def fmt_iso_age(iso: str, now: datetime | None = None) -> str:
    if not iso:
        return ""
    try:
        # Accept both "Z" and offset forms.
        ts = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return iso
    now = now or datetime.now(timezone.utc)
    delta = now - ts
    s = int(delta.total_seconds())
    if s < 60:
        return f"{s}s ago"
    if s < 3600:
        return f"{s // 60}m ago"
    if s < 86400:
        return f"{s // 3600}h ago"
    return f"{s // 86400}d ago"


def iso_duration(started: str, finished: str) -> float | None:
    if not started or not finished:
        return None
    try:
        a = datetime.fromisoformat(started.replace("Z", "+00:00"))
        b = datetime.fromisoformat(finished.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (b - a).total_seconds()


def render_table(rows: Iterable[list[str]], header: list[str]) -> str:
    """ANSI-aware table renderer. Column widths are computed from the
    visual width (no escape chars), but cells are emitted verbatim so
    colored strings (`click.style(...)`) display correctly.
    """
    rows = list(rows)
    cols = len(header)
    widths = [_visual_width(h) for h in header]
    for row in rows:
        for i in range(min(cols, len(row))):
            widths[i] = max(widths[i], _visual_width(row[i]))

    def _fmt_row(cells: list[str]) -> str:
        padded_cells = cells + [""] * (cols - len(cells))
        out = []
        for i, cell in enumerate(padded_cells[:cols]):
            out.append(cell + " " * (widths[i] - _visual_width(cell)))
        return "  ".join(out)

    lines = [_fmt_row(header)]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def fmt_pass_ratio(attempt_entry: dict) -> str:
    """Colored `<passed>/<total>` for a report attempts[] entry.

    The ratio is computed over **ungated** assertions — ones that
    actually contribute to the task's aggregate verdict. Assertions
    carrying `known_issue` (and assertions skipped via `providers:`)
    are excluded, matching the verdict logic: their individual outcomes
    don't gate pass/fail.

    A suffix counts the excluded ones, so the user knows there's more to
    look at in the detail view: `+1 xfail` for a known issue that still
    fails, `+1 xpass` for one that no longer does, `1 skipped`.

    Green when every ungated assertion passed, yellow when some did,
    red when none did. Timeout / error verdicts bypass the ratio.
    Task-level `known_issue` / `unexpected_pass` verdicts tint the
    whole ratio (yellow / cyan).
    """
    verdict = attempt_entry.get("verdict", "")
    if verdict in ("timeout", "error"):
        return click.style(verdict.upper(), fg="red")
    assertions = attempt_entry.get("assertions") or []
    evaluated = [a for a in assertions if not a.get("skipped_reason")]
    ungated = [a for a in evaluated if not a.get("known_issue")]
    known = [a for a in evaluated if a.get("known_issue")]
    xpass_n = sum(1 for a in known if a.get("pass"))
    skipped_n = len(assertions) - len(evaluated)
    total = len(ungated)
    passed = sum(1 for a in ungated if a.get("pass"))
    text = f"{passed}/{total}"
    extras = []
    if len(known) > xpass_n:
        extras.append(f"+{len(known) - xpass_n} xfail")
    if xpass_n:
        extras.append(f"+{xpass_n} xpass")
    if skipped_n:
        extras.append(f"{skipped_n} skipped")
    if extras:
        text = f"{text} {', '.join(extras)}"
    if total == 0:
        return verdict.upper() if verdict else text
    if verdict == "unexpected_pass":
        return click.style(text, fg="bright_cyan")
    if verdict == "known_issue":
        return click.style(text, fg="yellow")
    if passed == total:
        return click.style(text, fg="green")
    if passed == 0:
        return click.style(text, fg="red")
    return click.style(text, fg="yellow")


def fmt_attempt_ratio(attempt_entries: list[dict]) -> str:
    """Colored `<passed>/<total>` of whole attempts, in the colors of
    `fmt_pass_ratio`. Attempts at a task with a known issue don't gate a run,
    so they are counted apart.
    """
    verdicts = [a.get("verdict") for a in attempt_entries]
    known = sum(v in ("known_issue", "unexpected_pass") for v in verdicts)
    total = len(verdicts) - known
    if not total:
        return click.style(f"{known} known", fg="yellow")
    passed = verdicts.count("pass")
    text = f"{passed}/{total}"
    if known:
        text += f" +{known} known"
    color = {total: "green", 0: "red"}.get(passed, "yellow")
    return click.style(text, fg=color)
