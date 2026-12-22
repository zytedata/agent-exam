"""Compare two reports, producing verdict / metric-delta / grader-change sections.

Used by `agent-exam diff` and reused by `show` for per-attempt delta highlighting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

#: Relative change of a metric from which on it is worth pointing out.
THRESHOLDS = {
    "cost_usd": 0.15,  # ±15%
    "peak_context": 0.20,  # ±20%
    "wall_time_seconds": 0.25,  # ±25%
}


def delta_marker(new: float | None, old: float | None, metric: str) -> str:
    """Return a short delta description, or '' if within threshold / missing.

    Example outputs:
        "" (within threshold)
        "+42%"
        "-25%"
        "new"
        "gone"
    """
    if not new or not old:
        return "new" if new else "gone" if old else ""
    delta = (new - old) / old
    if abs(delta) < THRESHOLDS[metric]:
        return ""
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta * 100:.0f}%"


@dataclass(frozen=True, order=True)
class AttemptKey:
    suite: str
    task: str
    attempt: int

    def __str__(self):
        return f"{self.suite}::{self.task} attempt-{self.attempt}"


@dataclass
class VerdictChange:
    attempt: AttemptKey
    before: str
    after: str


@dataclass
class MetricDelta:
    attempt: AttemptKey
    metric: str
    before: float | None
    after: float | None
    delta_pct: float


@dataclass
class GraderChange:
    suite: str
    task: str
    assertion_key: str
    kind: str  # "added" | "removed" | "definition-changed"
    before_config: object = None
    after_config: object = None

    @property
    def label(self) -> str:
        return f"{self.suite}::{self.task}"


@dataclass
class DiffResult:
    verdict_changes: list[VerdictChange] = field(default_factory=list)
    metric_deltas: list[MetricDelta] = field(default_factory=list)
    grader_changes: list[GraderChange] = field(default_factory=list)
    # Attempts only one of the reports has, which nothing above covers.
    only_before: list[AttemptKey] = field(default_factory=list)
    only_after: list[AttemptKey] = field(default_factory=list)


def assertion_key(type_name: str, config: object) -> str:
    """Stable, comparable identity for an assertion within a task.

    Lets `diff` decide whether two assertion entries are "the same assertion"
    across runs. When both runs have the same key, we compare config to
    decide if the *definition* changed; keys present in only one run are
    added/removed.

    Keys chosen so the disambiguating field (path, tool name, etc.) is part
    of the key:
      - file_exists / file_contains → by path
      - tool_called / tool_not_called / tool_count → by tool name
      - first_mcp_tool / mcp_tool_called / mcp_tool_not_called → by tool name
      - judge → by first 40 chars of criterion (semantic-hash if collision hurts)
      - everything else → by type alone (one instance per task)
    """
    cfg = config
    if type_name == "file_exists":
        path = cfg if isinstance(cfg, str) else (cfg or {}).get("path", "")
        return f"{type_name}:{path}"
    if type_name == "file_contains":
        path = (cfg or {}).get("path", "") if isinstance(cfg, dict) else ""
        return f"{type_name}:{path}"
    if type_name in ("tool_called", "tool_not_called", "tool_count"):
        if isinstance(cfg, str):
            name = cfg
        elif isinstance(cfg, dict):
            name = cfg.get("name", "")
        else:
            name = ""
        return f"{type_name}:{name}"
    if type_name in ("first_mcp_tool", "mcp_tool_called", "mcp_tool_not_called"):
        if isinstance(cfg, str):
            name = cfg
        elif isinstance(cfg, dict):
            name = cfg.get("tool", "")
        else:
            name = ""
        return f"{type_name}:{name}"
    if type_name == "judge":
        criterion = cfg if isinstance(cfg, str) else (cfg or {}).get("criterion", "")
        head = (criterion or "")[:40]
        return f"judge:{head}"
    if type_name == "first_skill":
        return "first_skill"
    return f"{type_name}:{json.dumps(cfg, sort_keys=True, default=str)}"


def _index_attempts(attempts: list[dict]) -> dict[AttemptKey, dict]:
    return {AttemptKey(a["suite"], a["task"], a["attempt"]): a for a in attempts}


def compare_reports(
    before_attempts: list[dict],
    after_attempts: list[dict],
    *,
    before_attempt_meta: dict[AttemptKey, dict] | None = None,
    after_attempt_meta: dict[AttemptKey, dict] | None = None,
) -> DiffResult:
    """Compare two reports' attempts[].

    `*_attempt_meta` map AttemptKey→attempt.json contents for per-attempt metric
    comparison. Missing meta means the metric section for that attempt is
    skipped (no false alarms when artifacts aren't on disk).
    """
    before = _index_attempts(before_attempts)
    after = _index_attempts(after_attempts)
    result = DiffResult(
        only_before=sorted(set(before) - set(after)),
        only_after=sorted(set(after) - set(before)),
    )

    # Verdict changes — limited to attempts present in both.
    for key in sorted(set(before) & set(after)):
        if before[key]["verdict"] != after[key]["verdict"]:
            result.verdict_changes.append(
                VerdictChange(
                    attempt=key,
                    before=before[key]["verdict"],
                    after=after[key]["verdict"],
                )
            )

    # Metric deltas — need attempt.json for both sides.
    if before_attempt_meta and after_attempt_meta:
        for key in sorted(set(before_attempt_meta) & set(after_attempt_meta)):
            b = before_attempt_meta[key].get("metrics", {})
            a = after_attempt_meta[key].get("metrics", {})
            for metric, threshold in THRESHOLDS.items():
                b_val = _metric_val(b, metric)
                a_val = _metric_val(a, metric)
                if b_val is None or a_val is None or b_val == 0:
                    continue
                pct = (a_val - b_val) / b_val
                if abs(pct) < threshold:
                    continue
                result.metric_deltas.append(
                    MetricDelta(
                        attempt=key,
                        metric=metric,
                        before=b_val,
                        after=a_val,
                        delta_pct=pct,
                    )
                )

    # Grader changes — comparison is at the (suite, task) level, not per attempt.
    # A task's assertion set is the same across its attempts within a run; the
    # per-attempt perspective would flag spurious adds/removes whenever two
    # runs used different -k values.
    result.grader_changes = _compare_grader_defs(before, after)
    return result


def _compare_grader_defs(before: dict, after: dict) -> list[GraderChange]:
    b_by_task, a_by_task = _configs_by_task(before), _configs_by_task(after)
    changes: list[GraderChange] = []
    for suite, task in sorted(set(b_by_task) & set(a_by_task)):
        b, a = b_by_task[suite, task], a_by_task[suite, task]
        for key in dict.fromkeys([*a, *b]):
            # Several assertions may share a key, e.g. two patterns looked for
            # in one file. Those that are in both reports cancel out, and what
            # is left is paired up in order.
            removed, added = list(b.get(key, [])), list(a.get(key, []))
            for config in b.get(key, []):
                if config in added:
                    added.remove(config)
                    removed.remove(config)
            changes.extend(
                GraderChange(suite, task, key, "definition-changed", old, new)
                for old, new in zip(removed, added, strict=False)
            )
            changes.extend(
                GraderChange(suite, task, key, "added", after_config=config)
                for config in added[len(removed) :]
            )
            changes.extend(
                GraderChange(suite, task, key, "removed", before_config=config)
                for config in removed[len(added) :]
            )
    return changes


def _configs_by_task(attempts: dict) -> dict[tuple[str, str], dict[str, list]]:
    """The configs of each task's assertions, by `assertion_key`."""
    out: dict[tuple[str, str], dict[str, list]] = {}
    for key, attempt in attempts.items():
        # All attempts share their assertions, but those of one that timed out
        # or broke down were never evaluated and are not in the report.
        if (key.suite, key.task) in out or attempt["verdict"] in ("timeout", "error"):
            continue
        configs = out[key.suite, key.task] = {}
        for a in attempt.get("assertions", []):
            configs.setdefault(assertion_key(a["type"], a["config"]), []).append(
                a["config"]
            )
    return out


def _metric_val(metrics: dict, metric: str) -> float | None:
    if metric == "cost_usd":
        return metrics.get("cost_usd")
    if metric == "peak_context":
        return metrics.get("peak_context")
    if metric == "wall_time_seconds":
        return metrics.get("wall_time_seconds")
    return None


__all__ = [
    "THRESHOLDS",
    "AttemptKey",
    "DiffResult",
    "GraderChange",
    "MetricDelta",
    "VerdictChange",
    "assertion_key",
    "compare_reports",
    "delta_marker",
]
