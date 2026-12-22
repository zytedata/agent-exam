"""Read on-disk run artifacts into typed structures.

All four inspection commands (`runs`, `show`, `history`, `diff`) read the
same files, so the parsing + scope resolution lives here. Commands stay
thin wrappers over these helpers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..artifacts import RunPaths
from ..errors import UsageError
from ..ids import chronological, list_run_ids, resolve_run_id
from ..run_modes import NORMAL

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass
class Report:
    timestamp: str  # filename stem e.g. "2026-04-23-142300"
    path: Path
    # Entries from the report file, each with the timestamp of the report it
    # is from under "report".
    attempts: list[dict]


@dataclass
class RunData:
    run_id: str
    paths: RunPaths
    run_json: dict
    reports: list[Report]  # sorted oldest first

    @property
    def run_mode(self) -> str:
        return self.run_json.get("run_mode", NORMAL)

    @property
    def provider(self) -> str:
        return self.run_json.get("config", {}).get("provider") or ""

    @property
    def shortfall(self) -> str:
        """How far a run that was cut short got; empty for one that was not."""
        cut = self.run_json.get("incomplete")
        if not cut:
            return ""
        return f"{cut['attempts_finished']} of {cut['attempts_planned']} attempts"

    @property
    def latest_report(self) -> Report | None:
        """The newest report, completed with the newest verdict of each attempt
        it did not grade: a rescore of one task says nothing of the others.
        """
        if not self.reports:
            return None
        newest: dict[tuple[str, str, int], dict] = {}
        for report in self.reports:
            for a in report.attempts:
                newest[a["suite"], a["task"], a["attempt"]] = a
        return replace(self.reports[-1], attempts=[newest[k] for k in sorted(newest)])

    def report_for(self, timestamp: str | None) -> Report | None:
        if timestamp is None:
            return self.latest_report
        for r in self.reports:
            if r.timestamp == timestamp:
                return r
        return None

    def load_attempt_metadata(
        self, suite: str, task: str, attempt_n: int
    ) -> dict | None:
        p = self.paths.attempt_json(suite, task, attempt_n)
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def harness_for(self, suite: str, task: str) -> str:
        """What ran a task here, as `harness_label` has it."""
        task_dir = self.paths.artifacts_dir / suite / task
        return harness_label(
            json.loads(path.read_text())
            for path in task_dir.glob("attempt-*/attempt.json")
        )


def harness_label(attempt_jsons: Iterable[dict]) -> str:
    """The harness and model behind some attempts, `<harness> (<model>)`; empty
    when there is no attempt.

    An attempt cut short may not have learned which model the harness chose,
    which is for the other attempts to tell then.
    """
    ran = {(a.get("provider") or "?", a.get("model") or "") for a in attempt_jsons}
    ran = {(provider, model) for provider, model in ran if model} or ran
    return ", ".join(
        f"{provider} ({model or 'default'})" for provider, model in sorted(ran)
    )


@dataclass
class Scope:
    run_id: str
    suite: str | None = None
    task: str | None = None
    attempt: int | None = None


def _read_run_json(paths: RunPaths) -> dict:
    if not paths.run_json.exists():
        raise UsageError(f"run.json missing in {paths.run_dir}")
    return json.loads(paths.run_json.read_text())


def _read_reports(paths: RunPaths) -> list[Report]:
    if not paths.reports_dir.is_dir():
        return []
    out: list[Report] = []
    for p in sorted(
        paths.reports_dir.glob("*.json"), key=lambda p: chronological(p.stem)
    ):
        data = json.loads(p.read_text())
        attempts = [{**a, "report": p.stem} for a in data.get("attempts", [])]
        out.append(Report(timestamp=p.stem, path=p, attempts=attempts))
    return out


def load_run(evals_dir: Path, run_id_spec: str) -> RunData:
    runs_dir = evals_dir / "runs"
    run_id = resolve_run_id(runs_dir, run_id_spec)
    paths = RunPaths(evals_dir, run_id)
    return RunData(
        run_id=run_id,
        paths=paths,
        run_json=_read_run_json(paths),
        reports=_read_reports(paths),
    )


def list_runs(evals_dir: Path) -> list[str]:
    return list_run_ids(evals_dir / "runs")


def previous_runs(
    evals_dir: Path, data: RunData, tasks: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], RunData]:
    """For each (suite, task), the last run before *data* to compare it with:
    one that ran the task in the same mode, on the same harness and model.

    Tasks without such a run are left out.
    """
    wanted = {key: harness for key in tasks if (harness := data.harness_for(*key))}
    found: dict[tuple[str, str], RunData] = {}
    ids = list_runs(evals_dir)
    for run_id in reversed(ids[: ids.index(data.run_id)]):
        artifacts = RunPaths(evals_dir, run_id).artifacts_dir
        here = [key for key in wanted if (artifacts / key[0] / key[1]).is_dir()]
        if not here:
            continue
        try:
            run = load_run(evals_dir, run_id)
        except Exception:  # noqa: S112 -- a half-written or corrupt run dir is skipped, not fatal
            continue
        if run.run_mode != data.run_mode:
            continue
        for key in here:
            if run.harness_for(*key) == wanted[key]:
                found[key] = run
                del wanted[key]
    return found


def parse_run_spec(spec: str) -> Scope:
    """Parse `<run-id>[::<suite>[::<task>[::attempt-N]]]`."""
    parts = spec.split("::")
    run_id = parts[0]
    suite = parts[1] if len(parts) > 1 else None
    task = parts[2] if len(parts) > 2 else None
    attempt: int | None = None
    if len(parts) > 4:
        raise UsageError(f"too many '::' segments in {spec!r}")
    if len(parts) == 4:
        m = re.match(r"^attempt-(\d+)$", parts[3])
        if not m:
            raise UsageError(f"expected 'attempt-N', got {parts[3]!r}")
        attempt = int(m.group(1))
    if suite == "" or task == "":
        raise UsageError(f"empty segment in scope {spec!r}")
    return Scope(run_id=run_id, suite=suite, task=task, attempt=attempt)


def parse_task_spec(spec: str) -> tuple[str, str | None]:
    """Parse `<suite>` or `<suite>::<task>`. Used by `history`.

    Returns `(suite, task)` where `task` is None for suite-only scopes.
    """
    parts = spec.split("::")
    if len(parts) > 2:
        raise UsageError(f"too many '::' segments in {spec!r}")
    if not parts[0]:
        raise UsageError(f"empty suite name in {spec!r}")
    if len(parts) == 1:
        return parts[0], None
    if not parts[1]:
        raise UsageError(f"empty task name in {spec!r}")
    return parts[0], parts[1]
