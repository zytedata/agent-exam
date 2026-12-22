"""`agent-exam rescore <run-id>[::<suite>[::<task>]]` — re-grade archived attempts.

Does NOT re-run the agent. Reads archived `attempt.json` + `trajectory.json`
per attempt, reconstructs a RunResult, loads the CURRENT task YAML, and runs
the scoring pass. Writes a new `reports/<ts>.json` alongside prior reports.

An attempt that timed out or broke down stays what it is: there is no
finished work to grade.

Judge assertions consult the per-run `judge-cache.json`; the same prompt to
the same judge → cache hit, no LLM call.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import click

from ..clock import report_timestamp, utc_now_iso
from ..config import Config, load_config
from ..errors import FrameworkError, RunError, UsageError
from ..judge import JudgeCache, build_judge_call
from ..mcp import connection_check
from ..providers import get_provider
from ..report import AttemptReport, exit_code, report_to_dict, score_attempt
from ..scoring_context import ScoringContext
from ..serde import run_result_from_artifacts, write_json
from ..tasks import Task, load_task
from ..trajectory_walk import user_messages
from ._loader import RunData, load_run, parse_run_spec

if TYPE_CHECKING:
    from pathlib import Path

    from ..schemas import RunResult


def run(evals_dir: Path, scope_spec: str) -> int:
    scope = parse_run_spec(scope_spec)
    if scope.attempt is not None:
        raise UsageError(
            "rescore does not accept ::attempt-N — re-scores every attempt in scope"
        )

    cfg = load_config()
    data = load_run(evals_dir, scope.run_id)

    initial: dict[tuple[str, str, int], dict] = {}
    if data.reports:
        for a in data.reports[0].attempts:
            initial[a["suite"], a["task"], a["attempt"]] = a
    targets = _find_targets(data, initial, scope.suite, scope.task)
    if not targets:
        if scope.suite and scope.task:
            raise UsageError(
                f"no archived attempts for {scope.suite}::{scope.task} in {data.run_id}"
            )
        if scope.suite:
            raise UsageError(
                f"no archived attempts for suite {scope.suite!r} in {data.run_id}"
            )
        raise UsageError(f"no archived attempts in {data.run_id}")

    context = _build_rescore_context(cfg, data)

    started = utc_now_iso()
    reports: list[AttemptReport] = []
    for key in targets:
        report = _rescore_attempt(evals_dir, data, key, initial.get(key, {}), context)
        if report is None:
            continue
        reports.append(report)
        click.echo(
            f"{report.verdict.upper():<4} {report.suite}::{report.task} attempt-{report.attempt}"
        )
    if not reports:
        raise UsageError(f"nothing in {data.run_id} can be graded with the task files")

    finished = utc_now_iso()
    scope_dict = _scope_dict(scope.suite, scope.task)
    out_path = _unique_report_path(data, report_timestamp())
    write_json(
        out_path,
        report_to_dict(started, finished, scope=scope_dict, attempts=reports),
    )

    click.echo("")
    click.echo(f"New report: {out_path}")
    click.echo(f"Inspect:    uv run agent-exam show {data.run_id}")
    return exit_code(reports, data.run_mode)


def _rescore_attempt(
    evals_dir: Path,
    data: RunData,
    key: tuple[str, str, int],
    initial: dict,
    context: ScoringContext,
) -> AttemptReport | None:
    """Grade one archived attempt; None when the task files no longer have the
    trigger case it ran.

    *initial* is its entry in the report of the run itself. Whatever keeps the
    attempt from being graded is an error of that attempt alone.
    """
    suite, task_name, attempt_n = key
    label = f"{suite}::{task_name} attempt-{attempt_n}"
    try:
        attempt_json = data.load_attempt_metadata(*key) or {}
        verdict = _error_verdict(attempt_json, initial)
        if verdict is None:
            run_result = _archived_result(data, key, attempt_json)
            prompts = _prompts_sent(attempt_json, run_result)
            task = _load_current_task(evals_dir, suite, task_name, prompts)
            if task is None:
                click.echo(
                    f"skipped {label}: its prompt is no longer in the task file",
                    err=True,
                )
                return None
            return score_attempt(
                task,
                attempt_n,
                run_result,
                data.paths.attempt_cwd(*key),
                context=context,
                provider_name=data.provider,
            )
    except RunError:
        raise
    except Exception as exc:
        click.echo(f"scoring error {label}: {exc!r}", err=True)
        verdict = "error"
    return AttemptReport(
        suite=suite,
        task=task_name,
        attempt=attempt_n,
        verdict=verdict,
        assertions=[],
        known_issue=initial.get("known_issue"),
    )


def _error_verdict(attempt_json: dict, initial: dict) -> str | None:
    """How the attempt itself ended if it did not finish, else None.

    An attempt that left no attempt.json, or one from before it had an
    `error_verdict`, has that in its *initial* report entry.
    """
    if "error_verdict" in attempt_json:
        return attempt_json["error_verdict"]
    verdict = initial.get("verdict")
    if verdict == "error" and attempt_json:
        # Either an MCP server was missing or the scoring failed, and the
        # latter is what a rescore can make good.
        connected = connection_check(
            attempt_json.get("mcp_server_status"),
            attempt_json.get("mcp_servers_attached") or (),
        )
        return "error" if connected.status == "FAIL" else None
    return verdict if verdict in ("timeout", "error") else None


def _archived_result(
    data: RunData, key: tuple[str, str, int], attempt_json: dict
) -> RunResult:
    trajectory_path = data.paths.trajectory_json(*key)
    if not attempt_json or not trajectory_path.exists():
        raise FrameworkError(
            f"needs both attempt.json and trajectory.json in {trajectory_path.parent}"
        )
    return run_result_from_artifacts(
        attempt_json, json.loads(trajectory_path.read_text())
    )


def _prompts_sent(attempt_json: dict, run_result: RunResult) -> list[str]:
    """What the attempt may have been asked.

    Older archives only have the prompt as the harness recorded it, among the
    other messages of the user, and a harness may have expanded it.
    """
    if "prompt" in attempt_json:
        return [attempt_json["prompt"].strip()]
    return user_messages(run_result.trajectory)


def _load_current_task(
    evals_dir: Path, suite: str, task_name: str, prompts: list[str]
) -> Task | None:
    """Find the current definition of the task that was sent one of *prompts*.

    For `kind: execute` the YAML stem equals the task name. For `kind: trigger`
    each YAML expands into cases named `<stem>-<index>`. Editing its lists
    moves cases to other indices, so the case is looked up by the prompt that
    was sent, and there is None when the YAML has it no more.
    """
    tasks_dir = evals_dir / "suites" / suite / "tasks"
    direct = tasks_dir / f"{task_name}.yaml"
    if direct.exists():
        for t in load_task(direct, suite):
            if t.name == task_name:
                return t
    m = re.match(r"^(.*)-(\d+)$", task_name)
    if m:
        base = tasks_dir / f"{m.group(1)}.yaml"
        if base.exists():
            for t in load_task(base, suite):
                if t.prompt.strip() in prompts:
                    return replace(t, name=task_name)
            return None
    raise UsageError(
        f"task YAML not found for {suite}::{task_name} under {tasks_dir}. "
        "Rescore needs the current task YAML — was it renamed or removed?"
    )


def _find_targets(
    data: RunData,
    initial: dict[tuple[str, str, int], dict],
    suite: str | None,
    task: str | None,
) -> list[tuple[str, str, int]]:
    """Every (suite, task, attempt) in scope, whether it is in the *initial*
    report or on disk: a crashed attempt leaves nothing in `artifacts/`, and an
    interrupted run has no report.
    """
    found = set(initial)
    for attempt_dir in data.paths.artifacts_dir.glob("*/*/attempt-*"):
        n = attempt_dir.name.removeprefix("attempt-")
        if n.isdigit():
            task_dir = attempt_dir.parent
            found.add((task_dir.parent.name, task_dir.name, int(n)))
    return sorted(
        key for key in found if suite in (None, key[0]) and task in (None, key[1])
    )


def _build_rescore_context(cfg: Config, data: RunData) -> ScoringContext:
    """Build a ScoringContext using CURRENT config for the run's provider.

    Current judge_model wins over whatever was configured when the run
    originally ran — the point of rescore is to apply current graders /
    judging to frozen outputs.
    """
    provider = get_provider(data.provider or cfg.default_harness)
    judge_call = build_judge_call(cfg, provider)

    skills_excluded = frozenset(
        data.run_json.get("config", {}).get("skills_excluded") or []
    )
    return ScoringContext(
        provider=provider,
        judge_call=judge_call,
        judge_cache=JudgeCache(data.paths.judge_cache),
        judge_pass_on=list(cfg.judge.pass_on),
        skills_excluded=skills_excluded,
    )


def _scope_dict(suite: str | None, task: str | None) -> dict | None:
    if suite is None:
        return None
    if task is None:
        return {"suite": suite}
    return {"suite": suite, "task": task}


def _unique_report_path(data: RunData, base_ts: str) -> Path:
    """Avoid overwriting an existing report file when a rescore runs in the
    same second as the report before it. Appends `-2`, `-3`, ... on collision.
    """
    candidate = data.paths.report_file(base_ts)
    if not candidate.exists():
        return candidate
    suffix = 2
    while True:
        candidate = data.paths.report_file(f"{base_ts}-{suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1
