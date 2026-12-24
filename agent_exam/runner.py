from __future__ import annotations

import contextlib
import os
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import click

from . import run_modes
from ._validate import reject_unknown_keys
from .artifacts import RunPaths
from .clock import report_timestamp, utc_now_iso
from .errors import RateLimitExhausted, UsageError
from .hooks import call_pre_run_hook
from .ids import new_run_id
from .judge import JudgeCache, build_judge_call
from .mcp import preflight as mcp_preflight
from .mcp import tool_inventory
from .pool import (
    AttemptOutcome,
    PoolPlan,
    forget_mcp_staging,
    run_plan,
    shares_cwd,
)
from .providers import get_provider
from .providers.skill_staging import discover_skills
from .report import AttemptReport, exit_code, report_to_dict, score_attempt
from .schemas import CheckResult
from .scoring_context import ScoringContext
from .serde import write_json
from .tasks import (
    SuiteConfig,
    Task,
    expand_specs,
    load_specs,
    load_suite_config,
    select_by_tags,
)
from .validation import (
    check_trigger_tools,
    skills_named,
    trigger_servers,
    validate_suite,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .config import Config
    from .providers.base import Provider


@dataclass
class RunRequest:
    specs: list[tuple[str, str | None]]
    provider: str
    model: str
    k: int
    n_parallel: int
    without_skill: bool
    # Reality-check with *every* skill dropped, not just the suite's
    # evaluated ones — the harness runs as a plain agent.
    no_skills: bool = False
    # Reality-check with the skills in place but no MCP server attached —
    # the counterfactual that shows how much of the work the servers do.
    no_mcp: bool = False
    # Drop `kind: trigger` tasks from the plan. Implied by the skill-
    # withholding modes (no skill loaded → nothing to fire); settable on its
    # own so the with-skill half of the comparison covers the same tasks.
    no_triggers: bool = False
    # Tag selection. `tags` (--tag) lifts a tag's default exclusion,
    # `exclude_tags` (--exclude-tag) drops the tasks wearing one, and
    # `all_tags` lifts every default exclusion at once.
    tags: list[str] = field(default_factory=list)
    exclude_tags: list[str] = field(default_factory=list)
    all_tags: bool = False
    # When False the ephemeral run-tmp root is left on disk so tests can
    # inspect the runtime filesystem state (e.g. where skills were staged).
    cleanup_tmp_root: bool = True

    def __post_init__(self) -> None:
        if self.without_skill and self.no_skills:
            raise UsageError(
                "--without-skill and --no-skills are mutually exclusive; "
                "--no-skills already drops every skill"
            )
        if self.no_mcp and self.skills_withheld:
            raise UsageError(
                "--no-mcp is mutually exclusive with --without-skill and "
                "--no-skills; a run that withholds both cannot say which of "
                "the two the difference is down to"
            )

    @property
    def skills_withheld(self) -> bool:
        """True when skills are (partly or wholly) withheld from the harness."""
        return self.without_skill or self.no_skills

    @property
    def drops_triggers(self) -> bool:
        """True when trigger tasks are left out, either because the user asked
        (--no-triggers) or because with the skills withheld there is nothing
        for a trigger case to fire."""
        return self.no_triggers or self.skills_withheld

    @property
    def run_mode(self) -> str:
        if self.no_skills:
            return run_modes.NO_SKILLS
        if self.without_skill:
            return run_modes.WITHOUT_SKILL
        return run_modes.NO_MCP if self.no_mcp else run_modes.NORMAL


_HEARTBEAT_INTERVAL = 15.0


def _heartbeat_interval() -> float | None:
    """Seconds between heartbeat lines; None disables (env override, <=0 = off)."""
    env_value = os.environ.get("AGENT_EXAM_HEARTBEAT_INTERVAL")
    if env_value is None:
        return _HEARTBEAT_INTERVAL
    try:
        val = float(env_value)
    except ValueError:
        return _HEARTBEAT_INTERVAL
    return val if val > 0 else None


def _heartbeat_enabled() -> bool:
    """On for interactive terminals; AGENT_EXAM_HEARTBEAT forces on/off.

    Off by default when stdout isn't a TTY so piped/CI output and test
    snapshots don't get periodic progress lines interleaved in.
    """
    force = os.environ.get("AGENT_EXAM_HEARTBEAT")
    if force is not None:
        return force.strip().lower() in ("1", "true", "yes", "on")
    return sys.stdout.isatty()


class _Heartbeat:
    """Periodically reprints in-flight attempts with elapsed time.

    Fills the dead air between an attempt's `started` line and its `scoring`/verdict lines so a
    long attempt reads as "still working (142s)" rather than looking stuck. Runs in a daemon
    thread; the main thread reports lifecycle via `attempt_started`/`attempt_scoring`/
    `attempt_finished`, all cheap and lock-guarded.

    An attempt stays in flight from dispatch through the end of scoring, so slow judge calls are
    covered too. Running vs queued is derived, not measured. `attempt_started` fires at *submit*
    time, so len(in_flight) counts submitted attempts, not executing ones. Since
    ProcessPoolExecutor dispatches futures FIFO and keeps ~n_parallel workers saturated,
    `running = min(n_parallel, active)` and the remainder is queued. The oldest active attempt
    (started first, not yet done) is necessarily one of the running ones.
    """

    def __init__(
        self, total: int, n_parallel: int, interval: float | None, enabled: bool
    ) -> None:
        self._total = total
        self._n_parallel = max(1, n_parallel)
        self._interval = interval
        self._enabled = enabled and interval is not None
        self._lock = threading.Lock()
        # key -> [start_monotonic, phase]  (phase: "running" | "scoring")
        self._in_flight: dict[tuple[str, str, int], list] = {}
        self._done = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._enabled:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def attempt_started(self, key: tuple[str, str, int]) -> None:
        with self._lock:
            self._in_flight[key] = [time.monotonic(), "running"]

    def attempt_scoring(self, key: tuple[str, str, int]) -> None:
        with self._lock:
            entry = self._in_flight.get(key)
            if entry is not None:
                entry[1] = "scoring"

    def attempt_finished(self, key: tuple[str, str, int]) -> None:
        with self._lock:
            self._in_flight.pop(key, None)
            self._done += 1

    def _run(self) -> None:
        assert self._interval is not None
        while not self._stop.wait(self._interval):
            self._emit()

    def _emit(self) -> None:
        now = time.monotonic()
        with self._lock:
            if not self._in_flight:
                return
            # "active" = executing or queued (not yet handed to scoring).
            active = [
                (key, start)
                for key, (start, phase) in self._in_flight.items()
                if phase == "running"
            ]
            scoring = sum(
                1 for _, phase in self._in_flight.values() if phase == "scoring"
            )
            done = self._done
        n_active = len(active)
        running = min(self._n_parallel, n_active)
        queued = n_active - running

        segments: list[str] = []
        oldest_desc = ""
        if active:
            oldest_key, oldest_start = min(active, key=lambda ks: ks[1])
            suite, task, attempt = oldest_key
            oldest_desc = (
                f"oldest {suite}::{task} attempt-{attempt} ({now - oldest_start:.0f}s)"
            )

        if n_active == 1 and queued == 0 and scoring == 0:
            # Single attempt (the common one-long-task case): name it inline.
            suite, task, attempt = active[0][0]
            body = (
                f"{suite}::{task} attempt-{attempt} running ({now - active[0][1]:.0f}s)"
            )
        else:
            if running:
                segments.append(f"{running} running")
            if queued:
                segments.append(f"{queued} queued")
            if scoring:
                segments.append(f"{scoring} scoring")
            lead = " · ".join(segments)
            body = f"{lead} · {oldest_desc}" if oldest_desc else lead

        # Single write (nl in the message) so the line is atomic against
        # main-thread output as much as possible without a shared lock.
        click.echo(
            click.style("running", fg="cyan")
            + f"  {body} · {done}/{self._total} done\n",
            nl=False,
        )


def _specs_str(specs: list[tuple[str, str | None]]) -> str:
    return ", ".join(f"{s}::{t}" if t else s for s, t in specs)


@dataclass
class _Selection:
    """What the specs and the flags of a run come down to."""

    tasks: list[Task]
    # The requested specs with every wildcard replaced by the suites it matches.
    specs: list[tuple[str, str | None]]
    suites: dict[str, SuiteConfig]
    tags_excluded: dict[str, int]


def _select_tasks(cfg: Config, req: RunRequest) -> _Selection:
    concrete = expand_specs(cfg.evals_dir, req.specs)
    tasks = load_specs(cfg.evals_dir, concrete)
    if not tasks:
        raise UsageError(f"no tasks matched: {_specs_str(req.specs)}")
    suites = {s: load_suite_config(cfg.evals_dir, s) for s, _ in concrete}

    for names, label in ((req.tags, "--tag"), (req.exclude_tags, "--exclude-tag")):
        reject_unknown_keys(names, cfg.tags, label=label, noun="tag")
    tasks, tags_excluded = select_by_tags(
        tasks,
        req.specs,
        default_excluded=[n for n, t in cfg.tags.items() if t.exclude_by_default],
        suite_tags={s: sc.tags for s, sc in suites.items()},
        include=req.tags,
        exclude=req.exclude_tags,
        all_tags=req.all_tags,
    )
    if not tasks:
        raise UsageError(
            f"every task in {_specs_str(req.specs)} is excluded by tag "
            f"({_tags_excluded_str(tags_excluded)}); pass --tag <tag> or "
            f"--all-tags to include them"
        )

    if req.drops_triggers:
        tasks = [t for t in tasks if t.kind != "trigger"]
        if not tasks:
            reason = (
                "to reality-check"
                if req.skills_withheld
                else "left after --no-triggers"
            )
            raise UsageError(
                f"no kind: execute tasks found in {_specs_str(req.specs)!r} {reason}"
            )
    return _Selection(tasks, concrete, suites, tags_excluded)


def _validate_suites(
    cfg: Config, req: RunRequest, specs: list[tuple[str, str | None]]
) -> None:
    """Fail fast on structural problems (unknown assertion types, missing
    fixtures) before spending tokens. Parse errors already surfaced as the
    tasks were loaded; this adds the fixture check and is the same call doctor
    makes."""
    fails = [
        c
        for suite, task_filter in specs
        for c in validate_suite(cfg, suite, task_filter=task_filter)
        if c.status == "FAIL"
    ]
    if fails:
        raise UsageError(
            f"specs {_specs_str(req.specs)!r} failed validation:\n  "
            + "\n  ".join(f"{c.name}: {c.hint}" for c in fails)
        )


def _detach_mcp_servers(
    cfg: Config, req: RunRequest, tasks: list[Task]
) -> tuple[Config, list[Task]]:
    """The config and tasks of a ``--no-mcp`` run."""
    if not cfg.mcp_servers:
        raise UsageError(
            "--no-mcp: no mcp_servers are declared in evals/config.yaml, "
            "so the run would be identical to a normal one"
        )
    # Detaching every server is the same thing as declaring none, so
    # staging, the preflight checks and the reports all follow without
    # a second code path. Task selections are already validated.
    cfg = cfg.model_copy(update={"mcp_servers": {}})
    # A tool trigger grades on MCP calls, which cannot happen with no
    # server attached: the positives fail and the negatives pass on an
    # empty trajectory. Skill triggers stay — routing does not need the
    # tools it routes to. What the survivors select is cleared along with
    # the definitions, since a selection naming a server no longer in
    # config.yaml is a load-time error everywhere else.
    tasks = [replace(t, mcp_servers=[]) for t in tasks if not t.target_tool]
    if not tasks:
        raise UsageError(
            f"every task in {_specs_str(req.specs)} targets an MCP tool, so there "
            f"is nothing left to run under --no-mcp"
        )
    return cfg, tasks


def _resolve_model(cfg: Config, req: RunRequest) -> str:
    provider_cfg = cfg.provider(req.provider)
    return provider_cfg.resolve_model(req.model or provider_cfg.default_model or "")


def _resolve_skills_dirs(
    cfg: Config, req: RunRequest, selection: _Selection, *, has_servers: bool
) -> Config:
    """*cfg* with the skills directories this run stages from, which the
    pre-run hook may have built just now. A project needs skills or MCP servers,
    and either is enough."""
    hook_result = call_pre_run_hook(cfg, req.provider)
    if (
        hook_result is not None
        and not cfg._skills_dirs_locked
        and hook_result.skills_dirs is not None
    ):
        cfg = cfg.model_copy(update={"skills_dirs": hook_result.skills_dirs})

    if cfg.skills_dirs is None:
        how = (
            "put your skills in a `skills/` directory at the project root, or set "
            "skills_dirs in evals/config.yaml or evals/config.local.yaml, or "
            "return it from your pre_run_hook"
        )
        if not has_servers:
            raise UsageError(
                f"there is nothing to evaluate; {how}, or declare your MCP server "
                f"under mcp_servers in evals/config.yaml"
            )
        if named := skills_named(selection.tasks, selection.suites.values()):
            raise UsageError(
                f"{_specs_str(req.specs)} is about {', '.join(named)}, but there "
                f"are no skills; {how}"
            )
        cfg = cfg.model_copy(update={"skills_dirs": []})
    missing = [str(d) for d in cfg.skills_dirs if not d.is_dir()]
    if missing:
        raise UsageError(f"skills_dirs: no such directory: {', '.join(missing)}")
    return cfg


def _skills_to_exclude(
    cfg: Config, req: RunRequest, suites: dict[str, SuiteConfig]
) -> frozenset[str]:
    """The skills a reality check withholds from the bundle handed to the
    harness: every one for ``--no-skills``, those the suites evaluate for
    ``--without-skill``."""
    if not req.skills_withheld:
        return frozenset()
    available = frozenset(name for name, _ in discover_skills(cfg.skills_dirs))
    if req.no_skills:
        # "Load nothing" is expressed as "exclude everything": staging then
        # copies no skill dir at all, and `skill_invoked` assertions treat
        # every skill as absent-by-design rather than as a failure.
        if not available:
            raise UsageError(
                "--no-skills: there are no skills under skills_dirs, so the run "
                "would be identical to a normal one"
            )
        return available
    excluded: set[str] = set()
    for suite, suite_config in suites.items():
        evaluated = suite_config.evaluated_skills or [suite]
        if available.isdisjoint(evaluated):
            raise UsageError(
                f"--without-skill: suite {suite!r} evaluates "
                f"{', '.join(evaluated)}, which skills_dirs does not have, so "
                f"there is nothing to withhold; name the skills it is about "
                f"under evaluated_skills in its suite.yml"
            )
        excluded.update(evaluated)
    return frozenset(excluded)


def _check_environment(cfg: Config, provider: Provider, tasks: list[Task]) -> None:
    """Warn about what could spoil the results on this machine, and refuse a
    run whose MCP servers are not usable."""
    # Provider-specific pre-run warnings (e.g. Copilot CLI warns of personal
    # skills that could leak in). Generic runner stays provider-agnostic —
    # each provider owns its own check set.
    for warning in provider.pre_run_warnings(cfg):
        _emit_warning(warning)

    # MCP servers whose command or credentials can't be resolved would only
    # surface as the agent silently missing its tools, so refuse the run.
    # Only the servers the planned tasks attach are checked, so a run that
    # leaves a credentialed server out doesn't need its credential.
    checks = mcp_preflight(cfg, provider, tasks)
    fails = [c for c in checks if c.status == "FAIL"]
    if fails:
        raise UsageError(
            "mcp_servers are not usable:\n  "
            + "\n  ".join(f"{c.name}: {c.hint}" for c in fails)
        )
    for warning in checks:
        if warning.status == "WARN":
            _emit_warning(warning)

    # The tools the trigger tasks target have to exist on the servers they
    # attach, or every positive case fails as a routing miss. Each server is
    # asked for its tools; one that cannot be asked leaves its targets
    # unchecked, with a warning, rather than standing in the way of the run.
    _check_trigger_tools(cfg, tasks)


@contextlib.contextmanager
def _run_tmp_root(*, cleanup: bool) -> Iterator[Path]:
    """The ephemeral /tmp root attempt cwds live under — the path Claude sees
    in its system prompt contains no "evals/runs/..." markers.

    The prefix is intentionally the stdlib default (`tmp`) — any
    eval-identifying string here (e.g. `agent-exam-run-`) would leak
    into Claude's system prompt via the cwd path.
    """
    path = Path(tempfile.mkdtemp())
    try:
        yield path
    finally:
        forget_mcp_staging(path)
        if cleanup:
            shutil.rmtree(path, ignore_errors=True)


class _Progress:
    """Tells the user how the attempts of a run go, and keeps their grades."""

    def __init__(self, plan: PoolPlan) -> None:
        self.attempts_planned = plan.attempts_per_task * len(plan.tasks)
        self.reports: list[AttemptReport] = []
        self._starts: dict[tuple[str, str, int], float] = {}
        self._scoring_since = 0.0
        self._heartbeat = _Heartbeat(
            total=self.attempts_planned,
            n_parallel=plan.n_parallel,
            interval=_heartbeat_interval(),
            enabled=_heartbeat_enabled(),
        )

    def __enter__(self) -> None:
        self._heartbeat.start()

    def __exit__(self, *exc_info: object) -> None:
        self._heartbeat.stop()

    @property
    def started(self) -> bool:
        return bool(self._starts)

    def attempt_started(self, task: Task, attempt_n: int) -> None:
        key = (task.suite, task.name, attempt_n)
        self._starts[key] = time.monotonic()
        self._heartbeat.attempt_started(key)
        click.echo(
            click.style("started", fg="blue")
            + f"  {task.suite}::{task.name} attempt-{attempt_n}"
        )

    def attempt_scoring(self, outcome: AttemptOutcome) -> None:
        """Scoring can be slow when judge assertions dispatch LLM calls. Emit
        a line so the user sees the phase change rather than wondering if the
        attempt hung."""
        self._heartbeat.attempt_scoring(
            (outcome.suite, outcome.task_name, outcome.attempt_n)
        )
        click.echo(
            click.style("scoring", fg="blue")
            + f"  {outcome.suite}::{outcome.task_name} attempt-{outcome.attempt_n}"
        )
        self._scoring_since = time.monotonic()

    def attempt_finished(self, report: AttemptReport) -> None:
        self.reports.append(report)
        key = (report.suite, report.task, report.attempt)
        self._heartbeat.attempt_finished(key)
        now = time.monotonic()
        _emit_progress(report, now - self._starts[key], now - self._scoring_since)


def _run_attempts(
    outcomes: Iterator[AttemptOutcome],
    tasks: list[Task],
    cfg: Config,
    context: ScoringContext,
    progress: _Progress,
) -> None:
    """Score the attempts as they finish."""
    session_checked = False
    for outcome in outcomes:
        if not session_checked and outcome.run_result is not None:
            # Provider-specific checks on what the first finished
            # attempt reveals about the skills under test, so a run
            # that can only score misses says so while there is still
            # time to abandon it. Generic runner stays
            # provider-agnostic and just prints what comes back.
            session_checked = True
            for warning in context.provider.session_checks(
                outcome.run_result, cfg, skills_excluded=context.skills_excluded
            ):
                if warning.status != "OK":
                    _emit_warning(warning)
        progress.attempt_scoring(outcome)
        progress.attempt_finished(_score_outcome(outcome, tasks, context))


def _score_outcome(
    outcome: AttemptOutcome, tasks: list[Task], context: ScoringContext
) -> AttemptReport:
    task = _lookup_task(tasks, outcome.suite, outcome.task_name)
    try:
        return score_attempt(
            task,
            outcome.attempt_n,
            outcome.run_result,
            outcome.attempt_cwd,
            error_verdict=outcome.error_verdict,
            context=context,
            provider_name=context.provider.name,
        )
    except RateLimitExhausted:
        raise
    except Exception as exc:
        # One attempt failing to score (judge timeout, judge
        # process crash) marks that attempt as an error; the rest
        # of the run still scores and lands in run.json.
        click.echo(f"scoring error: {exc!r}", err=True)
        return score_attempt(
            task,
            outcome.attempt_n,
            run_result=None,
            attempt_cwd=outcome.attempt_cwd,
            error_verdict="error",
        )


def _stop_reason(exc: BaseException) -> str:
    if isinstance(exc, KeyboardInterrupt):
        return "interrupted"
    if isinstance(exc, SystemExit):
        return "terminated"
    return str(exc) or repr(exc)


def run(cfg: Config, req: RunRequest) -> int:
    selection = _select_tasks(cfg, req)
    tasks = selection.tasks
    _validate_suites(cfg, req, selection.specs)
    # Captured before --no-mcp wipes the definitions, so the run
    # record says which servers it withheld.
    mcp_servers_declared = sorted(cfg.mcp_servers)
    if req.no_mcp:
        cfg, tasks = _detach_mcp_servers(cfg, req, tasks)

    provider = get_provider(req.provider)
    model = _resolve_model(cfg, req)
    cfg = _resolve_skills_dirs(
        cfg, req, selection, has_servers=bool(mcp_servers_declared)
    )
    skills_to_exclude = _skills_to_exclude(cfg, req, selection.suites)
    _emit_banner(req, skills_to_exclude)
    _check_environment(cfg, provider, tasks)

    plan = PoolPlan(
        tasks=tasks,
        attempts_per_task=req.k,
        n_parallel=max(1, req.n_parallel),
        # Send one attempt of every task ahead of the rest when all of them
        # share a cwd, so that the others hit the prompt cache it populated.
        # Other plan shapes don't benefit — the cwd path is embedded in the
        # system prompt, so different cwds get different cache prefixes
        # regardless.
        serial_within_task=all(shares_cwd(t) for t in tasks),
    )
    judge_call = build_judge_call(cfg, provider)
    run_started = utc_now_iso()
    # Last of all, so that `latest` is not a run that could not start.
    paths = RunPaths(cfg.evals_dir, new_run_id(cfg.evals_dir / "runs"))
    paths.run_dir.mkdir(parents=True)
    paths.reports_dir.mkdir()
    _emit_run_header(paths.run_id, req, plan, model, selection)

    context = ScoringContext(
        provider=provider,
        judge_call=judge_call,
        judge_cache=JudgeCache(paths.judge_cache),
        judge_pass_on=list(cfg.judge.pass_on),
        skills_excluded=skills_to_exclude,
    )
    progress = _Progress(plan)
    stopped_by: BaseException | None = None
    with _run_tmp_root(cleanup=req.cleanup_tmp_root) as run_tmp_root:
        outcomes = run_plan(
            cfg,
            plan,
            run_tmp_root,
            req.provider,
            model,
            paths,
            on_attempt_start=progress.attempt_started,
            skills_to_exclude=skills_to_exclude,
        )
        try:
            # Closing the outcomes is what stops the attempts still going.
            with progress, contextlib.closing(outcomes):
                _run_attempts(outcomes, tasks, cfg, context, progress)
        except BaseException as exc:
            stopped_by = exc
            raise
        finally:
            if progress.started:
                run_config = {
                    "k": plan.attempts_per_task,
                    "models": [model],
                    "n_parallel": plan.n_parallel,
                    "without_skill": req.without_skill,
                    "no_skills": req.no_skills,
                    "no_mcp": req.no_mcp,
                    "mcp_servers": mcp_servers_declared,
                    "no_triggers": req.drops_triggers,
                    "skills_excluded": sorted(skills_to_exclude),
                    "tags": sorted(req.tags),
                    "exclude_tags": sorted(req.exclude_tags),
                    "all_tags": req.all_tags,
                    "tasks_excluded_by_tag": dict(
                        sorted(selection.tags_excluded.items())
                    ),
                    "specs_requested": [_specs_str([spec]) for spec in req.specs],
                    "provider": req.provider,
                    "tmp_root": str(run_tmp_root),
                }
                _write_results(
                    paths, req, run_started, run_config, progress, stopped_by
                )
                _print_summary(paths, progress, stopped_by)
            else:
                shutil.rmtree(paths.run_dir)
    return exit_code(progress.reports, req.run_mode)


def _write_results(
    paths: RunPaths,
    req: RunRequest,
    run_started: str,
    run_config: dict,
    progress: _Progress,
    stopped_by: BaseException | None,
) -> None:
    run_finished = utc_now_iso()
    write_json(
        paths.report_file(report_timestamp()),
        report_to_dict(
            run_started,
            run_finished,
            scope=None,
            attempts=sorted(
                progress.reports, key=lambda a: (a.suite, a.task, a.attempt)
            ),
        ),
    )
    write_json(
        paths.run_json,
        {
            "schema_version": 1,
            "run_id": paths.run_id,
            "run_mode": req.run_mode,
            "started_at": run_started,
            "finished_at": run_finished,
            "incomplete": None
            if stopped_by is None
            else {
                "reason": _stop_reason(stopped_by),
                "attempts_planned": progress.attempts_planned,
                "attempts_finished": len(progress.reports),
            },
            "config": run_config,
        },
    )


def _lookup_task(tasks: list[Task], suite: str, name: str) -> Task:
    for t in tasks:
        if t.suite == suite and t.name == name:
            return t
    raise KeyError(f"task {suite}::{name} not found in plan")


def _check_trigger_tools(cfg: Config, tasks: list[Task]) -> None:
    inventory = tool_inventory(cfg, trigger_servers(cfg, tasks))
    for name, error in sorted(inventory.errors.items()):
        _emit_warning(
            CheckResult(
                name="mcp tool listing",
                status="WARN",
                hint=f"{name}: {error}; the trigger tools it may serve were not checked",
            )
        )
    checks = [
        check
        for suite in sorted({t.suite for t in tasks})
        for check in check_trigger_tools(
            suite, cfg, [t for t in tasks if t.suite == suite], inventory
        )
    ]
    for check in checks:
        if check.status == "WARN":
            _emit_warning(check)
    fails = [check for check in checks if check.status == "FAIL"]
    if fails:
        raise UsageError(
            "trigger tools the attached mcp_servers do not serve:\n  "
            + "\n  ".join(f"{c.name}: {c.hint}" for c in fails)
        )


def _emit_warning(check: CheckResult) -> None:
    """Print a provider-returned CheckResult as a yellow stderr line."""
    line = f"[{check.status}] {check.name}"
    if check.hint:
        line += f": {check.hint}"
    click.echo(click.style(line, fg="yellow"), err=True)


def _emit_banner(req: RunRequest, skills_to_exclude: frozenset[str]) -> None:
    lines = run_modes.banner_lines(req.run_mode, sorted(skills_to_exclude))
    if not lines and req.no_triggers:
        lines = ["Trigger tasks skipped (--no-triggers)"]
    for line in lines:
        click.echo(line)
    if lines:
        click.echo("")


def _tags_excluded_str(counts: dict[str, int]) -> str:
    return ", ".join(f"{tag} ({n})" for tag, n in sorted(counts.items()))


def _emit_run_header(
    run_id: str, req: RunRequest, plan: PoolPlan, model: str, selection: _Selection
) -> None:
    concrete, tags_excluded = selection.specs, selection.tags_excluded
    total_attempts = plan.attempts_per_task * len(plan.tasks)
    task_count = len(plan.tasks)
    task_word = "task" if task_count == 1 else "tasks"
    parallelism = min(plan.n_parallel, total_attempts)
    click.echo(f"Run:      {run_id}")
    specs_str = _specs_str(req.specs)
    if req.specs != concrete:
        specs_str = f"{specs_str} → {_specs_str(concrete)}"
    label = "Suite" if len(concrete) == 1 else "Specs"
    click.echo(
        f"{label}:    {specs_str} "
        f"({task_count} {task_word} × k={plan.attempts_per_task} "
        f"= {total_attempts} attempts)"
    )
    if tags_excluded:
        total = sum(tags_excluded.values())
        click.echo(
            f"Skipped:  {total} task(s) by tag: {_tags_excluded_str(tags_excluded)}"
        )
    click.echo(f"Provider: {req.provider} ({model or 'default'})")
    click.echo(f"Parallel: up to {parallelism}")
    click.echo("")


def _emit_progress(
    report: AttemptReport, elapsed: float, scoring_elapsed: float
) -> None:
    verdict = report.verdict.upper()
    # KNOWN_ISSUE     = yellow       (still failing, acknowledged).
    # UNEXPECTED_PASS = bright_cyan  (hint: annotation can be removed).
    color = {
        "PASS": "green",
        "FAIL": "red",
        "KNOWN_ISSUE": "yellow",
        "UNEXPECTED_PASS": "bright_cyan",
    }.get(verdict)
    # Widen the column so the longer verdict labels don't misalign.
    tag = click.style(f"{verdict:<16}", fg=color) if color else f"{verdict:<16}"
    click.echo(
        f"{tag} {report.suite}::{report.task} attempt-{report.attempt}"
        f"  ({elapsed:.0f}s total, {scoring_elapsed:.0f}s scoring)"
    )


def _print_summary(
    paths: RunPaths, progress: _Progress, stopped_by: BaseException | None
) -> None:
    click.echo("")
    if stopped_by is not None:
        click.echo(
            f"Incomplete:  {len(progress.reports)} of "
            f"{progress.attempts_planned} attempts finished"
        )
    click.echo(f"Run dir:     {paths.run_dir}")
    click.echo(f"Report:      {max(paths.reports_dir.glob('*.json'))}")
    click.echo("Inspect:     uv run agent-exam show latest")
