"""Parallel attempt execution.

The parent submits (task, attempt_n) pairs to a ProcessPoolExecutor; each
worker constructs a fresh Provider, runs one attempt, writes attempt.json +
trajectory.json + cwd/, and returns an `AttemptOutcome` back to the parent.
Scoring (including judge dispatch) runs on the parent so judge-cache access
is single-threaded and picklability of the judge context is a non-issue.

What every attempt of a run has in common reaches the workers through the pool
initializer: the `_RunContext`, the staged MCP configs, and the
`multiprocessing.Manager()` proxies behind the concurrency groups and the
OAuth token cache.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import shutil
import signal
import sys
import threading
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import RunPaths
from .clock import utc_now_iso
from .config import Config
from .errors import FrameworkError, ProviderTimeout, RunError, UsageError
from .mcp import (
    connection_check,
    held_tokens,
    is_mcp_tool,
    is_mcp_tool_target,
    oauth_servers,
    renew_tokens,
    token_lifetimes,
    use_token_cache,
)
from .providers import get_provider
from .providers.harness_run import stop_running_harnesses
from .providers.process_utils import INTERRUPT_GRACE, end_worker
from .ratelimit import with_retries
from .schemas import RunResult
from .serde import to_json_dict, write_json
from .tasks import _FIXTURE_EMPTY_DIR_MARKERS, Task
from .trajectory_walk import iter_tool_calls

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from multiprocessing.process import BaseProcess

    from .providers.base import Provider


@dataclass(frozen=True)
class _RunContext:
    """What is the same for every attempt of a run."""

    cfg: Config
    provider_name: str
    model: str
    paths: RunPaths
    run_tmp_root: Path
    skills_to_exclude: frozenset[str]
    shared_cwd: Path | None
    """The working directory of the tasks that share one, see `shares_cwd`."""


# Set in the pool workers only.
_WORKER_RUN: _RunContext | None = None
_WORKER_SEMAPHORES: dict[str, contextlib.AbstractContextManager] = {}


def _init_worker(shared: dict, mcp_staging: dict[tuple, dict]) -> None:
    _WORKER_SEMAPHORES.update(shared.get("semaphores") or {})
    _MCP_STAGING.update(mcp_staging)
    if "tokens" in shared:
        use_token_cache(shared["tokens"], shared["token_lock"])


def _start_worker(
    run: _RunContext, shared: dict, mcp_staging: dict[tuple, dict]
) -> None:
    global _WORKER_RUN  # noqa: PLW0603 -- process-pool initializer
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, _exit_worker)
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    _WORKER_RUN = run
    _init_worker(shared, mcp_staging)


def _exit_worker(signum: int, _frame: object, grace: float = INTERRUPT_GRACE) -> None:
    """End this worker and the harness it runs.

    Not by raising: the pool would take that for the outcome of the attempt,
    and give the worker another one.
    """
    # Ctrl-C reaches the main process too, which then ends its workers with a
    # SIGTERM. A second Ctrl-C is from a user who does not want to wait.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, partial(_exit_worker, grace=0))
    stop_running_harnesses(grace)
    os._exit(128 + signum)


def _exit_with_parent() -> None:
    """End this worker once the main process is gone, even by a SIGKILL.

    The worker would otherwise go on to the attempts already queued for it, and
    then wait forever for more.
    """
    parent = mp.parent_process()
    # Without a way to interrupt the main thread, on Windows, it would start
    # the next attempt while this one is being stopped.
    if parent is not None and hasattr(signal, "pthread_kill"):
        parent.join()
        signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM)


@dataclass
class AttemptOutcome:
    """What a worker returns for one attempt."""

    suite: str
    task_name: str
    attempt_n: int
    attempt_cwd: Path
    run_result: RunResult | None
    error_verdict: str | None  # "timeout" | "error" | None


def _settled_on_timeout(task: Task, run_result: RunResult | None) -> bool:
    """Whether a timed-out trigger already has its answer.

    A positive skill trigger ends either on the first skill fire or on the wall
    clock, so "no skill fired" can only surface as a timeout. Once the agent
    has run a real tool without reaching for a skill it has routed elsewhere,
    and the partial trajectory is enough to score `first_skill` — grading it
    beats discarding the evidence as a framework error.

    A positive tool trigger is the same story: it is cut on the first MCP call,
    so reaching the wall clock means none happened.

    A negative case of either kind keeps its timeout. Nothing cuts one short of
    the turn ending, so a timeout means the agent was still working, and the
    target missing from a partial trajectory is no evidence that the next call
    would not have been it.

    The tool-call floor keeps a genuine cold-start timeout, where the agent
    never got to act, out of the pass rate.
    """
    if run_result is None or run_result.metrics.n_tool_calls == 0:
        return False
    if not task.should_trigger:
        return False
    if task.target_tool:
        return not any(
            is_mcp_tool(call.name) for call in iter_tool_calls(run_result.trajectory)
        )
    return not any(turn.skill_invocations for turn in run_result.trajectory)


def _target_tool_already_called(task: Task, run_result: RunResult) -> bool:
    """Whether *task*'s target tool was already called in *run_result*.

    A positive tool trigger settles as soon as its target is called, so a
    sibling MCP server reported as broken afterwards didn't stand in the
    way of the behavior actually under test — that shouldn't erase a
    decisive pass.
    """
    return task.target_tool is not None and any(
        is_mcp_tool_target(call.name, task.target_tool)
        for call in iter_tool_calls(run_result.trajectory)
    )


_FIXTURE_COPY_EXCLUDES = shutil.ignore_patterns(*_FIXTURE_EMPTY_DIR_MARKERS)


def _copy_fixture(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        dirs_exist_ok=True,
        ignore=_FIXTURE_COPY_EXCLUDES,
    )


def _stage_attempt_cwd(task: Task, evals_dir: Path, attempt_cwd: Path) -> None:
    attempt_cwd.mkdir(parents=True, exist_ok=True)
    if task.fixture:
        fixture_src = evals_dir / "fixtures" / task.fixture
        if not fixture_src.is_dir():
            raise UsageError(
                f"{task.source_path}: fixture {task.fixture!r} not found under "
                f"{evals_dir / 'fixtures'}"
            )
        _copy_fixture(fixture_src, attempt_cwd)


_SKILL_DISCOVERY_DIRS = frozenset({".opencode", ".claude", ".github", ".agents", ".pi"})


def _mirror_cwd(src: Path, dst: Path) -> None:
    """Archive the end-of-attempt cwd into the run's artifacts tree.

    Called after `provider.invoke()` returns. Uses copy (not move/rename)
    so that `src` under the run-tmp root can be cleaned up wholesale when
    the run finishes.

    A symlink to something in `src` stays one, relative so that it holds in
    the archive: following it would copy a venv's `lib64` twice, and packages
    that link to each other forever. What lies outside of `src` is copied,
    down to the next symlink to a directory.

    Skill-discovery directories (``.opencode/skills``, ``.claude/skills``,
    ``.github/skills``, ``.agents/skills``, ``.pi/skills``) are skipped so
    archives stay small.
    """
    root = src.resolve()
    links: dict[Path, Path] = {}

    def _ignore(directory: str, contents: list[str]) -> set[str]:
        parent = Path(directory)
        # Only prune the `skills` subdir of a top-level discovery dir —
        # not the whole dir at any depth — so fixture/agent content that
        # happens to live under e.g. `.agents/` (for anything other than
        # `.agents/skills`) still gets archived.
        ignored = set()
        if parent.parent == src and parent.name in _SKILL_DISCOVERY_DIRS:
            ignored.add("skills")
        for path in (parent / name for name in contents if name not in ignored):
            if not path.is_symlink():
                continue
            if not path.exists():
                # A killed agent (and the children that outlive its timeout)
                # can leave half-written trees behind.
                ignored.add(path.name)
                continue
            target = path.resolve()
            if target.is_relative_to(root):
                ignored.add(path.name)
                links[dst / path.relative_to(src)] = dst / target.relative_to(root)
            elif target.is_dir() and not parent.resolve().is_relative_to(root):
                ignored.add(path.name)
        return ignored

    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=_ignore)
    for link, target in links.items():
        link.symlink_to(os.path.relpath(target, link.parent))


# Staged MCP configs by (provider, run tmp root, server set). The parent
# fills it for the whole run before the pool starts and hands it to every
# worker through the initializer, so each server set is staged exactly once
# per run: the pool gives each attempt a fresh Provider instance, and every
# attempt asking for the same servers would otherwise re-render an identical
# config.
_MCP_STAGING: dict[tuple, dict] = {}


def _mcp_options(
    provider, run_tmp_root: Path, cfg: Config, servers: list[str] | None
) -> dict:
    """The provider options that attach *servers*, staged on first use.

    Whatever file the harness needs is rendered under the run tmp root — a
    sibling of the attempt cwd, never inside it, so a server block holding a
    credential stays out of the archived cwd.

    A set holding a server that carries ``oauth`` is staged afresh each time
    instead: its access token is rendered into what the harness reads, and an
    attempt handed a spent one has its tool calls rejected. The token comes
    from the cache the run's processes share, so staging again costs a file
    render rather than a token request.
    """
    if oauth_servers(cfg, servers):
        return provider.stage_mcp_config(run_tmp_root, cfg, servers)
    key = (
        provider.name,
        run_tmp_root,
        None if servers is None else tuple(sorted(servers)),
    )
    if key not in _MCP_STAGING:
        _MCP_STAGING[key] = provider.stage_mcp_config(run_tmp_root, cfg, servers)
    return _MCP_STAGING[key]


def forget_mcp_staging(run_tmp_root: Path) -> None:
    """Drop every `_MCP_STAGING` entry rendered under *run_tmp_root*.

    `run_tmp_root` is a fresh temp dir per run, so once a run finishes
    nothing can ever look its entries up again — call this when it does,
    or the serial path (which staged in this same process) leaks one
    entry per run forever.
    """
    for key in [k for k in _MCP_STAGING if k[1] == run_tmp_root]:
        del _MCP_STAGING[key]


def _stage_mcp(
    provider: Provider, cfg: Config, plan: PoolPlan, run_tmp_root: Path
) -> dict[tuple, dict]:
    """Stage the MCP config of every server set *plan* attaches, and return
    the `_MCP_STAGING` entries for *run_tmp_root*.

    Running here rather than in the workers keeps a server nobody can resolve
    to one failure, mints the OAuth tokens the workers start out with, and
    renders the config of every set without one exactly once for the whole
    run.
    """
    for task in plan.tasks:
        _mcp_options(provider, run_tmp_root, cfg, task.mcp_servers)
    return {key: value for key, value in _MCP_STAGING.items() if key[1] == run_tmp_root}


def _warn_short_lived_tokens(cfg: Config, plan: PoolPlan, servers: set[str]) -> None:
    """Warn about an access token of one of *servers* that lapses before an
    attempt of *plan* has run out its budget.

    Every attempt starts on a token with most of its life ahead of it, but
    the harness holds the one it was handed for as long as the attempt lasts,
    so an attempt outliving its own credential has the server reject its tool
    calls from that point on. Harnesses report that as a bad ``Authorization``
    header, which sends the reader to fix a configuration that is correct.
    """
    lifetimes = {
        name: lifetime
        for name, lifetime in token_lifetimes().items()
        if name in servers
    }
    if not lifetimes:
        return
    budget = max(_attempt_timeout(task, cfg) for task in plan.tasks)
    lapsing = sorted(
        f"{name} ({lifetime}s)"
        for name, lifetime in lifetimes.items()
        if lifetime < budget
    )
    if lapsing:
        print(
            f"warning: MCP access tokens shorter-lived than this run's {budget}s "
            f"task budget: {', '.join(lapsing)}. Each attempt starts on a fresh "
            "one, but a tool call made once the attempt has outlived it is "
            "rejected, and the harness reports that as an Authorization header "
            "the config got wrong.",
            file=sys.stderr,
        )


def _attempt_timeout(task: Task, cfg: Config) -> int:
    """The wall-clock budget one attempt of *task* runs under."""
    # Skill-target trigger tasks default to 60s: positives get killed on
    # first skill fire; negatives get killed on first non-Skill tool use or
    # first message_stop (see negative_trigger_mode). Wall-clock is a
    # fallback for cold-start latency — stream signals handle the
    # fast path. 60s accommodates slower providers (e.g. opencode
    # with z-ai/glm-5.1 takes ~8s to first byte).
    #
    # Tool cases get the full task budget instead. The agent looks around
    # before it reaches for a tool, and an npx-booted stdio server can spend
    # a fair share of a 60-second budget just starting, so the routing
    # decision lands far later than a skill fire does.
    if task.timeout_seconds is not None:
        return task.timeout_seconds
    if task.kind == "trigger" and not task.target_tool:
        return min(60, cfg.default_task_timeout_seconds)
    return cfg.default_task_timeout_seconds


def shares_cwd(task: Task) -> bool:
    """Whether the attempts of *task* run in the one directory of the run's
    fixtureless skill triggers.

    Such an agent is killed within seconds (first skill fire / non-Skill tool /
    message_stop), before it has time to write meaningful state. The path of
    its working directory is a part of the system prompt, so a shared one gives
    all of them an identical prompt prefix, the API's prompt cache hits, and
    the input cost of the suite drops sharply.

    A fixture has to be fresh for every attempt, and a tool trigger lets the
    agent work until it reaches for the tool, so those get a directory each and
    forfeit the cache win.
    """
    return task.kind == "trigger" and not task.fixture and not task.target_tool


def _new_cwd(run_tmp_root: Path) -> Path:
    """An unused working directory path — opaque, with no "evals/runs", no
    "attempt" and no suite name in it to tip the agent off that it's under
    evaluation."""
    return run_tmp_root / uuid.uuid4().hex[:12]


def _stage_shared_cwd(
    provider: Provider,
    cfg: Config,
    plan: PoolPlan,
    run_tmp_root: Path,
    skills_to_exclude: frozenset[str],
) -> Path | None:
    """Stage the directory shared by the tasks of *plan* that `shares_cwd`.

    Once for the run, since an attempt staging it again would rewrite the
    skills while its siblings read them.
    """
    if not any(shares_cwd(task) for task in plan.tasks):
        return None
    cwd = _new_cwd(run_tmp_root)
    cwd.mkdir()
    provider.stage_run_env(cwd, cfg, skills_to_exclude=skills_to_exclude)
    return cwd


def _stage_cwd(run: _RunContext, provider: Provider, task: Task) -> Path:
    """The working directory for one session of *task*, ready to use.

    Skills go into it rather than into a parent directory. This matches how
    real users set up project-specific skills and avoids permission issues
    (e.g. OpenCode's external_directory checks) that block access to
    parent-dir skills.
    """
    if shares_cwd(task):
        assert run.shared_cwd is not None
        return run.shared_cwd
    cwd = _new_cwd(run.run_tmp_root)
    _stage_attempt_cwd(task, run.cfg.evals_dir, cwd)
    provider.stage_run_env(cwd, run.cfg, skills_to_exclude=run.skills_to_exclude)
    return cwd


def _provider_options(run: _RunContext, provider: Provider, task: Task) -> dict:
    """The options *provider* runs *task* with, short of its MCP servers."""
    provider_cfg = run.cfg.provider(run.provider_name)
    provider_options: dict = {
        "extra_args": list(provider_cfg.extra_args),
        "env_overrides": dict(task.env),
    }
    # Provider-specific options (permission_mode, allowed_tools,
    # opencode.permission/pure, …) are the provider's concern — it owns
    # its own typed config model and knows how to map it onto invoke
    # options. Pool stays provider-agnostic for the dict assembly.
    provider_options.update(
        provider.task_options(
            task.provider_configs.get(run.provider_name), provider_cfg, task.kind
        )
    )
    if task.target_skill:
        provider_options["target_skill"] = task.target_skill
    if task.target_tool:
        provider_options["target_tool"] = task.target_tool
    if task.should_trigger is False:
        # Negative trigger case: signal the provider to cut early once
        # the routing decision is evident. For a skill target that is the
        # first non-Skill tool use or the first message_stop; a tool target
        # has no such shortcut and settles when the turn ends. See
        # stream_parser.negative_trigger_mode.
        provider_options["negative_trigger"] = True
    return provider_options


@dataclass
class _Session:
    """One harness session, run on behalf of an attempt."""

    cwd: Path
    provider_options: dict
    run_result: RunResult | None
    error_verdict: str | None


def _run_session(run: _RunContext, provider: Provider, task: Task) -> _Session:
    """Stage a session of *task* and run it to its end or its timeout.

    A rate-limited session is retried by calling this again, so that the next
    one does not start in a directory its predecessor worked in.
    """
    cwd = _stage_cwd(run, provider, task)
    timeout = _attempt_timeout(task, run.cfg)
    provider_options = _provider_options(run, provider, task)
    try:
        renew_tokens(run.cfg, task.mcp_servers, timeout)
        provider_options.update(
            _mcp_options(provider, run.run_tmp_root, run.cfg, task.mcp_servers)
        )
    except UsageError as exc:
        # The same servers were attached fine as the run started, so this is
        # e.g. a token endpoint that is down now, not the configuration.
        raise FrameworkError(f"cannot attach the MCP servers: {exc}") from exc

    run_result: RunResult | None
    error_verdict: str | None = None
    try:
        run_result = provider.invoke(
            prompt=task.prompt,
            model=run.model,
            cwd=cwd,
            provider_options=provider_options,
            stop_on_first_trigger=task.stop_on_first_trigger,
            timeout_seconds=timeout,
        )
    except ProviderTimeout as exc:
        # The provider recovers a trajectory from the killed session
        # when possible; archive it so `show` can surface what the
        # agent was doing when the timeout fired. Verdict stays
        # "timeout" — we just don't throw away the evidence.
        run_result = exc.partial_run_result
        if not _settled_on_timeout(task, run_result):
            error_verdict = "timeout"
    return _Session(cwd, provider_options, run_result, error_verdict)


def _lacked_mcp_servers(task: Task, attempt_n: int, session: _Session) -> bool:
    """Whether the agent worked without a server it was meant to have.

    A server that failed to connect — or that the harness never attached
    at all — leaves the agent without the tools the task is about, which
    grades as a skill failure rather than the setup failure it is.
    """
    run_result = session.run_result
    if run_result is None:
        return False
    connected = connection_check(
        run_result.mcp_server_status,
        session.provider_options.get("mcp_server_names") or (),
    )
    if connected.status != "FAIL" or _target_tool_already_called(task, run_result):
        return False
    print(
        f"attempt error {task.suite}::{task.name} "
        f"attempt-{attempt_n}: MCP servers {connected.hint}",
        file=sys.stderr,
    )
    return True


def _archive_cwd(task: Task, runtime_cwd: Path, archive_cwd: Path) -> None:
    """Mirror the end-of-attempt cwd into the archive (for scoring assertions
    and `agent-exam show` inspection). Always — even on timeout, the cwd
    may hold partial output worth keeping.

    Not a shared one: every copy would either be empty or identical to its
    siblings, so an empty directory stands in for any code that expects the
    path to exist.
    """
    if shares_cwd(task) or not runtime_cwd.is_dir():
        archive_cwd.mkdir(parents=True, exist_ok=True)
        return
    try:
        _mirror_cwd(runtime_cwd, archive_cwd)
    except OSError as exc:
        # A partial archive is some evidence; an attempt that errors is none.
        print(f"archiving cwd failed for {archive_cwd}: {exc}", file=sys.stderr)
        archive_cwd.mkdir(parents=True, exist_ok=True)


def _execute_attempt(run: _RunContext, task: Task, attempt_n: int) -> AttemptOutcome:
    """Body of one attempt. Runs in a pool worker (or inline for serial mode).

    The attempt's cwd lives under `run_tmp_root` (an ephemeral `/tmp/...`
    dir) so the path Claude sees doesn't leak "evals/runs/..." into the
    agent's context. After the provider returns, we mirror the
    end-of-attempt cwd into the archive under `paths.attempt_cwd(...)` for
    scoring + inspection.
    """
    paths = run.paths
    provider_name, model = run.provider_name, run.model
    provider = get_provider(provider_name)
    group = _WORKER_SEMAPHORES.get(
        task.concurrency_group or "", contextlib.nullcontext()
    )
    with group:
        attempt_started = utc_now_iso()
        session = with_retries(partial(_run_session, run, provider, task))
    attempt_finished = utc_now_iso()

    provider_options, run_result = session.provider_options, session.run_result
    error_verdict = session.error_verdict
    if _lacked_mcp_servers(task, attempt_n, session):
        error_verdict = "error"

    archive_cwd = paths.attempt_cwd(task.suite, task.name, attempt_n)
    _archive_cwd(task, session.cwd, archive_cwd)

    # Copy raw NDJSON stream from tmp root to archive tree.
    raw_path = run_result.raw_transcript_path if run_result is not None else None
    if raw_path is not None and raw_path.exists():
        archive_raw = archive_cwd.parent / "raw_stream.jsonl"
        shutil.copy2(raw_path, archive_raw)
        raw_path = archive_raw

    if run_result is not None:
        write_json(
            paths.attempt_json(task.suite, task.name, attempt_n),
            {
                "provider": provider_name,
                "model": run_result.model or model,
                "started_at": attempt_started,
                "finished_at": attempt_finished,
                "raw_transcript_path": str(raw_path) if raw_path else None,
                "error_verdict": error_verdict,
                "prompt": task.prompt,
                "metrics": to_json_dict(run_result.metrics),
                # Names this attempt attached, against the connection status
                # the harness announced for them.
                "mcp_servers_attached": list(
                    provider_options.get("mcp_server_names") or ()
                ),
                "mcp_server_status": run_result.mcp_server_status,
            },
        )
        write_json(
            paths.trajectory_json(task.suite, task.name, attempt_n),
            {"turns": to_json_dict(run_result.trajectory)},
        )

    return AttemptOutcome(
        suite=task.suite,
        task_name=task.name,
        attempt_n=attempt_n,
        attempt_cwd=archive_cwd,
        run_result=run_result,
        error_verdict=error_verdict,
    )


def _outcome_of(
    attempt: Callable[[], AttemptOutcome], task: Task, attempt_n: int, paths: RunPaths
) -> AttemptOutcome:
    """The outcome *attempt* returns, or an `error` one if it raises.

    What concerns the whole run rather than this attempt is raised on.
    """
    try:
        return attempt()
    except (RunError, BrokenProcessPool):
        raise
    except Exception as exc:
        print(
            f"attempt error {task.suite}::{task.name} attempt-{attempt_n}: {exc!r}",
            file=sys.stderr,
        )
        return AttemptOutcome(
            suite=task.suite,
            task_name=task.name,
            attempt_n=attempt_n,
            attempt_cwd=paths.attempt_cwd(task.suite, task.name, attempt_n),
            run_result=None,
            error_verdict="error",
        )


@dataclass
class PoolPlan:
    tasks: list[Task]
    attempts_per_task: int
    n_parallel: int
    # When True, dispatch in two batches: attempt-1 of every task in
    # parallel (warms each task's prompt cache), then every remaining
    # attempt (2..K) of every task in parallel (all hit the warm
    # cache). The second batch waits for the first to finish. Wins both
    # ways: ~serial cost (one full-price attempt per task, the rest
    # cache-hit) and near-parallel wall-clock (2 batches regardless of
    # K). Useful for trigger sweeps where every attempt shares the
    # system-prompt prefix; pointless for plans where each task has
    # unique fixture state.
    serial_within_task: bool = False

    def batches(self) -> list[list[tuple[Task, int]]]:
        """The attempts to dispatch at once, in order."""
        attempts = range(1, self.attempts_per_task + 1)
        if not self.serial_within_task:
            return [[(task, n) for task in self.tasks for n in attempts]]
        return [
            [(task, 1) for task in self.tasks],
            [(task, n) for task in self.tasks for n in attempts[1:]],
        ]


def run_plan(
    cfg: Config,
    plan: PoolPlan,
    run_tmp_root: Path,
    provider_name: str,
    model: str,
    paths: RunPaths,
    on_attempt_start: Callable[[Task, int], None] = lambda task, attempt_n: None,
    skills_to_exclude: frozenset[str] = frozenset(),
) -> Iterator[AttemptOutcome]:
    """Execute every (task, attempt) in `plan`, yielding outcomes as they finish.

    Serial when `n_parallel <= 1`; otherwise uses a ProcessPoolExecutor.

    `on_attempt_start` fires from the parent just before each attempt is
    dispatched — used to stream progress so long-running attempts don't look
    hung.

    A `RunError` ends the run: every attempt still going is stopped, and the
    error is raised once the outcomes already in have been yielded. Closing
    the generator stops them just the same.
    """
    provider = get_provider(provider_name)
    oauth = {
        name for task in plan.tasks for name in oauth_servers(cfg, task.mcp_servers)
    }
    mcp_staging = _stage_mcp(provider, cfg, plan, run_tmp_root)
    _warn_short_lived_tokens(cfg, plan, oauth)
    run = _RunContext(
        cfg=cfg,
        provider_name=provider_name,
        model=model,
        paths=paths,
        run_tmp_root=run_tmp_root,
        skills_to_exclude=skills_to_exclude,
        shared_cwd=_stage_shared_cwd(
            provider, cfg, plan, run_tmp_root, skills_to_exclude
        ),
    )
    if plan.n_parallel > 1:
        with _shared_state(cfg, plan, tokens=bool(oauth)) as shared:
            yield from _run_in_pool(run, plan, on_attempt_start, shared, mcp_staging)
        return
    for batch in plan.batches():
        for task, attempt_n in batch:
            on_attempt_start(task, attempt_n)
            attempt = partial(_execute_attempt, run, task, attempt_n)
            yield _outcome_of(attempt, task, attempt_n, paths)


@contextlib.contextmanager
def _shared_state(cfg: Config, plan: PoolPlan, *, tokens: bool) -> Iterator[dict]:
    """The manager proxies the pool's workers share: a Semaphore per
    concurrency group actually used, and, when *tokens*, the OAuth token
    cache with the lock that serializes minting into it.

    Empty (and skips Manager startup) when the plan needs neither.
    """
    groups_used = {t.concurrency_group for t in plan.tasks if t.concurrency_group}
    if not groups_used and not tokens:
        yield {}
        return
    with mp.Manager() as manager:
        shared: dict[str, object] = {
            "semaphores": {
                name: manager.Semaphore(cfg.concurrency_groups[name])
                for name in groups_used
            }
        }
        if tokens:
            shared["tokens"] = manager.dict(held_tokens())
            shared["token_lock"] = manager.Lock()
        yield shared


def _worker_entry(task: Task, attempt_n: int) -> AttemptOutcome:
    assert _WORKER_RUN is not None
    return _execute_attempt(_WORKER_RUN, task, attempt_n)


@contextlib.contextmanager
def _signals_ignored() -> Iterator[None]:
    """Keep a second Ctrl-C from breaking off the wait for the workers, which
    it leaves running. They get it as well, and hurry up."""
    handlers = {
        signum: signal.signal(signum, signal.SIG_IGN)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def _end_workers(workers: set[BaseProcess]) -> None:
    """Have *workers* exit along with the harnesses they run, and wait for it.

    Each is told until it does: a process that was forked but does not run its
    own program yet still has the signal handlers of this one, and drops the
    signal.
    """
    for worker in workers:
        end_worker(worker)
    for worker in workers:
        worker.join(timeout=0.5)
        while worker.is_alive():
            end_worker(worker)
            worker.join(timeout=0.5)


def _run_in_pool(
    run: _RunContext,
    plan: PoolPlan,
    on_attempt_start: Callable[[Task, int], None],
    shared: dict,
    mcp_staging: dict[tuple, dict],
) -> Iterator[AttemptOutcome]:
    not_ours = set(mp.active_children())
    pending: dict[Future[AttemptOutcome], tuple[Task, int]] = {}
    with ProcessPoolExecutor(
        max_workers=plan.n_parallel,
        mp_context=mp.get_context("spawn"),
        initializer=_start_worker,
        initargs=(run, shared, mcp_staging),
    ) as pool:
        try:
            for batch in plan.batches():
                for task, attempt_n in batch:
                    on_attempt_start(task, attempt_n)
                    future = pool.submit(_worker_entry, task, attempt_n)
                    pending[future] = task, attempt_n
                for future in as_completed(list(pending)):
                    task, attempt_n = pending.pop(future)
                    yield _outcome_of(future.result, task, attempt_n, run.paths)
        except BaseException as exc:
            # Cancelling alone would let every worker finish the attempt it is
            # at, and start those already handed to it.
            with _signals_ignored():
                _end_workers(set(mp.active_children()) - not_ours)
                pool.shutdown(cancel_futures=True)
            if isinstance(exc, (RunError, BrokenProcessPool)):
                yield from _finished(pending, run.paths)
            if isinstance(exc, BrokenProcessPool):
                raise RunError(
                    "a worker process died, e.g. for lack of memory, "
                    "and the attempts in progress with it"
                ) from exc
            raise


def _finished(
    pending: dict[Future[AttemptOutcome], tuple[Task, int]], paths: RunPaths
) -> Iterator[AttemptOutcome]:
    """The outcomes among *pending*, of a pool that has shut down."""
    for future, (task, attempt_n) in pending.items():
        if future.cancelled():
            continue
        with contextlib.suppress(RunError, BrokenProcessPool):
            yield _outcome_of(future.result, task, attempt_n, paths)
