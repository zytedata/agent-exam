"""Running an agent CLI: spawn it, drain its output, wait, clean up.

Every adapter goes through :func:`run_cli`, so that what is easy to get
wrong once per harness — a pipe nobody drains, a child reading our own stdin,
background processes outliving the agent, an interrupt that leaves the agent
running — is dealt with in one place.
"""

from __future__ import annotations

import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

from ..errors import FrameworkError, ProviderTimeout
from .process_utils import (
    INTERRUPT_GRACE,
    feed_stdin,
    kill_if_orphaned,
    kill_leftovers,
    terminate_tree,
    wait_or_terminate,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from ..schemas import RunResult

_POLL_INTERVAL = 0.05
_DRAIN_TIMEOUT = 5

_running: dict[subprocess.Popen, Path] = {}
"""The harness processes this process is waiting for, and where they run."""


def stop_running_harnesses(grace: float) -> None:
    """Terminate every harness this process has running, *grace* seconds after
    asking it to exit, for a process that is to exit without unwinding."""
    for process, cwd in list(_running.items()):
        terminate_tree(process, sigterm_timeout=grace)
        kill_leftovers(process, cwd)


@dataclass
class HarnessState:
    """What the reader threads of a run fill in, common to every harness.

    Each adapter extends it with what its own event stream reports.
    """

    stderr_tail: deque = field(default_factory=lambda: deque(maxlen=8192))

    # MCP server name -> connection status, for a harness that reports it. A
    # server that fails to start leaves the agent without its tools, and the
    # attempt is failed over it (see `mcp.connection_check`).
    mcp_server_status: dict[str, str] | None = None

    # Trigger runs only. The reader thread sets `kill_signal` once the routing
    # decision is known, and the run is cut short there. In negative mode the
    # target is expected not to be picked, so routing elsewhere settles it too.
    skill_detection_enabled: bool = False
    target_skill: str | None = None
    target_tool: str | None = None
    negative_trigger_mode: bool = False
    kill_signal: threading.Event = field(default_factory=threading.Event)

    def watch_for_trigger(self, provider_options: dict) -> None:
        """Have the run cut short on the trigger *provider_options* describe."""
        self.skill_detection_enabled = True
        self.target_skill = provider_options.get("target_skill")
        self.target_tool = provider_options.get("target_tool")
        self.negative_trigger_mode = bool(provider_options.get("negative_trigger"))

    def stderr_text(self) -> str:
        """The end of what the harness wrote to stderr, for an error message."""
        text = bytes(self.stderr_tail).decode("utf-8", errors="replace")
        return text.strip()[-1024:]


@dataclass(frozen=True)
class CliRun:
    """How a harness process ended."""

    returncode: int
    wall_time: float
    timed_out: bool
    cut_short: bool
    """The run was ended early on a settled trigger, which makes a non-zero
    `returncode` expected."""

    @property
    def failed(self) -> bool:
        return self.returncode != 0 and not self.cut_short


def raw_stream_path(cwd: Path) -> Path:
    """Where to keep the raw event stream of an attempt running in *cwd*.

    Next to the attempt's directory rather than inside it, and unique, since
    trigger attempts share one directory.
    """
    raw_dir = cwd.parent / ".raw_streams" / cwd.name
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir / f"stream_{uuid.uuid4().hex[:8]}.jsonl"


def iter_lines(stdout: IO[bytes], raw_path: Path | None = None) -> Iterator[str]:
    """Yield the non-empty lines of *stdout*, keeping a verbatim copy of all
    of it at *raw_path*.

    Lines end at LF alone: JSON strings may hold other characters that text
    mode and `str.splitlines` take for line breaks.
    """
    # Unbuffered, so the copy is complete even if this thread is given up on.
    raw_out = raw_path.open("wb", buffering=0) if raw_path is not None else None
    try:
        for raw_line in stdout:
            if raw_out is not None:
                raw_out.write(raw_line)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                yield line
    finally:
        if raw_out is not None:
            raw_out.close()


def drain_stderr(stderr: IO[bytes], state: HarnessState) -> None:
    """Keep the tail of *stderr* on *state*.

    Reads chunks rather than lines, so that a diagnostic written without a
    trailing newline is there even if the harness then hangs.
    """
    while chunk := stderr.read1(4096):  # type: ignore[attr-defined]
        state.stderr_tail.extend(chunk)


def run_cli(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    state: HarnessState,
    drain_stdout: Callable[[IO[bytes]], None],
    timeout_seconds: float,
    prompt: str | None = None,
    drain_stderr: Callable[[IO[bytes], HarnessState], None] = drain_stderr,
    poll: Callable[[], None] | None = None,
    cut_grace: float = 1.0,
) -> CliRun:
    """Run *cmd* in *cwd* to its end, to *timeout_seconds*, or, if *state*
    watches for a trigger, until that settles.

    *drain_stdout* consumes the event stream in a thread of its own. *prompt*
    goes to the process's stdin, which is otherwise empty: a harness that
    inherited ours would read it as part of the prompt, or wait on it forever.
    *poll* is called regularly while a trigger run is going, for a harness that
    records what settles the trigger outside of its event stream. *cut_grace*
    is how long a run cut short has to write out its session before it is
    killed.

    What the harness started and left running in *cwd* is killed. Raises
    :class:`~agent_exam.errors.FrameworkError` if *drain_stdout* failed.
    """
    started = time.monotonic()
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL if prompt is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd),
        env=env,
        start_new_session=True,
    )
    stop_watching = None
    failures: list[Exception] = []
    try:
        _running[process] = cwd
        stop_watching = kill_if_orphaned(process, cwd)
        jobs: list[tuple[Callable, tuple]] = [
            (_drain_to_the_end, (process.stdout, drain_stdout, failures)),
            (drain_stderr, (process.stderr, state)),
        ]
        if prompt is not None:
            # From a thread, since a prompt can exceed the pipe buffer.
            jobs.append((feed_stdin, (process, prompt)))
        threads = [
            threading.Thread(target=target, args=args, daemon=True)
            for target, args in jobs
        ]
        for thread in threads:
            thread.start()

        if state.skill_detection_enabled:
            timed_out, cut_short = _wait_for_trigger(
                process, state, timeout_seconds, poll, cut_grace
            )
        else:
            timed_out = wait_or_terminate(process, timeout_seconds)
            cut_short = False
    except BaseException:
        # Ctrl+C, which can also come before the wait has begun.
        terminate_tree(process, sigterm_timeout=INTERRUPT_GRACE)
        raise
    finally:
        if stop_watching is not None:
            stop_watching.set()
        # Also what closes the pipes: a background process of the agent's can
        # hold on to them, and the drain threads would wait for it.
        kill_leftovers(process, cwd)
        _running.pop(process, None)
    wall_time = time.monotonic() - started
    for thread in threads:
        thread.join(timeout=_DRAIN_TIMEOUT)
    if failures:
        raise FrameworkError(
            f"could not process the output of {cmd[0]}: "
            f"{type(failures[0]).__name__}: {failures[0]}"
        ) from failures[0]
    return CliRun(
        returncode=process.returncode,
        wall_time=wall_time,
        timed_out=timed_out,
        cut_short=cut_short,
    )


def _drain_to_the_end(
    stdout: IO[bytes],
    drain: Callable[[IO[bytes]], None],
    failures: list[Exception],
) -> None:
    """Run *drain* on *stdout*, recording in *failures* the error it ends with.

    The rest of the output is still read then, since the harness would block on
    a full pipe until it times out.
    """
    try:
        drain(stdout)
    except Exception as exc:
        failures.append(exc)
        while stdout.read(65536):
            pass


def _wait_for_trigger(
    process: subprocess.Popen,
    state: HarnessState,
    timeout_seconds: float,
    poll: Callable[[], None] | None,
    cut_grace: float,
) -> tuple[bool, bool]:
    """Wait for the trigger to settle, the harness to exit, or the time to run
    out. Returns ``(timed_out, cut_short)``."""
    deadline = time.monotonic() + timeout_seconds
    while process.poll() is None:
        if poll is not None:
            poll()
        if state.kill_signal.wait(timeout=_POLL_INTERVAL):
            terminate_tree(process, sigterm_timeout=cut_grace)
            return False, True
        if time.monotonic() >= deadline:
            terminate_tree(process)
            return True, False
    return False, False


def timeout_error(
    label: str, timeout_seconds: float, build_partial: Callable[[], RunResult | None]
) -> ProviderTimeout:
    """The error for a run that *timed out*, with whatever *build_partial* can
    recover of it. Failing to is no reason to report anything but the timeout.
    """
    try:
        partial = build_partial()
    except Exception:
        partial = None
    return ProviderTimeout(
        f"{label} timed out after {timeout_seconds}s", partial_run_result=partial
    )
