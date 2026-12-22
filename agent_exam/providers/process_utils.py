from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_DEAD_PG = (ProcessLookupError, PermissionError)
_WINDOWS = os.name == "nt"


def feed_stdin(process: subprocess.Popen, prompt: str) -> None:
    """Write *prompt* to the stdin of *process* and close it.

    Meant for a thread of its own, since a prompt can exceed the pipe buffer.
    """
    try:
        process.stdin.write(prompt.encode("utf-8"))  # type: ignore[union-attr]
        process.stdin.close()  # type: ignore[union-attr]
    except OSError:
        # The process exited before reading its prompt; the exit code and
        # stderr tail report that.
        pass


def _kill_tree(process: subprocess.Popen) -> None:
    if _WINDOWS:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    with contextlib.suppress(_DEAD_PG):
        os.killpg(process.pid, signal.SIGKILL)


def terminate_tree(process: subprocess.Popen, sigterm_timeout: float = 5.0) -> None:
    """Terminate a process and its entire process group.

    Sends SIGTERM first, waits up to `sigterm_timeout` seconds, then
    escalates to SIGKILL. Handles races where the process group has
    already exited (ProcessLookupError, PermissionError on macOS).
    Windows has no process groups or SIGKILL, so the graceful step calls
    `Popen.terminate()` and the escalation shells out to `taskkill /T /F`
    to reach the whole tree.

    Pass `sigterm_timeout=0` to skip SIGTERM and kill immediately.
    """
    if sigterm_timeout > 0:
        if _WINDOWS:
            with contextlib.suppress(OSError):
                process.terminate()
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except _DEAD_PG:
                return
        # The leader exiting says nothing about the rest of the group, so the
        # escalation below runs either way.
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=sigterm_timeout)
        if _WINDOWS and process.returncode is not None:
            return
    _kill_tree(process)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)


def kill_leftovers(process: subprocess.Popen) -> None:
    """Kill what *process*, which has exited, left running in its group.

    An agent can start a server or a watcher in the background and finish
    without stopping it. On Windows a tree cannot be found once its root is
    gone.
    """
    if not _WINDOWS:
        _kill_tree(process)


def kill_if_orphaned(
    process: subprocess.Popen,
    poll_interval: float = 1.0,
    getppid: Callable[[], int] = os.getppid,
) -> threading.Event:
    """Kill the tree of *process* if our own parent process dies.

    Pool workers survive a SIGKILL of the main agent-exam process, so without
    this an agent in flight keeps running, with whatever side effects it has,
    and nobody left to score or stop it. Being reparented (to launchd/init or
    a subreaper) is the portable death signal on macOS, which has no
    PR_SET_PDEATHSIG.

    Returns an event; set it once the process has been waited on, so that a
    stray poll cannot race a reused pid.
    """
    initial_ppid = getppid()
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set() and process.poll() is None:
            if getppid() != initial_ppid:
                terminate_tree(process, sigterm_timeout=2.0)
                return
            stop.wait(poll_interval)

    threading.Thread(target=watch, daemon=True).start()
    return stop


def wait_or_terminate(process: subprocess.Popen, timeout_seconds: float) -> bool:
    """Wait for `process`, terminating its tree on timeout or on interruption.

    Returns whether the wait timed out. `process` runs in its own session
    (`start_new_session=True`) so a per-attempt timeout can kill just this
    tree without touching sibling attempts — but that same isolation means
    nothing else will ever signal it if the wait here is abandoned instead
    of completing normally, e.g. by Ctrl+C. An interrupt kills the tree
    immediately (no SIGTERM grace period) before re-raising, so the run
    stops as fast as the signal itself rather than leaving the harness
    subprocess running unattended.
    """
    try:
        process.wait(timeout=timeout_seconds)
        return False
    except subprocess.TimeoutExpired:
        terminate_tree(process)
        return True
    except BaseException:
        terminate_tree(process, sigterm_timeout=0)
        raise
