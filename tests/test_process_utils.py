from __future__ import annotations

import signal
import subprocess
import time

import pytest

from agent_exam.providers import process_utils
from agent_exam.providers.process_utils import (
    end_worker,
    feed_stdin,
    kill_if_orphaned,
    kill_leftovers,
    wait_or_terminate,
)


class _Interrupted:
    """Wraps a real Popen, raising KeyboardInterrupt on its first *times*
    calls of `wait()`.

    Later calls (made by `terminate_tree` while cleaning up after the
    interrupt) delegate to the real process, so the signals it sends
    actually reach something.
    """

    def __init__(self, process: subprocess.Popen, times: int) -> None:
        self._process = process
        self._times = times

    @property
    def pid(self) -> int:
        return self._process.pid

    def wait(self, timeout: float | None = None) -> int:
        if self._times:
            self._times -= 1
            raise KeyboardInterrupt
        return self._process.wait(timeout=timeout)


def test_feed_stdin_outlives_a_process_that_does_not_read():
    """Its exit code and stderr are what tell the story."""
    process = subprocess.Popen(["true"], stdin=subprocess.PIPE)
    process.wait(timeout=10)

    feed_stdin(process, "x" * 200_000)


def test_wait_or_terminate_returns_false_on_clean_exit():
    process = subprocess.Popen(["sleep", "0"], start_new_session=True)
    assert wait_or_terminate(process, 10) is False
    assert process.returncode == 0


def test_wait_or_terminate_kills_on_timeout():
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        assert wait_or_terminate(process, 0.05) is True
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


@pytest.mark.parametrize(
    ("interrupts", "signum"),
    [
        (1, signal.SIGTERM),
        # The second one comes while the first is still being waited on.
        (2, signal.SIGKILL),
    ],
)
def test_wait_or_terminate_terminates_and_reraises_on_interrupt(interrupts, signum):
    """`sleep` exits on SIGTERM, but `trap` has the shell ignore it."""
    command = "sleep 30" if interrupts == 1 else "trap '' TERM; echo up; sleep 30"
    process = subprocess.Popen(
        ["sh", "-c", f"echo up; exec {command}" if interrupts == 1 else command],
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    process.stdout.readline()
    try:
        with pytest.raises(KeyboardInterrupt):
            wait_or_terminate(_Interrupted(process, interrupts), 30)
        assert process.wait(timeout=10) == -signum
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_orphan_watchdog_kills_the_harness_when_parent_dies():
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    calls = {"n": 0}

    def fake_getppid() -> int:
        calls["n"] += 1
        return 100 if calls["n"] == 1 else 1  # reparented after first check

    stop = kill_if_orphaned(process, poll_interval=0.01, getppid=fake_getppid)
    try:
        assert process.wait(timeout=10) != 0
    finally:
        stop.set()
        if process.poll() is None:
            process.kill()


def test_orphan_watchdog_stays_quiet_while_parent_lives():
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    stop = kill_if_orphaned(process, poll_interval=0.01, getppid=lambda: 100)
    try:
        time.sleep(0.1)
        assert process.poll() is None  # untouched
    finally:
        stop.set()
        process.kill()
        process.wait(timeout=10)


class _Worker:
    pid = 4321
    terminated = False

    def terminate(self):
        self.terminated = True


def test_a_worker_is_asked_to_end():
    """It ends its harness itself."""
    worker = _Worker()
    end_worker(worker)
    assert worker.terminated


def test_a_worker_on_windows_is_killed_with_its_harness(monkeypatch):
    """`terminate()` gives it no chance to react there."""
    commands = []
    monkeypatch.setattr(process_utils, "_WINDOWS", True)
    monkeypatch.setattr(
        process_utils.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd)
    )
    worker = _Worker()
    end_worker(worker)
    assert commands == [["taskkill", "/F", "/T", "/PID", "4321"]]
    assert not worker.terminated


def test_leftovers_on_windows_are_out_of_reach(monkeypatch):
    """The tree of a process that has exited cannot be found there."""
    monkeypatch.setattr(process_utils, "_WINDOWS", True)
    monkeypatch.setattr(process_utils, "kill_tree", pytest.fail)
    kill_leftovers(_Worker())
