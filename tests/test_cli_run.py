from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from functools import partial

import pytest

from agent_exam.errors import FrameworkError
from agent_exam.providers import cli_run, process_utils
from agent_exam.providers.cli_run import (
    HarnessState,
    iter_lines,
    raw_stream_path,
    run_cli,
    stop_running_harnesses,
    timeout_error,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


def _run(source, cwd, state=None, timeout_seconds=20, **kwargs):
    """Run Python *source* as the harness, returning how it ended, the lines
    it printed and its state."""
    state = state or HarnessState()
    lines: list[str] = []

    def drain(stdout):
        for line in iter_lines(stdout):
            lines.append(line)
            if line == "settled":
                state.kill_signal.set()

    run = run_cli(
        [sys.executable, "-u", "-c", source],
        cwd=cwd,
        env=dict(os.environ),
        state=state,
        drain_stdout=drain,
        timeout_seconds=timeout_seconds,
        **kwargs,
    )
    return run, lines, state


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until_dead(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.02)
    return False


def _watching() -> HarnessState:
    state = HarnessState()
    state.watch_for_trigger({"target_skill": "demo"})
    return state


_SPAWN_CHILD = """
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", {child!r}], stdout=sys.stdout)
print(child.pid)
"""


def test_reports_output_exit_code_and_stderr(cwd):
    run, lines, state = _run(
        "import sys; print('one'); print(); print('two');"
        "sys.stderr.write('no newline'); sys.exit(3)",
        cwd,
    )
    assert lines == ["one", "two"]
    assert run.returncode == 3
    assert run.failed
    assert not run.timed_out
    assert not run.cut_short
    assert state.stderr_text() == "no newline"


def test_prompt_larger_than_a_pipe_buffer_reaches_stdin(cwd):
    _, lines, _ = _run(
        "import sys; print(len(sys.stdin.read()))", cwd, prompt="x" * 300_000
    )
    assert lines == ["300000"]


def test_harness_that_ignores_its_prompt_is_no_error(cwd):
    run, _, _ = _run("pass", cwd, prompt="x" * 300_000)
    assert not run.failed


def test_stdin_is_empty_without_a_prompt(cwd):
    """A harness that inherited ours would wait on the terminal forever."""
    run, lines, _ = _run("import sys; print(repr(sys.stdin.read()))", cwd)
    assert lines == ["''"]
    assert not run.timed_out


def test_timeout(cwd):
    run, lines, _ = _run(
        "import time; print('started'); time.sleep(60)", cwd, timeout_seconds=5
    )
    assert run.timed_out
    assert lines == ["started"]


def test_background_child_does_not_outlive_the_harness(cwd):
    """Nor does it hold up the run, although it keeps stdout open."""
    started = time.monotonic()
    run, lines, _ = _run(_SPAWN_CHILD.format(child="import time; time.sleep(60)"), cwd)
    assert not run.failed
    assert _wait_until_dead(int(lines[0]))
    assert time.monotonic() - started < 10


def test_child_ignoring_sigterm_does_not_outlive_a_timeout(cwd):
    source = _SPAWN_CHILD.format(
        child="import signal, time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    )
    run, lines, _ = _run(source + "import time; time.sleep(60)", cwd, timeout_seconds=2)
    assert run.timed_out
    assert _wait_until_dead(int(lines[0]))


def test_trigger_run_is_cut_short_once_settled(cwd):
    run, _, _ = _run(
        "import time; print('settled'); time.sleep(60)", cwd, state=_watching()
    )
    assert run.cut_short
    assert run.returncode != 0
    assert not run.failed


def test_trigger_run_can_be_settled_by_polling(cwd):
    state = _watching()
    run, _, _ = _run(
        "import time; time.sleep(60)", cwd, state=state, poll=state.kill_signal.set
    )
    assert run.cut_short


def test_unsettled_trigger_run_ends_with_the_harness(cwd):
    run, _, _ = _run("print('done')", cwd, state=_watching())
    assert not run.cut_short
    assert not run.timed_out


def test_unsettled_trigger_run_times_out(cwd):
    run, _, _ = _run(
        "import time; time.sleep(60)", cwd, state=_watching(), timeout_seconds=1
    )
    assert run.timed_out
    assert not run.cut_short


# Starts a child in a process group of its own, as Pi does for the commands of
# its bash tool, and stops it only when asked to exit itself.
_DETACHED_CHILD = """
import os, signal, subprocess, sys, time
child = subprocess.Popen(["sleep", "60"], start_new_session=True)

def stop(*args):
    {on_sigterm}

signal.signal(signal.SIGTERM, stop)
print(child.pid)
print(os.getpid())
print("ready")
time.sleep(60)
"""
_STOPS_ITS_CHILD = _DETACHED_CHILD.format(
    on_sigterm="time.sleep(0.2); child.kill(); sys.exit()"
)
_WILL_NOT_EXIT = _DETACHED_CHILD.format(
    on_sigterm="child.kill(); print('asked'); time.sleep(60)"
)


@pytest.fixture
def interrupt_at():
    """Have Ctrl+C pressed whenever the harness prints one of some lines."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)

    def run(source, cwd, lines, *, watching):
        seen: list[str] = []

        def drain(stdout):
            for line in iter_lines(stdout):
                seen.append(line)
                if line in lines:
                    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

        with pytest.raises(KeyboardInterrupt):
            run_cli(
                [sys.executable, "-u", "-c", source],
                cwd=cwd,
                env=dict(os.environ),
                state=_watching() if watching else HarnessState(),
                drain_stdout=drain,
                timeout_seconds=30,
            )
        return [int(line) for line in seen if line.isdigit()]

    yield run
    signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("watching", [True, False])
def test_interrupted_harness_can_stop_what_a_group_kill_misses(
    cwd, watching, interrupt_at
):
    """Ctrl+C goes to our process group, which the harness is not part of, nor
    is a child it gave a group of its own."""
    started = time.monotonic()
    child, harness = interrupt_at(_STOPS_ITS_CHILD, cwd, {"ready"}, watching=watching)
    assert _wait_until_dead(harness)
    assert _wait_until_dead(child)
    # The wait is over as soon as the harness is.
    assert time.monotonic() - started < process_utils.INTERRUPT_GRACE


@pytest.mark.parametrize("watching", [True, False])
def test_interrupted_harness_that_will_not_exit_is_killed(
    cwd, watching, interrupt_at, monkeypatch
):
    for module in (cli_run, process_utils):
        monkeypatch.setattr(module, "INTERRUPT_GRACE", 0.3)
    _, harness = interrupt_at(_WILL_NOT_EXIT, cwd, {"ready"}, watching=watching)
    assert _wait_until_dead(harness)


def test_interrupt_during_startup_ends_the_harness(cwd, monkeypatch):
    started = []

    def interrupted(process, cwd):
        started.append(process)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_run, "kill_if_orphaned", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run("import time; time.sleep(60)", cwd)
    assert started[0].returncode is not None
    assert not cli_run._running


@pytest.mark.parametrize("watching", [True, False])
def test_second_interrupt_does_not_wait_for_the_harness(
    cwd, watching, interrupt_at, monkeypatch
):
    for module in (cli_run, process_utils):
        monkeypatch.setattr(module, "INTERRUPT_GRACE", 25)
    started = time.monotonic()
    _, harness = interrupt_at(
        _WILL_NOT_EXIT, cwd, {"ready", "asked"}, watching=watching
    )
    assert _wait_until_dead(harness)
    assert time.monotonic() - started < 15


@pytest.mark.parametrize(
    ("source", "grace", "returncode"),
    [
        (_STOPS_ITS_CHILD, 10, 0),
        ("import time; print('ready'); time.sleep(60)", 0, -signal.SIGKILL),
    ],
    ids=["asked", "killed"],
)
def test_the_running_harnesses_can_be_stopped_from_outside(
    cwd, source, grace, returncode
):
    """By a process that is to exit without unwinding."""
    ended = []
    ready = threading.Event()

    def go():
        ended.append(
            run_cli(
                [sys.executable, "-u", "-c", source],
                cwd=cwd,
                env=dict(os.environ),
                state=HarnessState(),
                drain_stdout=lambda out: [
                    ready.set() for line in iter_lines(out) if line == "ready"
                ],
                timeout_seconds=30,
            )
        )

    thread = threading.Thread(target=go)
    thread.start()
    assert ready.wait(timeout=10)
    stop_running_harnesses(grace)
    thread.join(timeout=10)
    assert ended[0].returncode == returncode


_RUNS_A_COMMAND = """
import subprocess, time
command = subprocess.Popen(["sleep", "60"], start_new_session=True)
print(command.pid)
"""


@pytest.mark.parametrize(
    ("then", "timeout_seconds"), [("", 20), ("time.sleep(60)", 1)], ids=["end", "cut"]
)
def test_commands_in_a_session_of_their_own_are_not_left_running(
    cwd, then, timeout_seconds
):
    """That is how the harnesses run them."""
    elsewhere = subprocess.Popen(["sleep", "60"], cwd=cwd, start_new_session=True)
    try:
        run, lines, _ = _run(
            _RUNS_A_COMMAND + then, cwd, timeout_seconds=timeout_seconds
        )
        assert run.timed_out == bool(then)
        assert _wait_until_dead(int(lines[0]))
        # It has a parent, as the harness of another attempt in there does.
        assert elsewhere.poll() is None
    finally:
        elsewhere.kill()
        elsewhere.wait()


def test_a_command_is_stopped_with_its_harness_from_outside(cwd):
    pids: list[int] = []
    ready = threading.Event()

    def drain(stdout):
        for line in iter_lines(stdout):
            pids.append(int(line))
            ready.set()

    thread = threading.Thread(
        target=run_cli,
        args=([sys.executable, "-u", "-c", _RUNS_A_COMMAND + "time.sleep(60)"],),
        kwargs={
            "cwd": cwd,
            "env": dict(os.environ),
            "state": HarnessState(),
            "drain_stdout": drain,
            "timeout_seconds": 30,
        },
    )
    thread.start()
    assert ready.wait(timeout=10)
    stop_running_harnesses(0)
    thread.join(timeout=10)
    assert _wait_until_dead(pids[0])


def test_lines_break_at_lf_alone_and_are_copied_verbatim(cwd):
    raw_path = cwd / "raw.jsonl"
    text = '{"a": "x\u2028y\x85z"}\n\n  last'
    lines: list[str] = []
    run_cli(
        [
            sys.executable,
            "-c",
            f"import sys; sys.stdout.buffer.write({text.encode()!r})",
        ],
        cwd=cwd,
        env=dict(os.environ),
        state=HarnessState(),
        drain_stdout=lambda out: lines.extend(iter_lines(out, raw_path)),
        timeout_seconds=20,
    )
    assert lines == ['{"a": "x\u2028y\x85z"}', "last"]
    assert raw_path.read_bytes() == text.encode()


def test_reader_failure_is_reported_without_blocking_the_harness(cwd):
    def drain(stdout):
        stdout.readline()
        raise ValueError("unexpected event")

    with pytest.raises(FrameworkError, match="ValueError: unexpected event"):
        run_cli(
            [sys.executable, "-c", "print('x\\n' * 500_000); open('done', 'w')"],
            cwd=cwd,
            env=dict(os.environ),
            state=HarnessState(),
            drain_stdout=drain,
            timeout_seconds=20,
        )
    assert (cwd / "done").exists()


def test_raw_stream_paths_of_a_shared_cwd_do_not_collide(cwd):
    first, second = raw_stream_path(cwd), raw_stream_path(cwd)
    assert first != second
    assert cwd not in first.parents
    assert first.parent.is_dir()


def test_timeout_error_carries_what_could_be_recovered():
    def fail():
        raise ValueError("no transcript")

    recovered = object()
    exc = timeout_error("x", 5, lambda: recovered)
    assert exc.partial_run_result is recovered
    assert "timed out after 5s" in str(exc)
    assert timeout_error("x", 5, partial(fail)).partial_run_result is None
