from __future__ import annotations

import os
import sys
import time
from functools import partial

import pytest

from agent_exam.errors import FrameworkError
from agent_exam.providers.harness_run import (
    HarnessState,
    iter_lines,
    raw_stream_path,
    run_harness,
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

    run = run_harness(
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
        "import time; print('started'); time.sleep(60)", cwd, timeout_seconds=1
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


@pytest.mark.parametrize("watching", [True, False])
def test_interrupt_kills_the_harness(cwd, watching, monkeypatch):
    """Ctrl+C goes to our process group, which the harness is not part of."""
    processes = []

    def interrupt(process, *args, **kwargs):
        processes.append(process)
        raise KeyboardInterrupt

    def poll():
        raise KeyboardInterrupt

    if not watching:
        monkeypatch.setattr(
            "agent_exam.providers.harness_run.wait_or_terminate", interrupt
        )
    pid_file = cwd / "pid"
    source = (
        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid()));"
        "time.sleep(60)"
    )
    with pytest.raises(KeyboardInterrupt):
        _run(source, cwd, state=_watching() if watching else None, poll=poll)
    if pid_file.exists() and (pid := pid_file.read_text()):
        assert _wait_until_dead(int(pid))


def test_lines_break_at_lf_alone_and_are_copied_verbatim(cwd):
    raw_path = cwd / "raw.jsonl"
    text = '{"a": "x\u2028y\x85z"}\n\n  last'
    lines: list[str] = []
    run_harness(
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
        run_harness(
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
