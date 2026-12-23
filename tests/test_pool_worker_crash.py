"""What `run_plan` makes of attempts that end badly: one that breaks down is an
`error` outcome and the rest still run, while an error that concerns the whole
run stops it, after the outcomes that are in."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import threading
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_exam import pool
from agent_exam.errors import FrameworkError, RateLimitExhausted, RunError
from agent_exam.pool import AttemptOutcome, PoolPlan, run_plan
from agent_exam.tasks import Task


class _FakePool:
    """Stands in for ProcessPoolExecutor: runs nothing, resolves each
    submission from `outcomes` keyed by task name. An attempt without one
    stays queued."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.futures: list[Future] = []
        self.shut_down = False
        self.sigint_handler: object = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, _fn, task, attempt_n):
        fut: Future = Future()
        self.futures.append(fut)
        result = self.outcomes.get((task.name, attempt_n), self.outcomes.get(task.name))
        if isinstance(result, BrokenProcessPool) and attempt_n > 1:
            raise result
        if isinstance(result, Exception):
            fut.set_exception(result)
        elif result is not None:
            fut.set_result(result)
        return fut

    def shutdown(self, *, cancel_futures):
        self.shut_down = cancel_futures
        self.sigint_handler = signal.getsignal(signal.SIGINT)
        for future in self.futures:
            future.cancel()


def _plan(*names, k=1, **kwargs):
    tasks = [
        Task(
            suite="s",
            name=name,
            kind="execute",
            prompt="p",
            description=None,
            assertions=[],
            fixture=None,
            env={},
            timeout_seconds=None,
            concurrency_group=None,
            raw={},
            source_path=Path("t.yaml"),
        )
        for name in names
    ]
    return PoolPlan(tasks=tasks, attempts_per_task=k, n_parallel=2, **kwargs)


def _run(monkeypatch, plan, fake_pool, **kwargs):
    monkeypatch.setattr(
        "agent_exam.pool.ProcessPoolExecutor", lambda **kwargs: fake_pool
    )
    paths = SimpleNamespace(
        attempt_cwd=lambda suite, task, n: Path("/archive") / suite / task / str(n)
    )
    return run_plan(
        SimpleNamespace(mcp_servers={}),
        plan,
        Path("/tmp-root"),
        "dummy",
        "model",
        paths,
        **kwargs,
    )


def _ok(name):
    return AttemptOutcome(
        suite="s",
        task_name=name,
        attempt_n=1,
        attempt_cwd=Path("/archive") / name,
        run_result=None,
        error_verdict=None,
    )


@pytest.mark.parametrize(
    "error", [OSError("archiving blew up"), FrameworkError("the harness died")]
)
def test_worker_crash_costs_only_its_own_attempt(monkeypatch, error):
    fake_pool = _FakePool({"boom": error, "fine": _ok("fine")})

    results = {
        o.task_name: o for o in _run(monkeypatch, _plan("boom", "fine"), fake_pool)
    }

    assert results["boom"].error_verdict == "error"
    assert results["boom"].run_result is None
    assert results["fine"].error_verdict is None


def test_an_error_of_the_run_ends_it_after_the_finished_attempts(monkeypatch):
    fake_pool = _FakePool(
        {
            "exhausted": RateLimitExhausted("no budget left"),
            "also exhausted": RateLimitExhausted("no budget left"),
            "boom": OSError("archiving blew up"),
            "fine": _ok("fine"),
        }
    )
    plan = _plan("queued", "exhausted", "also exhausted", "boom", "fine")

    outcomes: list[AttemptOutcome] = []
    with pytest.raises(RateLimitExhausted):
        outcomes.extend(_run(monkeypatch, plan, fake_pool))

    assert {o.task_name: o.error_verdict for o in outcomes} == {
        "boom": "error",
        "fine": None,
    }
    assert fake_pool.shut_down


def test_a_pool_that_takes_no_more_attempts_ends_the_run(monkeypatch):
    """A worker can die between the batches, when no attempt is there to
    tell."""
    fake_pool = _FakePool(
        {
            ("a", 1): _ok("a"),
            ("b", 1): _ok("b"),
            "a": BrokenProcessPool("terminated abruptly"),
        }
    )
    outcomes = []
    with pytest.raises(RunError, match="a worker process died"):
        outcomes.extend(
            _run(
                monkeypatch,
                _plan("a", "b", k=2, serial_within_task=True),
                fake_pool,
                on_attempt_start=lambda task, n: outcomes.append((task.name, n)),
            )
        )
    assert outcomes[:2] == [("a", 1), ("b", 1)]


def test_an_interrupt_ends_the_workers(monkeypatch):
    """Even in the middle of the attempts they are at."""
    process = mp.get_context("spawn").Process(target=signal.pause)

    def interrupt(task, attempt_n):
        process.start()
        raise KeyboardInterrupt

    fake_pool = _FakePool({})
    handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        list(
            _run(monkeypatch, _plan("a"), fake_pool, on_attempt_start=interrupt),
        )
    process.join(timeout=20)
    assert process.exitcode == -signal.SIGTERM
    assert fake_pool.shut_down
    # Another one must not break off the wait for them.
    assert fake_pool.sigint_handler == signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) == handler


class _StartingWorker:
    """Is not there yet for the first of the signals."""

    signals = 0

    def terminate(self):
        self.signals += 1

    def join(self, timeout):
        pass

    def is_alive(self):
        return self.signals < 2


@pytest.mark.skipif(os.name == "nt", reason="ends the process of a real worker")
def test_a_worker_that_misses_the_signal_gets_another():
    workers = {_StartingWorker(), _StartingWorker()}
    pool._end_workers(workers)
    assert [worker.signals for worker in workers] == [2, 2]


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_worker_is_ended_however_early():
    """With a handler for the signal in this process, as `main` installs."""
    handler = signal.signal(signal.SIGTERM, lambda signum, frame: None)
    try:
        workers = {
            mp.get_context("spawn").Process(target=signal.pause) for _ in range(5)
        }
        for worker in workers:
            worker.start()
        pool._end_workers(workers)
    finally:
        signal.signal(signal.SIGTERM, handler)
    assert {worker.exitcode for worker in workers} == {-signal.SIGTERM}


class _Exit(BaseException):
    pass


@pytest.fixture
def exits(monkeypatch) -> list:
    """What a worker does on its way out."""
    events: list = []

    def leave(code):
        events.append(code)
        raise _Exit

    monkeypatch.setattr(
        pool, "stop_running_harnesses", lambda grace: events.append(f"grace {grace}")
    )
    monkeypatch.setattr("agent_exam.pool.os._exit", leave)
    return events


def test_a_signalled_worker_takes_its_harness_along(monkeypatch, exits):
    handlers = {}
    run, task = object(), object()
    monkeypatch.setattr("agent_exam.pool.signal.signal", handlers.__setitem__)
    monkeypatch.setattr(pool, "_WORKER_RUN", None)
    monkeypatch.setattr(
        pool, "_execute_attempt", lambda run, task, attempt_n: (run, task, attempt_n)
    )

    pool._start_worker(run, {}, {})

    assert pool._worker_entry(task, 2) == (run, task, 2)
    with pytest.raises(_Exit):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert exits == ["grace 2.0", 143]

    pool._start_worker(run, {}, {})
    with pytest.raises(_Exit):
        handlers[signal.SIGINT](signal.SIGINT, None)
    # The main process, interrupted as well, ends its workers next.
    assert handlers[signal.SIGTERM] == signal.SIG_IGN
    # But the user can get impatient.
    with pytest.raises(_Exit):
        handlers[signal.SIGINT](signal.SIGINT, None)
    assert exits[2:] == ["grace 2.0", 130, "grace 0", 130]


def test_a_worker_leaves_when_the_main_process_is_gone(monkeypatch):
    """Through its main thread, or that would start the next attempt while the
    harness is being stopped."""
    events = []
    parent = SimpleNamespace(join=lambda: events.append("parent gone"))
    monkeypatch.setattr("agent_exam.pool.mp.parent_process", lambda: parent)
    monkeypatch.setattr(
        "agent_exam.pool.signal.pthread_kill", lambda *args: events.append(args)
    )
    pool._exit_with_parent()
    assert events == ["parent gone", (threading.main_thread().ident, signal.SIGTERM)]
