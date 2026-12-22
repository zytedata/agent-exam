"""Small run directories, as `agent-exam run` leaves them on disk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent_exam.artifacts import RunPaths
from agent_exam.serde import write_json

if TYPE_CHECKING:
    from pathlib import Path


def entry(
    task: str = "t",
    attempt: int = 1,
    verdict: str = "pass",
    *assertions: dict,
    suite: str = "s",
    **extra: Any,
) -> dict:
    """An attempt in a report."""
    return {
        "suite": suite,
        "task": task,
        "attempt": attempt,
        "verdict": verdict,
        "assertions": list(assertions),
        **extra,
    }


def assertion(type_: str, config: object, passed: bool = True, **extra: Any) -> dict:
    return {
        "type": type_,
        "config": config,
        "pass": passed,
        "reason": "",
        "details": {},
        **extra,
    }


def write_report(evals_dir: Path, run_id: str, timestamp: str, *entries: dict) -> Path:
    path = RunPaths(evals_dir, run_id).report_file(timestamp)
    write_json(path, {"schema_version": 1, "scope": None, "attempts": entries})
    return path


def write_attempt(
    evals_dir: Path,
    run_id: str,
    task: str = "t",
    attempt: int = 1,
    *,
    suite: str = "s",
    provider: str = "claude_code",
    model: str | None = "haiku",
    cost: float | None = 0.01,
    wall: float = 10.0,
    ctx: int = 1000,
    prompt: str = "do the thing",
    sent_prompt: str | None = None,
    output: str = "Done.",
    tool_calls: tuple[dict, ...] = (),
    **extra: Any,
) -> Path:
    """The archive of one attempt; *extra* goes into its attempt.json.

    *prompt* is what the harness recorded. An archive from before attempt.json
    had the prompt is the default, for one that has it pass `sent_prompt`.
    """
    if sent_prompt is not None:
        extra["prompt"] = sent_prompt
    paths = RunPaths(evals_dir, run_id)
    write_json(
        paths.attempt_json(suite, task, attempt),
        {
            "provider": provider,
            "model": model,
            "metrics": {
                "cost_usd": cost,
                "wall_time_seconds": wall,
                "peak_context": ctx,
                "n_tool_calls": len(tool_calls),
            },
            **extra,
        },
    )
    calls = [{"type": "tool_call", **call} for call in tool_calls]
    write_json(
        paths.trajectory_json(suite, task, attempt),
        {
            "turns": [
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {
                    "role": "assistant",
                    "content": [*calls, {"type": "text", "text": output}],
                },
            ]
        },
    )
    cwd = paths.attempt_cwd(suite, task, attempt)
    cwd.mkdir(exist_ok=True)
    return cwd


def write_run(
    evals_dir: Path,
    run_id: str,
    *entries: dict,
    mode: str = "run",
    provider: str = "claude_code",
    incomplete: dict | None = None,
    **attempt: Any,
) -> RunPaths:
    """A finished run with *entries* in its report, named for the run's own
    timestamp. Each has an archive that *attempt* describes.
    """
    paths = RunPaths(evals_dir, run_id)
    write_json(
        paths.run_json,
        {
            "schema_version": 1,
            "run_id": run_id,
            "run_mode": mode,
            "started_at": "2026-04-23T14:00:00Z",
            "finished_at": "2026-04-23T14:00:30Z",
            "incomplete": incomplete,
            "config": {"provider": provider, "models": [attempt.get("model", "haiku")]},
        },
    )
    write_report(evals_dir, run_id, run_id.removeprefix("run-") + "00", *entries)
    for e in entries:
        write_attempt(
            evals_dir,
            run_id,
            e["task"],
            e["attempt"],
            suite=e["suite"],
            provider=provider,
            **attempt,
        )
    return paths
