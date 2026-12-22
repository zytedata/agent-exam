from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from ..judge import call_judge_agent, tools_signature
from ..schemas import AssertionResult, RunResult
from ._shared import JudgeConfigBase, judge_criterion

if TYPE_CHECKING:
    from pathlib import Path


class JudgeAgentConfig(JudgeConfigBase):
    """`judge_agent: <criterion>` or
    `judge_agent: {criterion: ..., include_trajectory?: ..., pass_on?: [...]}`.

    Same config shape as `judge`; the difference is the runtime — the
    judge runs against the attempt's archived cwd with read-only file
    tools available."""


def check(
    config: JudgeAgentConfig,
    result: RunResult,
    cwd: Path,
    context=None,
) -> AssertionResult:
    """Agentic judge — same config shape as the plain ``judge`` assertion
    but the judge runs against the attempt's archived cwd with read-only
    file tools available, so it can verify criteria that depend on the
    artifacts the skill produced.

    A cached verdict holds, on top of what it does for ``judge``, for as
    long as the content of the cwd and the toolset are the same.
    """
    if context is None or context.judge_call is None:
        return AssertionResult(
            pass_=False,
            reason="judge_agent: no judge_call in scoring context "
            "(runner did not configure a judge)",
        )

    provider = context.judge_call.provider
    if not provider.safe_judge_tools:
        return AssertionResult(
            pass_=False,
            reason=(
                f"judge_agent: provider {provider.name!r} has no "
                "safe_judge_tools configured"
            ),
        )

    return judge_criterion(
        "judge_agent",
        config,
        result,
        context,
        partial(call_judge_agent, context.judge_call, attempt_cwd=cwd),
        environment=(
            context.cwd_hash_for(cwd),
            tools_signature(provider.safe_judge_tools),
        ),
    )
