from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from ..judge import call_judge
from ..schemas import AssertionResult, RunResult
from ._shared import JudgeConfigBase, judge_criterion

if TYPE_CHECKING:
    from pathlib import Path


class JudgeConfig(JudgeConfigBase):
    """`judge: <criterion>` or
    `judge: {criterion: ..., include_trajectory?: ..., pass_on?: [...]}`."""


def check(
    config: JudgeConfig,
    result: RunResult,
    cwd: Path,
    context=None,
) -> AssertionResult:
    if context is None or context.judge_call is None:
        return AssertionResult(
            pass_=False,
            reason="judge: no judge_call in scoring context "
            "(runner did not configure a judge)",
        )
    return judge_criterion(
        "judge", config, result, context, partial(call_judge, context.judge_call)
    )
