"""Configs and logic shared across multiple assertions."""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import (
    AfterValidator,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from .._models import _ScalarShorthandModel, _StrictModel
from ..judge import (
    build_prompt,
    format_trajectory,
    key_for,
    parse_verdict,
    verdict_passes,
)
from ..judge.cache import options_signature
from ..judge.format_trajectory import final_output_text
from ..mcp import is_mcp_tool_target, mcp_tool_target
from ..schemas import AssertionResult
from ..trajectory_walk import iter_tool_calls

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from ..schemas import RunResult, ToolCallBlock, Turn
    from ..scoring_context import ScoringContext


def _inside_cwd(path: str) -> str:
    pure = PurePath(path)
    if not pure.parts:
        raise ValueError("must name a file")
    if pure.anchor or ".." in pure.parts:
        raise ValueError("must be relative to the attempt's working directory")
    return path


CwdPath = Annotated[str, AfterValidator(_inside_cwd)]
"""Path of a file in the attempt's working directory, relative to it."""


class JudgeConfigBase(_ScalarShorthandModel):
    """Shared config for `judge` and `judge_agent`: a criterion plus
    optional `include_trajectory` / `pass_on`. Accepts the scalar
    shorthand `judge: <criterion>` and the full mapping form."""

    _shorthand_key: ClassVar[str] = "criterion"
    criterion: str
    # None: what `judge.include_trajectory` in the config says.
    include_trajectory: StrictBool | None = None
    pass_on: list[str] | None = Field(default=None, min_length=1)

    @field_validator("criterion")
    @classmethod
    def _non_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty or whitespace")
        return v

    @field_validator("pass_on")
    @classmethod
    def _no_empty_entries(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and not all(s.strip() for s in v):
            raise ValueError("entries must be non-empty strings")
        return v


def judge_criterion(
    name: str,
    config: JudgeConfigBase,
    result: RunResult,
    context: ScoringContext,
    ask: Callable[[str], str],
    *,
    environment: Sequence[str] = (),
) -> AssertionResult:
    """Have the judge decide on a criterion, unless it already did.

    *ask* sends the prompt. *environment* identifies what the judge can look
    at besides the prompt; a judge with any is told to inspect its working
    directory.
    """
    judge, cache = context.judge_call, context.judge_cache
    include_trajectory = config.include_trajectory
    if include_trajectory is None:
        include_trajectory = judge.include_trajectory
    prompt = build_prompt(
        config.criterion,
        final_output_text(result.trajectory),
        format_trajectory(result.trajectory) if include_trajectory else "",
        include_trajectory,
        inspect_cwd=bool(environment),
    )
    options_sig = options_signature(judge.provider_options)
    key = key_for(
        prompt,
        judge.provider.name,
        judge.judge_model,
        f"options={options_sig}",
        *environment,
    )
    cached = cache.get(key) if cache is not None else None
    if cached is not None:
        verdict, reasoning = cached["verdict"], cached.get("reasoning", "")
    else:
        verdict, reasoning = parse_verdict(ask(prompt))
        if verdict is None:
            # Not cached: asking again may well get an answer.
            verdict = "UNCLEAR"
        elif cache is not None:
            cache.put(key, config.criterion, verdict, reasoning)

    pass_on = config.pass_on or context.judge_pass_on or ["YES"]
    return AssertionResult(
        pass_=verdict_passes(verdict, pass_on),
        reason=f"{name} said {verdict}",
        details={
            "verdict": verdict,
            "reasoning": reasoning,
            "criterion": config.criterion,
            "cache": "miss" if cached is None else "hit",
        },
    )


class ArgumentMatcher(_StrictModel):
    """The mapping form of one entry under `arguments:`, for an expected
    value that is not a literal: `{equals_file: <path>}` or
    `{matches: <regex>}`."""

    equals_file: CwdPath | None = None
    matches: str | None = None

    @model_validator(mode="after")
    def _validate_expected(self) -> ArgumentMatcher:
        if (self.equals_file is None) == (self.matches is None):
            raise ValueError("needs exactly one of 'equals_file' or 'matches'")
        if self.matches is not None:
            try:
                re.compile(self.matches)
            except re.error as exc:
                raise ValueError(
                    f"invalid regex pattern {self.matches!r}: {exc}"
                ) from exc
        return self


class McpToolConfig(_ScalarShorthandModel):
    """Shared config for `first_mcp_tool`, `mcp_tool_called` and
    `mcp_tool_not_called`: `<assertion>: <tool>` or
    `<assertion>: {server: <server>, tool: <tool>, arguments: {...}}`.

    Without `server`, the tool counts on whichever server serves one.
    Each `arguments` entry is an expected literal, or an
    `ArgumentMatcher` mapping.
    """

    _shorthand_key: ClassVar[str] = "tool"
    server: str | None = Field(default=None, min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, str | int | float | bool | ArgumentMatcher] | None = None

    @property
    def target(self) -> str:
        return mcp_tool_target(self.tool, self.server)

    @property
    def label(self) -> str:
        return f"{self.server}/{self.tool}" if self.server else self.tool

    def calls(self, trajectory: list[Turn]) -> list[ToolCallBlock]:
        """Every call of the tool, subagents included."""
        target = self.target
        return [
            c for c in iter_tool_calls(trajectory) if is_mcp_tool_target(c.name, target)
        ]

    def missing_file(self, cwd: Path) -> str | None:
        """The first `equals_file` under `arguments` that *cwd* lacks."""
        for expected in (self.arguments or {}).values():
            if (
                isinstance(expected, ArgumentMatcher)
                and expected.equals_file
                and not (cwd / expected.equals_file).is_file()
            ):
                return expected.equals_file
        return None

    def mismatches(self, call: ToolCallBlock, cwd: Path) -> list[str]:
        """How each of *call*'s arguments departs from `arguments`, one entry
        per argument that does; empty when the call matches."""
        out = []
        for key, expected in (self.arguments or {}).items():
            if key not in call.input:
                out.append(f"{key} missing")
                continue
            actual = call.input[key]
            if isinstance(expected, ArgumentMatcher):
                if not isinstance(actual, str):
                    out.append(f"{key} is {type(actual).__name__}, not a string")
                elif expected.matches is not None:
                    if re.search(expected.matches, actual.strip()) is None:
                        out.append(
                            f"{key} is {_shown(actual)!r}, "
                            f"expected match for {expected.matches}"
                        )
                else:
                    wanted = (cwd / expected.equals_file).read_text(errors="replace")
                    if actual.strip() != wanted.strip():
                        out.append(
                            f"{key} is {len(actual)} chars, expected "
                            f"{len(wanted.strip())} ({expected.equals_file})"
                        )
            elif isinstance(expected, str):
                if not isinstance(actual, str) or actual.strip() != expected.strip():
                    out.append(f"{key} is {_shown(actual)!r}, expected {expected!r}")
            # Not `!=` alone, to which True and 1 are the same.
            elif actual != expected or isinstance(actual, bool) != isinstance(
                expected, bool
            ):
                out.append(f"{key} is {_shown(actual)!r}, expected {expected!r}")
        return out


def _shown(value: object) -> object:
    if isinstance(value, str) and len(value) > 200:
        return value[:200] + "…"
    return value
