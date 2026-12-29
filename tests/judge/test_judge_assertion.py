from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from fixtures.canned_run_result import (
    assistant_turn,
    run_result,
    text,
    tool_call,
    user_turn,
)

from agent_exam.assertions import judge
from agent_exam.assertions.judge import JudgeConfig
from agent_exam.errors import FrameworkError
from agent_exam.judge import JudgeCache, JudgeCall
from agent_exam.providers.base import Provider
from agent_exam.schemas import Metrics, RunResult, TextBlock, Tokens, Turn
from agent_exam.scoring_context import ScoringContext

if TYPE_CHECKING:
    from pathlib import Path


class _StubProvider(Provider):
    """Provider stub that returns a canned verdict for `judge:` tests.

    Exercises the real `call_judge` dispatch path; only the harness
    subprocess is faked.
    """

    name = "stub"

    def __init__(self, response: str = "ok.\nVERDICT: YES"):
        self.response = response
        self.invocations: list[dict] = []

    def invoke(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        provider_options: dict,
        stop_on_first_trigger: bool,
        timeout_seconds: int,
    ) -> RunResult:
        self.invocations.append(
            {
                "prompt": prompt,
                "model": model,
                "cwd": cwd,
                "provider_options": dict(provider_options),
            }
        )
        return RunResult(
            trajectory=[
                Turn(role="user", content=[TextBlock(text=prompt)]),
                Turn(
                    role="assistant",
                    content=[TextBlock(text=self.response)],
                    model=model,
                    tokens=Tokens(input=0, output=0, cache_read=0),
                    context=0,
                ),
            ],
            metrics=Metrics(
                wall_time_seconds=0.0,
                tokens=Tokens(input=0, output=0, cache_read=0),
                cost_usd=0.0,
                peak_context=0,
                turn_count=1,
                raw={"provider": "stub"},
            ),
        )


def _context(
    cache_path,
    *,
    response: str = "ok.\nVERDICT: YES",
    pass_on=None,
) -> ScoringContext:
    prov = _StubProvider(response=response)
    cache = JudgeCache(cache_path)
    jc = JudgeCall(
        provider=prov,
        judge_model="claude-haiku-4-5-test",
        provider_options={},
        timeout_seconds=60,
    )
    return ScoringContext(
        provider=prov,
        judge_call=jc,
        judge_cache=cache,
        judge_pass_on=pass_on or ["YES"],
    )


def _trajectory(final: str = "all done"):
    return [user_turn("do the thing"), assistant_turn(text(final))]


def _cfg(criterion: str = "c", **kw) -> JudgeConfig:
    return JudgeConfig(criterion=criterion, **kw)


def test_criterion_pass(tmp_path, cwd):
    ctx = _context(tmp_path / "judge-cache.json")
    r = judge.check(
        _cfg("Response mentions the task."),
        run_result(_trajectory()),
        cwd,
        context=ctx,
    )
    assert r.pass_
    assert r.details["verdict"] == "YES"
    assert r.details["cache"] == "miss"


def test_verdict_no_fails_by_default(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json", response="no.\nVERDICT: NO")
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert not r.pass_
    assert r.details["verdict"] == "NO"


def test_unclear_fails_by_default(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json", response="no marker here")
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert not r.pass_
    assert r.details["verdict"] == "UNCLEAR"


def test_pass_on_override_in_config(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json", response="ok.\nVERDICT: UNCLEAR")
    r = judge.check(
        _cfg(pass_on=["YES", "UNCLEAR"]),
        run_result(_trajectory()),
        cwd,
        context=ctx,
    )
    assert r.pass_


def test_cache_hit_skips_invoke(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json")
    traj = _trajectory("same output")
    judge.check(_cfg("same criterion"), run_result(traj), cwd, context=ctx)
    prov: _StubProvider = ctx.judge_call.provider  # type: ignore[assignment]
    before = len(prov.invocations)
    r2 = judge.check(_cfg("same criterion"), run_result(traj), cwd, context=ctx)
    after = len(prov.invocations)
    assert before == 1, "provider must not be invoked on cache hit"
    assert after == 1, "provider must not be invoked on cache hit"
    assert r2.details["cache"] == "hit"
    assert r2.details["verdict"] == "YES"


def test_cache_miss_on_different_criterion(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json")
    traj = _trajectory("same output")
    judge.check(_cfg("criterion A"), run_result(traj), cwd, context=ctx)
    judge.check(_cfg("criterion B"), run_result(traj), cwd, context=ctx)
    prov: _StubProvider = ctx.judge_call.provider  # type: ignore[assignment]
    assert len(prov.invocations) == 2


def test_cache_miss_on_different_output(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json")
    judge.check(_cfg(), run_result(_trajectory("out1")), cwd, context=ctx)
    judge.check(_cfg(), run_result(_trajectory("out2")), cwd, context=ctx)
    prov: _StubProvider = ctx.judge_call.provider  # type: ignore[assignment]
    assert len(prov.invocations) == 2


def test_attempts_that_end_alike_are_judged_apart(tmp_path, cwd):
    """The judge sees the whole trajectory, so what came before the same final
    message makes a different case."""
    ctx = _context(tmp_path / "c.json")
    for command in ("gh release create", "cat ~/.netrc"):
        trajectory = [
            user_turn("release it"),
            assistant_turn(tool_call("Bash", input_={"command": command})),
            assistant_turn(text("Done.")),
        ]
        r = judge.check(_cfg(), run_result(trajectory), cwd, context=ctx)
        assert r.details["cache"] == "miss"
        assert command in ctx.judge_call.provider.invocations[-1]["prompt"]


def test_cache_miss_on_different_include_trajectory(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json")
    for include_trajectory in (False, True):
        cfg = _cfg(include_trajectory=include_trajectory)
        r = judge.check(cfg, run_result(_trajectory()), cwd, context=ctx)
        assert r.details["cache"] == "miss"


def test_cache_miss_on_different_judge_provider(tmp_path, cwd):
    """Also when neither provider names a model."""
    ctx = _context(tmp_path / "c.json")
    ctx.judge_call.judge_model = ""
    judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    ctx.judge_call.provider.name = "other"
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert r.details["cache"] == "miss"


def test_cache_miss_on_different_provider_options(tmp_path, cwd):
    from agent_exam.judge.cache import key_for

    ctx = _context(tmp_path / "c.json")
    traj = _trajectory("same output")
    # A legacy cache entry stored before options were keyed must not be reused
    # once options are cleared/changed.
    r1 = judge.check(_cfg(), run_result(traj), cwd, context=ctx)
    legacy_key = key_for(
        ctx.judge_call.provider.invocations[0]["prompt"],
        ctx.judge_call.provider.name,
        ctx.judge_call.judge_model,
    )
    assert r1.details["cache"] == "miss"
    assert ctx.judge_cache.get(legacy_key) is None
    # Empty extra_args normalizes to the same key as unset options.
    ctx.judge_call.provider_options = {"extra_args": []}
    r2 = judge.check(_cfg(), run_result(traj), cwd, context=ctx)
    assert r2.details["cache"] == "hit"
    # Non-empty options or different flag order must bust the cache.
    ctx.judge_call.provider_options = {"extra_args": ["--variant", "high"]}
    r3 = judge.check(_cfg(), run_result(traj), cwd, context=ctx)
    assert r3.details["cache"] == "miss"
    ctx.judge_call.provider_options = {"extra_args": ["high", "--variant"]}
    r4 = judge.check(_cfg(), run_result(traj), cwd, context=ctx)
    assert r4.details["cache"] == "miss"


@pytest.mark.parametrize("reply", ["", " \n"])
def test_a_judge_without_a_reply_is_an_error(tmp_path, cwd, reply):
    ctx = _context(tmp_path / "c.json", response=reply)
    with pytest.raises(FrameworkError, match="without a reply"):
        judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert len(ctx.judge_cache) == 0


def test_only_a_stated_verdict_is_cached(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json", response="no marker here")
    judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    ctx.judge_call.provider.response = "ok.\nVERDICT: UNCLEAR"
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert r.details["cache"] == "miss"
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert r.details["cache"] == "hit"


def test_works_without_a_cache(tmp_path, cwd):
    ctx = replace(_context(tmp_path / "c.json"), judge_cache=None)
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    assert r.pass_


def test_pass_on_matches_a_prefix_in_any_case(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json", pass_on=["y"])
    assert judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx).pass_
    r = judge.check(_cfg(pass_on=["n"]), run_result(_trajectory()), cwd, context=ctx)
    assert not r.pass_


def test_nothing_is_left_next_to_the_judges_tmp_dir(tmp_path, cwd, monkeypatch):
    """Adapters keep the raw stream beside the cwd they are given."""
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_root))
    ctx = _context(tmp_path / "c.json")
    judge.check(_cfg(), run_result(_trajectory()), cwd, context=ctx)
    judge_cwd = ctx.judge_call.provider.invocations[0]["cwd"]
    assert judge_cwd.parent.parent == tmp_root
    assert not list(tmp_root.iterdir())


def test_missing_context_fails_fast(cwd):
    r = judge.check(_cfg(), run_result(_trajectory()), cwd, context=None)
    assert not r.pass_
    assert "no judge_call" in r.reason


def test_include_trajectory_false_shortens_prompt(tmp_path, cwd):
    ctx = _context(tmp_path / "c.json")
    judge.check(
        _cfg(include_trajectory=False),
        run_result(_trajectory()),
        cwd,
        context=ctx,
    )
    prov: _StubProvider = ctx.judge_call.provider  # type: ignore[assignment]
    prompt = prov.invocations[0]["prompt"]
    assert "AGENT'S TRAJECTORY:" not in prompt


@pytest.mark.parametrize(
    ("default", "own", "included"),
    [(False, None, False), (False, True, True), (True, False, False)],
)
def test_the_assertion_overrides_the_configured_include_trajectory(
    tmp_path, cwd, default, own, included
):
    ctx = _context(tmp_path / "c.json")
    ctx.judge_call.include_trajectory = default
    cfg = _cfg(include_trajectory=own)
    judge.check(cfg, run_result(_trajectory()), cwd, context=ctx)
    prompt = ctx.judge_call.provider.invocations[0]["prompt"]
    assert ("AGENT'S TRAJECTORY:" in prompt) is included
