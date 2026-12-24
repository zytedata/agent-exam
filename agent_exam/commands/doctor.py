"""`agent-exam doctor` — preflight checks.

Intended as the first command a dev runs after install, and the one to
re-run when "it used to work" turns into "something broke". Two groups
of checks:

- **Framework side** (always run): project root, config parses, evals
  dir exists + writable.
- **Provider side**: preflight checks of the harness under evaluation, and of
  the one the judge runs on when that is another, plus a real round-trip
  through each to verify auth, the judge model and the full stream pipeline.
  Costs a fraction of a cent; skip with ``--no-llm``.

Exit codes: 0 all-OK, 2 any FAIL. WARN is informational.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import click

from ..config import Config, find_project_root, load_config
from ..errors import UsageError
from ..hooks import call_pre_run_hook
from ..judge import build_judge_call
from ..judge.format_trajectory import final_output_text
from ..mcp import preflight as mcp_preflight
from ..mcp import tool_inventory
from ..providers import get_provider
from ..providers.skill_staging import discover_skills
from ..schemas import CheckResult
from ..tasks import list_suites, load_suite, load_suite_config
from ..validation import (
    check_trigger_tools,
    skills_named,
    trigger_servers,
    validate_suite,
)
from ._format import fmt_cost

if TYPE_CHECKING:
    from ..providers.base import Provider
    from ..tasks import SuiteConfig, Task


def run(no_llm: bool = False, provider: str | None = None) -> int:
    results: list[CheckResult] = []

    cfg = _discover(results)
    if cfg is not None:
        effective_provider = provider or cfg.default_harness
        results.extend(_framework_checks(cfg, effective_provider))

        hook_checks, cfg, hook_supplied_skills_dirs = _pre_run_hook_check(
            cfg, effective_provider
        )
        results.extend(hook_checks)
        results.extend(_skills_dirs_check(cfg, hook_supplied_skills_dirs))
        if cfg.skills_dirs is None and cfg.mcp_servers:
            # As in a run: none are staged, so none can clash with global ones.
            cfg = cfg.model_copy(update={"skills_dirs": []})

        results.extend(_suite_checks(cfg))
        results.extend(_provider_checks(cfg, effective_provider))
        if not no_llm:
            results.extend(_round_trip_checks(cfg, effective_provider))

    _render(results)

    if any(r.status == "FAIL" for r in results):
        return 2
    return 0


def _discover(results: list[CheckResult]) -> Config | None:
    try:
        root = find_project_root()
        results.append(CheckResult(name="project root", status="OK", hint=str(root)))
    except UsageError as exc:
        results.append(
            CheckResult(
                name="project root",
                status="FAIL",
                hint=str(exc),
            )
        )
        return None

    try:
        cfg = load_config(root)
        results.append(
            CheckResult(
                name="config",
                status="OK",
                hint=f"evals_dir={cfg.evals_dir.relative_to(root)}",
            )
        )
    except Exception as exc:
        results.append(
            CheckResult(
                name="config",
                status="FAIL",
                hint=f"{type(exc).__name__}: {exc}",
            )
        )
        return None

    return cfg


def _framework_checks(cfg: Config, provider_name: str) -> list[CheckResult]:
    checks: list[CheckResult] = []

    if not cfg.evals_dir.is_dir():
        checks.append(
            CheckResult(
                name="evals dir",
                status="FAIL",
                hint=f"{cfg.evals_dir} missing — run 'uv run agent-exam <suite>' from the project root",
            )
        )
        return checks
    checks.append(
        CheckResult(
            name="evals dir",
            status="OK",
            hint=str(cfg.evals_dir),
        )
    )

    runs_dir = cfg.evals_dir / "runs"
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
        probe = runs_dir / ".doctor-probe"
        probe.write_text("x")
        probe.unlink()
        checks.append(
            CheckResult(name="runs dir writable", status="OK", hint=str(runs_dir))
        )
    except OSError as exc:
        checks.append(
            CheckResult(
                name="runs dir writable",
                status="FAIL",
                hint=f"{runs_dir}: {exc}",
            )
        )

    # Config-yaml must declare the default provider.
    if cfg.default_harness not in cfg.providers:
        checks.append(
            CheckResult(
                name="default harness configured",
                status="WARN",
                hint=f"default_harness={cfg.default_harness} has no providers.{cfg.default_harness} block",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="default harness configured",
                status="OK",
                hint=cfg.default_harness,
            )
        )

    judge_provider_name = cfg.judge.provider or provider_name
    provider_cfg = cfg.provider(judge_provider_name)
    omitted_model_label = _omitted_model_label(judge_provider_name)
    # Judge model configured (soft: some providers can omit --model, but
    # eval scoring should not depend on a developer's local harness default).
    judge_model = cfg.judge.model or provider_cfg.judge_model
    unset = f"judge.model and providers.{judge_provider_name}.judge_model unset"
    if not judge_model:
        if provider_cfg.default_model:
            hint = (
                f"{unset} — judge calls will use "
                f"default_model={provider_cfg.default_model}"
            )
        elif omitted_model_label:
            hint = (
                f"{unset} — judge calls will use {omitted_model_label}; set "
                "judge.model for stable results"
            )
        else:
            hint = (
                f"{unset} and no default_model configured — judge assertions "
                "may fail or use harness defaults"
            )
        checks.append(
            CheckResult(
                name="judge model configured",
                status="WARN",
                hint=hint,
            )
        )
    else:
        checks.append(
            CheckResult(
                name="judge model configured",
                status="OK",
                hint=judge_model,
            )
        )

    return checks


def _suite_checks(cfg: Config) -> list[CheckResult]:
    """Static validation of every suite — tasks parse, referenced
    fixtures exist — then the one check that needs the servers: the tools
    the trigger tasks target exist. Shares both with the runner (which
    fails fast on any FAIL before spending tokens).
    """
    results: list[CheckResult] = []
    loaded: dict[str, list] = {}
    for suite in list_suites(cfg.evals_dir):
        results.extend(validate_suite(cfg, suite))
        try:
            loaded[suite] = load_suite(cfg.evals_dir, suite)
        except UsageError:
            continue  # reported by validate_suite above
    results.extend(_trigger_tool_checks(cfg, loaded))
    return results


def _trigger_tool_checks(cfg: Config, loaded: dict[str, list]) -> list[CheckResult]:
    """Ask the servers the trigger tasks attach for their tools, once for
    all suites, and check every target against the listings. A server that
    cannot be asked is a WARN — the connection checks say what is wrong
    with it — and the targets it might serve go unchecked.
    """
    servers: set[str] = set()
    for tasks in loaded.values():
        servers |= trigger_servers(cfg, tasks)
    inventory = tool_inventory(cfg, servers)
    results: list[CheckResult] = []
    if inventory.errors:
        results.append(
            CheckResult(
                name="mcp tool listings",
                status="WARN",
                hint="trigger tool names not checked against: "
                + "; ".join(
                    f"{name} ({error})"
                    for name, error in sorted(inventory.errors.items())
                ),
            )
        )
    for suite, tasks in loaded.items():
        results.extend(check_trigger_tools(suite, cfg, tasks, inventory))
    return results


def _provider_checks(cfg: Config, provider_name: str) -> list[CheckResult]:
    checks: list[CheckResult] = []
    for name in dict.fromkeys([provider_name, cfg.judge.provider or provider_name]):
        try:
            provider = get_provider(name)
        except UsageError as exc:
            checks.append(
                CheckResult(name=f"{name} provider", status="FAIL", hint=str(exc))
            )
            continue
        checks.extend(provider.preflight(cfg))
        if name == provider_name:
            checks.extend(mcp_preflight(cfg, provider))
    return checks


def _provider_or_none(provider_name: str) -> Provider | None:
    try:
        return get_provider(provider_name)
    except UsageError:
        return None


def _omitted_model_label(provider_name: str) -> str | None:
    provider = _provider_or_none(provider_name)
    return provider.omitted_model_label if provider is not None else None


def _round_trip_checks(cfg: Config, provider_name: str) -> list[CheckResult]:
    """Send a real prompt through the harness under evaluation and through the
    judge, in one go when the judge runs on that same harness.
    """
    harness = _provider_or_none(provider_name)
    if harness is None or _provider_or_none(cfg.judge.provider or harness.name) is None:
        return []  # `_provider_checks` has failed it already
    judge = build_judge_call(cfg, harness)
    if judge.provider.name == harness.name:
        return _round_trip_check(cfg, harness, judge.judge_model)
    provider_cfg = cfg.provider(harness.name)
    model = provider_cfg.resolve_model(
        provider_cfg.default_model or provider_cfg.judge_model or ""
    )
    return [
        *_round_trip_check(cfg, harness, model),
        *_round_trip_check(cfg, judge.provider, judge.judge_model, as_judge=True),
    ]


def _round_trip_check(
    cfg: Config, provider: Provider, model: str, *, as_judge: bool = False
) -> list[CheckResult]:
    """Spawn a real provider round-trip to verify auth + stream pipeline end-to-end.

    *as_judge* leaves out what only the agent under evaluation gets, the MCP
    servers, and the checks on its session.
    """
    provider_cfg = cfg.provider(provider.name)
    name = f"{provider.name} {'judge ' if as_judge else ''}round-trip"
    if not model and not provider.omitted_model_label:
        return [
            CheckResult(
                name=name,
                status="WARN",
                hint=(
                    f"no default_model or judge_model under providers.{provider.name} "
                    "— skipping round-trip probe"
                ),
            )
        ]

    with tempfile.TemporaryDirectory(prefix="agent-exam-doctor-") as tmp:
        # Laid out like an attempt: the cwd is a directory of its own under a
        # tmp root, and whatever a provider stages beside it — an MCP config,
        # a raw stream — is a sibling rather than something the agent sees.
        cwd = Path(tmp) / "cwd"
        cwd.mkdir()
        try:
            # Attach the configured servers so the probe's own session
            # reports whether each one connects — the cheapest place to
            # catch a server that dies on startup.
            probe_options = {"extra_args": list(provider_cfg.extra_args)}
            if not as_judge:
                probe_options["permission_mode"] = provider_cfg.permission_mode
                if cfg.mcp_servers:
                    probe_options.update(provider.stage_mcp_config(Path(tmp), cfg))
            result = provider.invoke(
                prompt="Respond with just the two characters: ok",
                model=model,
                cwd=cwd,
                provider_options=probe_options,
                stop_on_first_trigger=False,
                timeout_seconds=60,
            )
        except Exception as exc:
            return [
                CheckResult(
                    name=name,
                    status="FAIL",
                    hint=f"{type(exc).__name__}: {exc}",
                )
            ]

    replied = bool(final_output_text(result.trajectory).strip())
    model_label = model or provider.omitted_model_label
    return [
        CheckResult(
            name=name,
            status="OK" if replied else "FAIL",
            hint=(
                ("" if replied else "the harness ended without a reply; ")
                + f"{result.metrics.turn_count} turns, "
                f"wall {result.metrics.wall_time_seconds:.2f}s, "
                f"cost {fmt_cost(result.metrics.cost_usd)}, "
                f"model={model_label}"
            ),
        ),
        *([] if as_judge else provider.probe_checks(result, cfg)),
    ]


def _pre_run_hook_check(
    cfg: Config, provider_name: str
) -> tuple[list[CheckResult], Config, bool]:
    """Invoke the project's pre_run_hook (if configured) and surface
    success/failure as a doctor check. On success, fold the hook's
    `skills_dirs` into cfg so downstream checks see the built skills.

    Returns (checks, possibly-updated cfg, hook_supplied_skills_dirs).
    The boolean records whether the hook actually returned skills_dirs,
    so `_skills_dirs_check` can later tell an empty build (hook gave dirs
    but they contain no SKILL.md → FAIL) from a hook that legitimately
    returned nothing / no hook at all (→ WARN).
    """
    if not cfg.pre_run_hook:
        return (
            [CheckResult(name="pre-run hook", status="OK", hint="not configured")],
            cfg,
            False,
        )

    try:
        result = call_pre_run_hook(cfg, provider_name)
    except Exception as exc:
        return (
            [
                CheckResult(
                    name="pre-run hook",
                    status="FAIL",
                    hint=f"cannot run hook: {type(exc).__name__}: {exc}",
                )
            ],
            cfg,
            False,
        )

    if result is None or result.skills_dirs is None:
        return (
            [
                CheckResult(
                    name="pre-run hook",
                    status="OK",
                    hint=f"{cfg.pre_run_hook} returned no skills_dirs",
                )
            ],
            cfg,
            False,
        )

    # Honour an explicit local override — same rule the runner uses so
    # doctor and runner see the same effective skills_dirs.
    if not cfg._skills_dirs_locked:
        cfg = cfg.model_copy(update={"skills_dirs": result.skills_dirs})

    return (
        [
            CheckResult(
                name="pre-run hook",
                status="OK",
                hint=f"{cfg.pre_run_hook} → {len(result.skills_dirs)} dir(s)",
            )
        ],
        cfg,
        True,
    )


def _skills_named_by_suites(cfg: Config) -> list[str]:
    tasks: list[Task] = []
    suites: list[SuiteConfig] = []
    for suite in list_suites(cfg.evals_dir):
        # What cannot be loaded is reported by the suite checks.
        with contextlib.suppress(UsageError):
            suites.append(load_suite_config(cfg.evals_dir, suite))
            tasks.extend(load_suite(cfg.evals_dir, suite))
    return skills_named(tasks, suites)


def _skills_dirs_check(
    cfg: Config, hook_supplied_skills_dirs: bool
) -> list[CheckResult]:
    """Confirm skills_dirs is set and actually contains skills.

    If configured dirs contain no SKILL.md, FAIL only when those dirs
    came from the hook; otherwise WARN. A hook that returns no
    skills_dirs is not considered a failure here, and neither is having
    none next to MCP servers, unless there are tasks about a skill.
    """
    if cfg.mcp_servers and not cfg.skills_dirs and not hook_supplied_skills_dirs:
        # An explicit empty list is taken at its word, as the runner does.
        named = _skills_named_by_suites(cfg) if cfg.skills_dirs is None else []
        return [
            CheckResult(
                name="skills available",
                status="FAIL" if named else "OK",
                hint=(
                    f"skills_dirs not configured, but there are tasks about "
                    f"{', '.join(named)}"
                    if named
                    else "none; evaluating MCP servers only"
                ),
            )
        ]
    if cfg.skills_dirs is None:
        return [
            CheckResult(
                name="skills available",
                status="WARN",
                hint="skills_dirs not configured; set it in evals/config.yaml or return it from your pre_run_hook",
            )
        ]

    missing = [str(p) for p in cfg.skills_dirs if not p.is_dir()]
    if missing:
        return [
            CheckResult(
                name="skills available",
                status="FAIL",
                hint=f"missing skills_dirs: {', '.join(missing)}",
            )
        ]

    discovered = discover_skills(cfg.skills_dirs)
    if not discovered:
        status = "FAIL" if hook_supplied_skills_dirs else "WARN"
        return [
            CheckResult(
                name="skills available",
                status=status,
                hint=f"no SKILL.md found under {[str(p) for p in cfg.skills_dirs]}",
            )
        ]

    return [
        CheckResult(
            name="skills available",
            status="OK",
            hint=f"{len(discovered)} skills in {len(cfg.skills_dirs)} dir(s)",
        )
    ]


_COLOR = {"OK": "green", "WARN": "yellow", "FAIL": "red"}


def _render(results: list[CheckResult]) -> None:
    name_width = max((len(r.name) for r in results), default=0)
    for r in results:
        tag = click.style(f"[{r.status}]", fg=_COLOR.get(r.status))
        line = f"{tag}  {r.name.ljust(name_width)}"
        if r.hint:
            line += f"  {r.hint}"
        click.echo(line)

    fails = sum(1 for r in results if r.status == "FAIL")
    warns = sum(1 for r in results if r.status == "WARN")
    click.echo("")
    if fails:
        click.echo(
            click.style(f"{fails} FAIL, {warns} WARN, {len(results)} total", fg="red")
        )
    elif warns:
        click.echo(click.style(f"{warns} WARN, {len(results)} total", fg="yellow"))
    else:
        click.echo(click.style(f"all {len(results)} checks OK", fg="green"))
