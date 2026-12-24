from __future__ import annotations

import re
import subprocess
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from ..._models import _StrictModel
from ...config import McpHttpServer
from ...errors import (
    FrameworkError,
    RateLimitError,
    RateLimitExhausted,
    UsageError,
)
from ...mcp import render_mcp_json, resolve_servers
from ...schemas import CheckResult
from ..base import Provider
from ..child_env import build_child_env
from ..cli_run import raw_stream_path, run_cli, timeout_error
from .agent_dir import AGENT_DIR_VAR, developer_agent_dir, staged_agent_dir
from .skill_detect import SKILL_DIRS
from .stream_parser import StreamState, drain_stream
from .tool_names import ToolNames
from .transcripts import assistant_messages, build_run_result

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from ...errors import AgentExamError
    from ...schemas import RunResult

# A plan or a budget that is used up: another try soon after gets no further.
# The wordings are those pi goes by to not retry a request, in `utils/retry.js`
# of its `pi-ai` package, and a few alike.
_PLAN_EXHAUSTED_RE = re.compile(
    r"usage.?limit|quota exceeded|available balance|billing"
    r"|insufficient.(?:quota|balance|credits|funds)|out of (?:budget|credits)"
    r"|reached (?:your monthly|today's) .*?(?:allowance|limit)"
    r"|google ai ultra (?:allowance|plan)"
    # Z.ai has a code for it, and there is the status "Payment Required".
    r'|"code"\s*:\s*"?1308(?![0-9])|(?:^|\()402\b',
    re.IGNORECASE,
)
# Some providers mention quotas and billing in short-lived limits too.
_RETRY_SOON_RE = re.compile(
    r"(?:retry|try again) in (?:\d+m)?[\d.]+ ?(?:m?s|sec(?:ond)?s?)\b", re.IGNORECASE
)
_RATE_LIMIT_RE = re.compile(
    # The status may come after the name of the provider, but must not be part
    # of a longer number or id.
    r"(?<![a-z0-9])(?:429|529)(?![a-z0-9])"
    r"|rate.?limit|too many requests|overloaded|at capacity"
    r"|server_busy|servers are currently busy|experiencing high demand"
    r"|^throttling error:|rate increased too quickly",
    re.IGNORECASE,
)


class PiTaskConfig(_StrictModel):
    """The `pi:` block on a task YAML."""

    allowed_tools: list[str] | None = None


class PiProvider(Provider):
    name = "pi"
    skills_rel_path: ClassVar[str] = SKILL_DIRS[0]
    safe_judge_tools = ("read", "grep", "find", "ls")
    omitted_model_label = "Pi default model"
    task_config_model: ClassVar[type[BaseModel]] = PiTaskConfig
    # pi keeps a failed connection to itself in JSON mode: neither the event
    # stream nor stderr mentions it.
    reports_mcp_connections: ClassVar[bool] = False

    def task_options(
        self, task_cfg: PiTaskConfig | None, framework_cfg, task_kind: str
    ) -> dict:
        if task_cfg and task_cfg.allowed_tools is not None:
            return {"allowed_tools": list(task_cfg.allowed_tools)}
        return {}

    def judge_options(self) -> dict:
        return {"allowed_tools": [], "trust_cwd": False}

    def judge_agent_options(self) -> dict:
        return {**self.judge_options(), **super().judge_agent_options()}

    def invoke(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        provider_options: dict,
        stop_on_first_trigger: bool,
        timeout_seconds: int,
    ) -> RunResult:
        cwd = cwd.resolve()
        cmd = _build_cmd(model, cwd, provider_options)
        env = build_child_env(provider_options.get("env_overrides"))
        raw_path = raw_stream_path(cwd)

        state = StreamState(
            tool_names=ToolNames(
                provider_options.get("mcp_server_names") or (),
                provider_options.get("target_tool"),
            )
        )
        if stop_on_first_trigger:
            state.watch_for_trigger(provider_options)

        with staged_agent_dir(
            developer_agent_dir(env),
            provider_options.get("mcp_config_path"),
            parent=cwd.parent,
        ) as agent_dir:
            env[AGENT_DIR_VAR] = str(agent_dir)
            run = run_cli(
                cmd,
                cwd=cwd,
                env=env,
                state=state,
                drain_stdout=partial(drain_stream, state=state, raw_path=raw_path),
                timeout_seconds=timeout_seconds,
                # Over stdin, pi takes the prompt as it is, but for whitespace
                # around it. On the command line a leading `-` or `@` has a
                # meaning of its own.
                prompt=prompt,
            )

        load = partial(build_run_result, state, run.wall_time, prompt, raw_path)
        if run.timed_out:
            raise timeout_error(
                "pi", timeout_seconds, lambda: load() if state.events else None
            )
        if not run.cut_short:
            _raise_for_failure(run.returncode, state)
        return load()

    def stage_mcp_config(self, run_tmp_root: Path, cfg, servers=None) -> dict:
        """Render the servers as the :file:`mcp.json` of the attempt's agent
        directory."""
        selected = cfg.mcp_servers
        if servers is not None:
            selected = {name: selected[name] for name in servers}
        problems = self.validate_mcp_servers(selected)
        if problems:
            raise UsageError("; ".join(problems))
        resolved = resolve_servers(cfg, servers)
        if not resolved:
            return {}
        for server in resolved.values():
            for key in ("env", "headers"):
                if key in server:
                    server[key] = {k: _literal(v) for k, v in server[key].items()}
        return {
            "mcp_config_path": render_mcp_json(run_tmp_root, resolved),
            "mcp_server_names": sorted(resolved),
        }

    def validate_mcp_servers(self, servers: dict) -> list[str]:
        problems = [
            f"{name}: pi does not support `type: sse` servers"
            for name, server in servers.items()
            if isinstance(server, McpHttpServer) and server.type == "sse"
        ]
        by_namespace: dict[str, str] = {}
        for name in servers:
            other = by_namespace.setdefault(name.replace("-", "_"), name)
            if other != name:
                problems.append(
                    f"{name}: pi cannot tell it from {other}, since it treats "
                    "`-` and `_` in server names as the same character"
                )
        return problems

    def preflight(self, cfg=None) -> list[CheckResult]:
        return [_check_binary()]

    def probe_checks(self, probe_result, cfg=None) -> list[CheckResult]:
        """Say which model answered, which is news when none is configured."""
        return [
            CheckResult(name="pi probe model", status="OK", hint=probe_result.model)
        ]


def _build_cmd(model: str, cwd: Path, provider_options: dict) -> list[str]:
    # `--no-skills` leaves out the skills under the home directory; those of the
    # project are then named one directory at a time.
    cmd = ["pi", "--mode", "json", "--no-session", "--no-skills"]
    skill_dirs = []
    if provider_options.get("trust_cwd", True):
        # Trust the project files there, which pi would otherwise ask about.
        cmd.append("--approve")
        skill_dirs = [path for path in SKILL_DIRS if (cwd / path).is_dir()]
    else:
        # A judge looks at files that the agent it judges had control of. pi
        # would run the extensions among them and follow the instructions.
        cmd.extend(["--no-approve", "--no-context-files"])
    for path in skill_dirs:
        cmd.extend(["--skill", path])
    if model:
        cmd.extend(["--model", model])
    allowed = provider_options.get("allowed_tools")
    if allowed is not None:
        required = []
        if skill_dirs:
            required.append("read")
        if provider_options.get("mcp_server_names"):
            required.append("codemode")
        tools = _with_required_tools(allowed, required)
        cmd.extend(["--tools", ",".join(tools)] if tools else ["--no-tools"])
    cmd.extend(provider_options.get("extra_args") or [])
    return cmd


def _with_required_tools(allowed: list[str], required: list[str]) -> list[str]:
    """Add to *allowed* the tools an attempt cannot do without: the one that
    loads skills, and the one that MCP tools are called through.

    A list made only of ``+name`` and ``-name`` entries amends pi's default
    tools rather than replacing them, and a plain name would change that.
    """
    amends = bool(allowed) and all(tool.startswith(("+", "-")) for tool in allowed)
    named = {tool.lstrip("+") for tool in allowed}
    return allowed + [
        f"+{tool}" if amends else tool for tool in required if tool not in named
    ]


def _raise_for_failure(returncode: int, state: StreamState) -> None:
    """Raise if pi failed to run or to get an answer out of the model.

    pi exits with 0 even when the model request failed for good, so the last
    response has to be looked at too.
    """
    if returncode != 0:
        raise FrameworkError(
            f"pi exited with {returncode}. stderr tail:\n{state.stderr_text()}"
        )
    messages = assistant_messages(state.events)
    if not messages:
        raise FrameworkError(
            f"pi finished without a response. stderr tail:\n{state.stderr_text()}"
        )
    stop_reason = messages[-1].get("stopReason")
    if stop_reason in ("error", "aborted"):
        error = messages[-1].get("errorMessage") or f"request {stop_reason}"
        raise _failure_type(error)(
            f"pi could not get a response from the model: {error}"
        )


def _failure_type(error: str) -> type[AgentExamError]:
    """The error that a request that failed for good with *error* is."""
    if _RETRY_SOON_RE.search(error):
        return RateLimitError
    if _PLAN_EXHAUSTED_RE.search(error):
        return RateLimitExhausted
    if _RATE_LIMIT_RE.search(error):
        return RateLimitError
    return FrameworkError


def _literal(value: str) -> str:
    """Escape what pi would expand in an MCP server's *value*.

    References to variables are already resolved by this point, and what is
    left may be a secret with a ``$`` in it. A leading ``!`` would run the
    value as a shell command.
    """
    value = value.replace("$", "$$")
    return f"${value}" if value.startswith("!") else value


def _check_binary() -> CheckResult:
    name = "pi binary"
    try:
        out = subprocess.run(
            ["pi", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError:
        return CheckResult(name=name, status="FAIL", hint="pi not on PATH")
    if out.returncode != 0:
        return CheckResult(
            name=name, status="FAIL", hint=f"`pi --version` exited {out.returncode}"
        )
    return CheckResult(name=name, status="OK", hint=out.stdout.strip())
