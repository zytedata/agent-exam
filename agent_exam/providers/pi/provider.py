from __future__ import annotations

import re
import subprocess
import threading
import time
import uuid
from typing import TYPE_CHECKING, ClassVar

from ..._models import _StrictModel
from ...config import McpHttpServer
from ...errors import FrameworkError, ProviderTimeout, RateLimitError, UsageError
from ...mcp import render_mcp_json, resolve_servers
from ...ratelimit import with_retries
from ...schemas import CheckResult
from ..base import Provider
from ..child_env import build_child_env
from ..process_utils import feed_stdin, terminate_tree, wait_or_terminate
from .agent_dir import AGENT_DIR_VAR, developer_agent_dir, staged_agent_dir
from .skill_detect import SKILL_DIRS
from .stream_parser import StreamState, drain_stderr, drain_stream
from .tool_names import ToolNames
from .transcripts import assistant_messages, build_run_result

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from ...schemas import RunResult

_RATE_LIMIT_RE = re.compile(
    r"^(?:429|529)\b|rate.?limit|too many requests|overloaded", re.IGNORECASE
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
        if task_cfg and task_cfg.allowed_tools:
            return {"allowed_tools": list(task_cfg.allowed_tools)}
        return {}

    def invoke(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        provider_options: dict,
        stop_on_first_trigger: bool,
        timeout_seconds: int,
    ) -> RunResult:
        """Invoke with transparent rate-limit retry, on top of the few quick
        retries pi does itself."""
        return with_retries(
            lambda: self._invoke_once(
                prompt,
                model,
                cwd,
                provider_options,
                stop_on_first_trigger,
                timeout_seconds,
            )
        )

    def _invoke_once(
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

        raw_dir = cwd.parent / ".raw_streams" / cwd.name
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / f"stream_{uuid.uuid4().hex[:8]}.jsonl"

        target_tool = provider_options.get("target_tool")
        state = StreamState(
            tool_names=ToolNames(
                provider_options.get("mcp_server_names") or (), target_tool
            ),
            skill_detection_enabled=stop_on_first_trigger,
            target_tool=target_tool,
            negative_trigger_mode=bool(provider_options.get("negative_trigger")),
        )

        with staged_agent_dir(
            developer_agent_dir(env), provider_options.get("mcp_config_path")
        ) as agent_dir:
            env[AGENT_DIR_VAR] = str(agent_dir)
            started = time.time()
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(cwd),
                env=env,
                start_new_session=True,
            )
            threads = [
                threading.Thread(target=target, args=args, daemon=True)
                for target, args in (
                    # Over stdin, pi takes the prompt as it is. On the command
                    # line a leading `-` or `@` has a meaning of its own.
                    (feed_stdin, (process, prompt)),
                    (drain_stream, (process.stdout, state, raw_path)),
                    (drain_stderr, (process.stderr, state)),
                )
            ]
            for thread in threads:
                thread.start()

            cut_short = False
            if stop_on_first_trigger:
                cut_short, timed_out = _wait_for_trigger(
                    process, state, timeout_seconds
                )
            else:
                timed_out = wait_or_terminate(process, timeout_seconds)
            wall_time = time.time() - started
            for thread in threads:
                thread.join(timeout=5)

        if timed_out:
            partial = None
            if state.events:
                partial = build_run_result(state, wall_time, prompt, raw_path)
            raise ProviderTimeout(
                f"pi timed out after {timeout_seconds}s", partial_run_result=partial
            )
        if not cut_short:
            _raise_for_failure(process.returncode, state)
        return build_run_result(state, wall_time, prompt, raw_path)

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

    def pre_run_warnings(self, cfg=None) -> list[CheckResult]:
        # Nothing of the developer's own setup reaches a run: see
        # `staged_agent_dir`.
        return []


def _build_cmd(model: str, cwd: Path, provider_options: dict) -> list[str]:
    # `--approve` trusts the project files in the attempt's cwd, which pi
    # would otherwise ask about. `--no-skills` leaves out the skills under the
    # home directory; those of the project are then named one directory at a
    # time.
    cmd = ["pi", "--mode", "json", "--no-session", "--approve", "--no-skills"]
    skill_dirs = [path for path in SKILL_DIRS if (cwd / path).is_dir()]
    for path in skill_dirs:
        cmd.extend(["--skill", path])
    if model:
        cmd.extend(["--model", model])
    allowed = list(provider_options.get("allowed_tools") or [])
    if allowed:
        required = []
        if skill_dirs:
            required.append("read")
        if provider_options.get("mcp_server_names"):
            required.append("codemode")
        cmd.extend(["--tools", ",".join(_with_required_tools(allowed, required))])
    cmd.extend(provider_options.get("extra_args") or [])
    return cmd


def _with_required_tools(allowed: list[str], required: list[str]) -> list[str]:
    """Add to *allowed* the tools an attempt cannot do without: the one that
    loads skills, and the one that MCP tools are called through.

    A list made only of ``+name`` and ``-name`` entries amends pi's default
    tools rather than replacing them, and a plain name would change that.
    """
    amends = all(tool.startswith(("+", "-")) for tool in allowed)
    named = {tool.lstrip("+") for tool in allowed}
    return allowed + [
        f"+{tool}" if amends else tool for tool in required if tool not in named
    ]


def _wait_for_trigger(
    process: subprocess.Popen, state: StreamState, timeout_seconds: int
) -> tuple[bool, bool]:
    """Wait for the trigger to settle, pi to exit, or the time to run out.

    Returns ``(cut_short, timed_out)``.
    """
    deadline = time.time() + timeout_seconds
    try:
        while process.poll() is None:
            if state.kill_signal.wait(timeout=0.05):
                terminate_tree(process, sigterm_timeout=1.0)
                return True, False
            if time.time() >= deadline:
                terminate_tree(process)
                return False, True
    except BaseException:
        terminate_tree(process, sigterm_timeout=0)
        raise
    return False, False


def _raise_for_failure(returncode: int, state: StreamState) -> None:
    """Raise if pi failed to run or to get an answer out of the model.

    pi exits with 0 even when the model request failed for good, so the last
    response has to be looked at too.
    """
    stderr = bytes(state.stderr_tail).decode("utf-8", errors="replace").strip()
    if returncode != 0:
        raise FrameworkError(
            f"pi exited with {returncode}. stderr tail:\n{stderr[-1024:]}"
        )
    messages = assistant_messages(state.events)
    if not messages:
        raise FrameworkError(
            f"pi finished without a response. stderr tail:\n{stderr[-1024:]}"
        )
    if messages[-1].get("stopReason") == "error":
        error = messages[-1].get("errorMessage") or "no detail"
        error_type = RateLimitError if _RATE_LIMIT_RE.search(error) else FrameworkError
        raise error_type(f"pi could not get a response from the model: {error}")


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
