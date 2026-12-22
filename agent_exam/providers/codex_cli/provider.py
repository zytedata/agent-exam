from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, field_validator

from ..._models import _StrictModel
from ...config import McpHttpServer
from ...errors import FrameworkError, UsageError
from ...mcp import resolve_servers
from ...schemas import CheckResult, RunResult
from ..base import Provider
from ..child_env import build_child_env
from ..harness_run import raw_stream_path, run_harness, timeout_error
from .hermetic_skills import stage_skills_into
from .paths import codex_home
from .stream_parser import (
    StreamState,
    drain_stream,
    stream_error_messages,
    strip_path_alias_warning,
)
from .transcripts import build_run_result, find_session_explicit_skill_invocation

SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]
RuleDecision = Literal["allow", "prompt", "forbidden"]


class CodexCliPrefixRule(_StrictModel):
    pattern: list[str | list[str]]
    decision: RuleDecision = "allow"
    justification: str | None = None

    @field_validator("pattern")
    @classmethod
    def _validate_pattern(cls, value: list[str | list[str]]) -> list[str | list[str]]:
        if not value:
            raise ValueError("must not be empty")
        for item in value:
            if isinstance(item, str):
                if not item:
                    raise ValueError("pattern tokens must not be empty")
                continue
            if not item:
                raise ValueError("pattern alternatives must not be empty")
            if not all(isinstance(alt, str) and alt for alt in item):
                raise ValueError("pattern alternatives must be non-empty strings")
        return value


class CodexCliTaskConfig(_StrictModel):
    """The `codex_cli:` block on a task YAML."""

    sandbox: SandboxMode | None = None
    network_access: bool | None = None
    writable_roots: list[str] | None = None
    prefix_rules: list[CodexCliPrefixRule] | None = None


class CodexCliProvider(Provider):
    name = "codex_cli"
    safe_judge_tools = ("command_execution",)
    omitted_model_label = "Codex CLI default model"
    task_config_model: ClassVar[type[BaseModel]] = CodexCliTaskConfig
    # `codex exec --json`'s event stream has no session-level event for MCP
    # server startup/connection status (only per-call `mcp_tool_call` items
    # once the agent actually invokes one) — see `Provider.reports_mcp_connections`.
    reports_mcp_connections: ClassVar[bool] = False

    def task_options(
        self, task_cfg: CodexCliTaskConfig | None, framework_cfg, task_kind: str
    ) -> dict:
        opts: dict = {
            "sandbox": "workspace-write",
            "ask_for_approval": "never",
            "ignore_user_config": True,
            "ignore_rules": True,
        }
        if framework_cfg.extra_args:
            opts["extra_args"] = list(framework_cfg.extra_args)
        if framework_cfg.writable_roots:
            opts["writable_roots"] = list(framework_cfg.writable_roots)
        if framework_cfg.network_access is not None:
            opts["network_access"] = framework_cfg.network_access
        if task_cfg is not None:
            for key in ("sandbox", "network_access", "writable_roots"):
                value = getattr(task_cfg, key)
                if value is not None:
                    opts[key] = value
            if task_cfg.prefix_rules is not None:
                opts["prefix_rules"] = [
                    rule.model_dump(exclude_none=True) for rule in task_cfg.prefix_rules
                ]
        return opts

    def invoke(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        provider_options: dict,
        stop_on_first_trigger: bool,
        timeout_seconds: int,
    ) -> RunResult:
        provider_options = self._prepare_prefix_rules(cwd, provider_options)
        cmd = self._build_cmd(prompt, model, cwd, provider_options)
        env_overrides = provider_options.get("env_overrides")
        staged_home = provider_options.get("codex_home")
        if staged_home:
            # Wins over a task's own `env: {CODEX_HOME: ...}`: that staged
            # home is where `stage_mcp_config` just wrote the MCP config,
            # and it's what makes `--ignore-user-config` skippable below.
            env_overrides = {**(env_overrides or {}), "CODEX_HOME": staged_home}
        env = build_child_env(env_overrides)

        cwd = cwd.resolve()
        raw_path = raw_stream_path(cwd)
        state = StreamState()
        if stop_on_first_trigger:
            state.watch_for_trigger(provider_options)
        run = run_harness(
            cmd,
            cwd=cwd,
            env=env,
            state=state,
            drain_stdout=partial(drain_stream, state=state, raw_path=raw_path),
            timeout_seconds=timeout_seconds,
            poll=partial(_poll_session_for_skill, state, env),
        )
        load = partial(
            build_run_result,
            state,
            wall_time_seconds=run.wall_time,
            stream_detected_skill=state.detected_skill,
            stream_detected_tool=state.detected_tool,
            raw_transcript_path=raw_path,
            user_prompt=prompt,
            model=model,
            env=env,
        )
        if run.timed_out:
            raise timeout_error("codex exec", timeout_seconds, load)
        if run.failed:
            # The reason for a fatal exit (auth failure, usage limit, …)
            # arrives as error events on the JSON stream; stderr is
            # typically just noise. Quote the stream errors, and rescue
            # the raw stream out of the run tmp root — the runner deletes
            # that tree on abort, which would destroy the only evidence.
            stream_errors = "; ".join(stream_error_messages(state.events)[-3:])
            preserved = _preserve_failed_stream(raw_path)
            raise FrameworkError(
                f"codex exec exited with {run.returncode}. "
                f"stream errors: {stream_errors or '(none)'}\n"
                f"raw stream preserved at: {preserved}\n"
                f"stderr tail:\n{strip_path_alias_warning(state.stderr_text())}"
            )
        return load()

    def _build_cmd(
        self, prompt: str, model: str, cwd: Path, provider_options: dict
    ) -> list[str]:
        allowed = provider_options.get("allowed_tools")
        if allowed is not None:
            unsupported = [tool for tool in allowed if tool != "command_execution"]
            if unsupported:
                raise UsageError(
                    "codex_cli.allowed_tools only supports 'command_execution' "
                    f"(got {unsupported!r})"
                )
        restricted_tools = allowed is not None
        config_overrides = dict(provider_options.get("config_overrides") or {})
        use_permission_profiles = (
            "default_permissions" in config_overrides
            or "permissions" in config_overrides
        )
        sandbox = provider_options.get("sandbox") or (
            "read-only" if restricted_tools else "workspace-write"
        )
        ask_for_approval = provider_options.get("ask_for_approval") or "never"

        cmd = ["codex", "--ask-for-approval", str(ask_for_approval)]
        if model:
            cmd.extend(["--model", model])
        network_access = provider_options.get("network_access")
        if use_permission_profiles:
            if network_access is not None:
                raise UsageError(
                    "codex_cli.network_access cannot be combined with "
                    "permission profiles; configure "
                    "permissions.<name>.network instead"
                )
            # writable_roots is deliberately not an error here: it is
            # usually a run-wide default from config.yaml, and raising
            # would break every profile task in the run. Profiles define
            # their own write rules, so the sandbox_workspace_write table
            # would be inert anyway.
        else:
            cmd.extend(["--sandbox", str(sandbox)])
            if restricted_tools and network_access is None:
                network_access = False
            if network_access is not None:
                value = "true" if network_access else "false"
                cmd.extend(["-c", f"sandbox_workspace_write.network_access={value}"])
            writable_roots = provider_options.get("writable_roots")
            if writable_roots:
                cmd.extend(
                    [
                        "-c",
                        "sandbox_workspace_write.writable_roots="
                        + _toml_value(list(writable_roots)),
                    ]
                )
        if restricted_tools:
            config_overrides.setdefault("web_search", "disabled")
        if provider_options.get("trust_project_config"):
            config_overrides = _deep_merge(
                config_overrides,
                {"projects": {str(cwd.resolve()): {"trust_level": "trusted"}}},
            )
        for key, value in _flatten_config(config_overrides):
            cmd.extend(["-c", f"{key}={_toml_value(value)}"])

        cmd.append("exec")
        cmd.extend(["--json", "--color", "never", "--skip-git-repo-check"])
        # A staged CODEX_HOME (see `stage_mcp_config`) holds only the
        # config.toml this run wrote, which codex has to load to find its
        # MCP servers.
        staged_home = provider_options.get("codex_home")
        if provider_options.get("ignore_user_config", True) and not staged_home:
            cmd.append("--ignore-user-config")
        if provider_options.get("ignore_rules", True):
            cmd.append("--ignore-rules")
        cmd.extend(["-C", str(cwd.resolve())])
        cmd.extend(provider_options.get("extra_args") or [])
        # `--` stops codex from parsing a prompt that itself starts with
        # `-` (e.g. "--verbose mode: ...") as a CLI option.
        cmd.append("--")
        cmd.append(prompt)
        return cmd

    def stage_mcp_config(self, run_tmp_root: Path, cfg, servers=None) -> dict:
        """Render the servers into the `mcp_servers` table of a
        :file:`config.toml` under a staged ``CODEX_HOME``, and point the
        attempt at it. Codex takes configuration either from that file or from
        `-c` overrides on its command line, and a server's ``env`` holds
        credentials, which argv would expose to any local process through
        ``ps``.
        """
        table: dict[str, dict] = {}
        for name, server in resolve_servers(cfg, servers).items():
            if "url" not in server:
                table[name] = {
                    k: v for k, v in server.items() if k in ("command", "args", "env")
                }
                continue
            problem = _codex_http_problem(name, cfg.mcp_servers[name])
            if problem is not None:
                raise UsageError(problem)
            table[name] = {"url": server["url"]}
            headers = cfg.mcp_servers[name].headers
            if headers:
                table[name]["bearer_token_env_var"] = _bearer_header_var(headers)
        if not table:
            return {}
        return {
            "codex_home": str(_stage_codex_home(run_tmp_root, table)),
            "mcp_server_names": sorted(table),
        }

    def validate_mcp_servers(self, servers: dict) -> list[str]:
        """Reject a ``type: sse`` or non-bearer HTTP server before the run
        starts, rather than only when the first codex_cli attempt stages it.
        """
        problems = []
        for name, server in servers.items():
            if isinstance(server, McpHttpServer):
                problem = _codex_http_problem(name, server)
                if problem is not None:
                    problems.append(problem)
        return problems

    def _prepare_prefix_rules(self, cwd: Path, provider_options: dict) -> dict:
        prefix_rules = provider_options.get("prefix_rules")
        if not prefix_rules:
            return provider_options

        rules_dir = cwd.resolve() / ".codex" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)
        # Write-then-rename: fixtureless trigger tasks share one cwd across
        # concurrent attempts, so a plain write_text() here could race with
        # another attempt's read of a half-written task.rules.
        tmp_path = rules_dir / f".task.rules.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path.write_text(_render_prefix_rules(prefix_rules), encoding="utf-8")
        tmp_path.replace(rules_dir / "task.rules")

        prepared = dict(provider_options)
        prepared["ignore_rules"] = False
        prepared["trust_project_config"] = True
        return prepared

    def get_global_skills(self) -> list[str]:
        from ..skill_staging import discover_skills

        paths = [
            codex_home() / "skills",
            Path.home() / ".agents" / "skills",
        ]
        skills: list[str] = []
        for path in paths:
            if path.is_dir():
                skills.extend(name for name, _ in discover_skills([path]))
        return skills

    def preflight(self, cfg=None) -> list[CheckResult]:
        from ..skill_staging import check_global_skills_against_staged

        results: list[CheckResult] = []
        try:
            out = subprocess.run(
                ["codex", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except FileNotFoundError:
            return [
                CheckResult(
                    name="codex binary",
                    status="FAIL",
                    hint="codex not on PATH",
                )
            ]
        if out.returncode != 0:
            return [
                CheckResult(
                    name="codex binary",
                    status="FAIL",
                    hint=f"`codex --version` exited {out.returncode}",
                )
            ]
        results.append(
            CheckResult(name="codex binary", status="OK", hint=out.stdout.strip())
        )
        results.append(
            check_global_skills_against_staged(
                self.get_global_skills(),
                cfg,
                self.name,
                check_name="global codex skills",
            )
        )
        return results

    def probe_checks(self, probe_result, cfg=None) -> list[CheckResult]:
        if not probe_result.raw_transcript_path:
            return [
                CheckResult(
                    name="codex probe stream",
                    status="WARN",
                    hint="raw stream path missing",
                )
            ]
        return [
            CheckResult(
                name="codex probe stream",
                status="OK",
                hint=str(probe_result.raw_transcript_path),
            )
        ]

    def pre_run_warnings(self, cfg=None) -> list[CheckResult]:
        if cfg is None:
            return []
        from ..skill_staging import check_global_skills_against_staged

        result = check_global_skills_against_staged(
            self.get_global_skills(),
            cfg,
            self.name,
            check_name="global codex skills",
        )
        if result.status == "WARN":
            return [result]
        return []

    def stage_run_env(
        self,
        run_tmp_root: Path,
        cfg=None,
        skills_to_exclude: frozenset[str] = frozenset(),
    ) -> None:
        if cfg is None:
            return
        stage_skills_into(run_tmp_root, cfg.skills_dirs, exclude=skills_to_exclude)


def _stage_codex_home(run_tmp_root: Path, mcp_servers: dict[str, dict]) -> Path:
    """Build a ``CODEX_HOME`` holding this run's MCP servers, plus a copy of
    the developer's :file:`auth.json` — codex resolves credentials from
    ``CODEX_HOME`` too, and a copy leaves their own file untouched by a token
    refresh mid-attempt.

    A home of its own is also what leaves nothing of the developer's codex
    config in reach of the trial, the job ``--ignore-user-config`` does for
    every other run.
    """
    home = run_tmp_root / f"codex-home-{uuid.uuid4().hex[:12]}"
    home.mkdir(parents=True, exist_ok=True)
    lines = ["[mcp_servers]"]
    lines += [
        f"{_toml_key(name)} = {_toml_value(server)}"
        for name, server in mcp_servers.items()
    ]
    (home / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    auth = codex_home() / "auth.json"
    if auth.is_file():
        shutil.copy2(auth, home / "auth.json")
    return home


def _render_prefix_rules(rules: list[dict]) -> str:
    chunks: list[str] = []
    for rule in rules:
        lines = [
            "prefix_rule(",
            f"    pattern = {_starlark_value(rule['pattern'])},",
            f"    decision = {_starlark_value(rule.get('decision', 'allow'))},",
        ]
        justification = rule.get("justification")
        if justification:
            lines.append(f"    justification = {_starlark_value(justification)},")
        lines.append(")")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks) + "\n"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = _deep_merge(existing, value)
        else:
            result[key] = value
    return result


def _flatten_config(config: dict[str, Any]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []

    def walk(parts: list[str], value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk([*parts, str(key)], child)
            return
        out.append((_config_key(parts), value))

    for key, value in config.items():
        if key == "permissions":
            # Codex 0.133 rejects permission profiles when the table is
            # decomposed into multiple dotted `-c permissions.<...>`
            # overrides. The official TOML shape is accepted when passed as
            # one inline table.
            out.append(("permissions", value))
            continue
        walk([str(key)], value)
    return out


def _config_key(parts: list[str]) -> str:
    return ".".join(part if part.isidentifier() else _toml_key(part) for part in parts)


def _starlark_value(value) -> str:
    return json.dumps(value)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                f"{_toml_key(str(key))} = {_toml_value(child)}"
                for key, child in value.items()
            )
            + "}"
        )
    raise UsageError(
        f"codex_cli config override value {value!r} is not representable as TOML"
    )


def _poll_session_for_skill(state: StreamState, env: dict[str, str]) -> None:
    """Settle a trigger run on a skill the prompt itself selected, which only
    the session transcript records."""
    now = time.monotonic()
    if not state.thread_id or state.detected_skill or now < state.next_session_poll:
        return
    state.next_session_poll = now + 0.25
    skill = find_session_explicit_skill_invocation(state.thread_id, env=env)
    if skill is not None:
        state.detected_skill = skill
        state.kill_signal.set()


def _preserve_failed_stream(raw_path: Path) -> Path:
    """Copy a failed attempt's raw stream out of the ephemeral run tree.

    The runner rmtree's the run tmp root when a run aborts, and a failed
    attempt never reaches the archive step — without this copy the JSON
    stream (the only record of why codex died) is destroyed.
    """
    try:
        stable_dir = Path(tempfile.gettempdir()) / "agent-exam-failed-streams"
        stable_dir.mkdir(parents=True, exist_ok=True)
        target = stable_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{raw_path.name}"
        shutil.copy2(raw_path, target)
        return target
    except OSError:
        return raw_path


_BEARER_ENV_REF = re.compile(r"^Bearer\s+\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _bearer_header_var(headers: dict[str, str]) -> str | None:
    """The variable an ``Authorization: Bearer ${VAR}`` header reads, or
    ``None`` when *headers* isn't shaped exactly that way.
    """
    auth = next((v for k, v in headers.items() if k.lower() == "authorization"), None)
    match = _BEARER_ENV_REF.match(auth or "")
    if match is None or len(headers) > 1:
        return None
    return match.group(1)


def _codex_http_problem(name: str, server: McpHttpServer) -> str | None:
    """What keeps codex_cli from attaching HTTP *server* config as declared.

    Codex speaks streamable HTTP only. It also sends no header of its own; it
    authenticates by reading a bearer token out of a named environment
    variable at launch, so it wants *headers* as written rather than
    resolved, and any header shape other than a single
    ``Authorization: Bearer ${VAR}`` has nowhere to go.
    """
    if server.type == "sse":
        return (
            f"mcp_servers.{name}: codex_cli has no sse transport, only streamable http"
        )
    if server.headers and _bearer_header_var(server.headers) is None:
        return (
            f"mcp_servers.{name}: codex_cli passes no HTTP header other than "
            'an `Authorization: "Bearer ${VAR}"` it reads from the '
            "environment; scope the task with `providers:` to leave codex_cli "
            "out of it"
        )
    return None


def _toml_key(value: str) -> str:
    return json.dumps(value)
