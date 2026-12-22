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
from ...errors import (
    FrameworkError,
    RateLimitError,
    RateLimitExhausted,
    UsageError,
)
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

# A plan or a budget that is used up: another try soon after gets no further.
_PLAN_EXHAUSTED_RE = re.compile(
    r"hit your usage limit|hit your spend cap|out of credits"
    r"|quota exceeded\. check your plan|upgrade to plus",
    re.IGNORECASE,
)
_RATE_LIMITED_RE = re.compile(
    r"status:? 429|rate limit reached|model is at capacity", re.IGNORECASE
)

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
        cwd = cwd.resolve()
        env_overrides = dict(provider_options.get("env_overrides") or {})
        staged_home = provider_options.get("codex_home")
        prefix_rules = provider_options.get("prefix_rules")
        if prefix_rules:
            # Attempts share the home that `stage_mcp_config` made, so the
            # rules of a task need one of their own.
            staged_home = _stage_codex_home(
                cwd.parent,
                config=_read_config(staged_home) if staged_home else "",
                rules=_render_prefix_rules(prefix_rules),
                env=build_child_env(env_overrides),
            )
            provider_options = {**provider_options, "codex_home": str(staged_home)}
        if staged_home:
            # Wins over a task's own `env: {CODEX_HOME: ...}`: the MCP config
            # and the rules of the task are in the staged one. The developer's
            # are not, which makes `--ignore-user-config` skippable below.
            env_overrides["CODEX_HOME"] = str(staged_home)
        env = build_child_env(env_overrides)
        cmd = self._build_cmd(model, cwd, provider_options)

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
            prompt=prompt,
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
            interrupted=run.timed_out or run.cut_short,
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
            raise _failure_type(stream_errors)(
                f"codex exec exited with {run.returncode}. "
                f"stream errors: {stream_errors or '(none)'}\n"
                f"raw stream preserved at: {preserved}\n"
                f"stderr tail:\n{strip_path_alias_warning(state.stderr_text())}"
            )
        return load()

    def _build_cmd(self, model: str, cwd: Path, provider_options: dict) -> list[str]:
        allowed = provider_options.get("allowed_tools")
        if allowed is not None:
            unsupported = [tool for tool in allowed if tool != "command_execution"]
            if unsupported:
                raise UsageError(
                    "codex_cli.allowed_tools only supports 'command_execution' "
                    f"(got {unsupported!r})"
                )
        # Trials always name their sandbox (see `task_options`). What does not
        # is a judge or a probe, which has nothing to write or to look up.
        sandbox = provider_options.get("sandbox")
        restricted_tools = allowed is not None or sandbox is None
        config_overrides = dict(provider_options.get("config_overrides") or {})
        use_permission_profiles = (
            "default_permissions" in config_overrides
            or "permissions" in config_overrides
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
            cmd.extend(["--sandbox", sandbox or "read-only"])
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
        for key, value in config_overrides.items():
            # A table goes in whole: codex splits the key of an override on
            # every dot, quoted or not, so not every key can be spelled there.
            cmd.extend(["-c", f"{key}={_toml_value(value)}"])

        cmd.append("exec")
        cmd.extend(["--json", "--color", "never", "--skip-git-repo-check"])
        # A staged CODEX_HOME (see `_stage_codex_home`) holds only the
        # config.toml and the rules this run wrote, which codex has to load.
        staged_home = provider_options.get("codex_home")
        if provider_options.get("ignore_user_config", True) and not staged_home:
            cmd.append("--ignore-user-config")
        if provider_options.get("ignore_rules", True) and not provider_options.get(
            "prefix_rules"
        ):
            cmd.append("--ignore-rules")
        cmd.extend(["-C", str(cwd.resolve())])
        cmd.extend(provider_options.get("extra_args") or [])
        # `-` has codex read the prompt from stdin; `--` keeps an `extra_args`
        # option that takes several values from taking it as one of them.
        cmd.extend(["--", "-"])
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
            "codex_home": str(
                _stage_codex_home(run_tmp_root, config=_render_mcp_servers(table))
            ),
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


def _stage_codex_home(
    run_tmp_root: Path,
    *,
    config: str = "",
    rules: str = "",
    env: dict[str, str] | None = None,
) -> Path:
    """Build a ``CODEX_HOME`` holding this *config* and these execpolicy
    *rules*, plus what signs codex in from the home it has under *env*.

    A home of its own is also what leaves nothing of the developer's codex
    config, rules included, in reach of the trial, the job
    ``--ignore-user-config`` and ``--ignore-rules`` do for every other run.
    """
    home = run_tmp_root / f"codex-home-{uuid.uuid4().hex[:12]}"
    home.mkdir(parents=True)
    (home / "config.toml").write_text(config, encoding="utf-8")
    if rules:
        (home / "rules").mkdir()
        (home / "rules" / "task.rules").write_text(rules, encoding="utf-8")
    # Codex sets the variables in `.env` on startup, whatever its options.
    for name in ("auth.json", ".env"):
        source = codex_home(env) / name
        if source.is_file():
            _link(source.resolve(), home / name)
    return home


def _link(source: Path, target: Path) -> None:
    """Symlink *target* to *source*, or copy it where symlinks need a
    privilege, as on Windows.

    A link rather than a copy because refreshing a login replaces its refresh
    token: written to a copy, that would log the developer out. Codex writes
    through the link.
    """
    try:
        target.symlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def _read_config(home: str) -> str:
    return (Path(home) / "config.toml").read_text(encoding="utf-8")


def _render_mcp_servers(servers: dict[str, dict]) -> str:
    lines = ["[mcp_servers]"]
    lines += [
        f"{_toml_key(name)} = {_toml_value(server)}" for name, server in servers.items()
    ]
    return "\n".join(lines) + "\n"


def _render_prefix_rules(rules: list[dict]) -> str:
    chunks: list[str] = []
    for rule in rules:
        lines = [
            "prefix_rule(",
            f"    pattern = {_quoted(rule['pattern'])},",
            f"    decision = {_quoted(rule.get('decision', 'allow'))},",
        ]
        justification = rule.get("justification")
        if justification:
            lines.append(f"    justification = {_quoted(justification)},")
        lines.append(")")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks) + "\n"


def _quoted(value) -> str:
    """*value* as JSON that is a valid TOML string and a valid Starlark string
    or list too: neither has the surrogate pairs JSON escapes an emoji to, and
    TOML allows no bare DEL."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _quoted(value)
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
    the session transcript records.

    Such a skill settles nothing about a run that waits for a tool."""
    now = time.monotonic()
    if (
        not state.thread_id
        or state.target_tool
        or state.detected_skill
        or now < state.next_session_poll
    ):
        return
    state.next_session_poll = now + 0.25
    skill = find_session_explicit_skill_invocation(state.thread_id, env=env)
    if skill is not None:
        state.detected_skill = skill
        state.kill_signal.set()


def _failure_type(stream_errors: str) -> type[Exception]:
    """The error that a run codex gave up on with *stream_errors* is."""
    if _PLAN_EXHAUSTED_RE.search(stream_errors):
        return RateLimitExhausted
    if _RATE_LIMITED_RE.search(stream_errors):
        return RateLimitError
    return FrameworkError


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
    return _quoted(value)
