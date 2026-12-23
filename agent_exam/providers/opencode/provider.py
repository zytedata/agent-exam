from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, field_validator

from ..._models import _StrictModel
from ...errors import (
    AgentExamError,
    FrameworkError,
    RateLimitError,
    RateLimitExhausted,
)
from ...mcp import probe_connection_check, resolve_servers
from ...schemas import CheckResult, RunResult
from ..base import Provider
from ..child_env import apply_env_overrides, build_child_env
from ..cli_run import raw_stream_path, run_cli, timeout_error
from .stream_parser import StreamState, drain_stderr, drain_stream
from .transcripts import build_run_result

_RATE_LIMIT_STATUSES = frozenset({429, 529})
# A plan or a budget that is used up: another try soon after gets no further.
_PLAN_EXHAUSTED = frozenset(
    {
        "provider.quota",
        "provider.free-limit",
        "provider.budget-limit",
        "provider.model-budget-limit",
        "provider.go-active",
        "provider.go-limit",
        "provider.chatgpt-limit",
        "provider.chatgpt-workspace-limit",
    }
)
_MIN_VERSION = 2


class OpenCodeTaskConfig(_StrictModel):
    """The `opencode:` block on a task YAML.

    `permission` is `{tool: action}` or `{tool: {pattern: action}}` —
    actions are "allow" | "ask" | "deny".
    """

    permission: dict[str, str | dict[str, str]] | None = None

    @field_validator("permission")
    @classmethod
    def _validate_permission(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is None:
            return v
        for tool_name, rules in v.items():
            if isinstance(rules, str):
                if rules not in _VALID_PERMISSION_ACTIONS:
                    raise ValueError(
                        f"{tool_name}: invalid action {rules!r} "
                        f"(expected one of {sorted(_VALID_PERMISSION_ACTIONS)})"
                    )
            elif isinstance(rules, dict):
                for pattern, action in rules.items():
                    if action not in _VALID_PERMISSION_ACTIONS:
                        raise ValueError(
                            f"{tool_name}.{pattern}: invalid action "
                            f"{action!r} (expected one of "
                            f"{sorted(_VALID_PERMISSION_ACTIONS)})"
                        )
            else:
                raise ValueError(
                    f"{tool_name}: must be a string or mapping (got {rules!r})"
                )
        return v


_VALID_PERMISSION_ACTIONS = frozenset({"allow", "ask", "deny"})


class OpenCodeProvider(Provider):
    name = "opencode"
    safe_judge_tools = ("read", "glob", "grep")
    skills_rel_path: ClassVar[str] = ".opencode/skills"
    task_config_model: ClassVar[type[BaseModel]] = OpenCodeTaskConfig

    def task_options(
        self, task_cfg: OpenCodeTaskConfig | None, framework_cfg, task_kind: str
    ) -> dict:
        opts: dict = {
            "pure": framework_cfg.pure,
            "extra_args": list(framework_cfg.extra_args),
        }
        explicit_perm = task_cfg.permission if task_cfg else None
        if explicit_perm is not None:
            opts["permission"] = dict(explicit_perm)
        elif task_kind == "trigger":
            opts["permission"] = {"*": "allow"}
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
        # Without a server of its own, a run goes to the one that OpenCode keeps
        # in the background, which has the config and the environment of
        # whatever started that.
        cmd = ["opencode", "run", "--standalone", "--format", "json"]
        if model and model != "opencode":
            cmd.extend(["--model", model])
        agent = provider_options.get("agent")
        if agent:
            cmd.extend(["--agent", agent])
        if provider_options.get("mcp_config"):
            # Whether each server connected is logged and nothing else
            # reports it — not the JSON stream, not the exit code.
            cmd.extend(["--print-logs", "--log-level", "info"])
        cmd.extend(provider_options.get("extra_args") or [])

        env = build_child_env()
        permission_config = build_permission_config(
            permission=provider_options.get("permission"),
            allowed_tools=provider_options.get("allowed_tools"),
            mcp_servers=provider_options.get("mcp_server_names"),
        )
        config: dict = {}
        if permission_config:
            config["permission"] = permission_config
        if provider_options.get("mcp_config"):
            config["mcp"] = {"servers": provider_options["mcp_config"]}
        if config:
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        cwd = cwd.resolve()
        raw_path = raw_stream_path(cwd)
        if provider_options.get("pure", True):
            # The agent is told where its instructions are from.
            config_dir = cwd.parent / f"{uuid.uuid4().hex[:12]}.opencode"
            env.update(_without_personal_config(config_dir))
        # Overrides last, so a task can still replace anything set above.
        apply_env_overrides(env, provider_options.get("env_overrides"))

        state = StreamState(provider=self)
        # Needed whether or not the run is cut short: the trajectory is
        # named after these too, not just the kill decision.
        state.mcp_server_names = tuple(provider_options.get("mcp_server_names") or ())
        if state.mcp_server_names:
            state.mcp_server_status = {}
        if stop_on_first_trigger:
            state.watch_for_trigger(provider_options)
        run = run_cli(
            cmd,
            cwd=cwd,
            env=env,
            state=state,
            drain_stdout=partial(drain_stream, state=state, raw_path=raw_path),
            drain_stderr=drain_stderr,
            timeout_seconds=timeout_seconds,
            prompt=prompt,
        )

        def load() -> RunResult:
            if not state.session_id:
                raise FrameworkError(
                    "opencode run finished without emitting a sessionID; "
                    f"stderr tail:\n{state.stderr_text()}"
                )
            return build_run_result(
                state,
                wall_time_seconds=run.wall_time,
                stream_detected_skill=state.detected_skill,
                stream_detected_tool=state.detected_tool,
                raw_transcript_path=raw_path,
                user_prompt=prompt,
                env=env,
                interrupted=run.timed_out or run.cut_short,
            )

        if run.timed_out:
            raise timeout_error("opencode run", timeout_seconds, load)
        if run.failed:
            raise _failure(
                f"opencode run exited with {run.returncode}. "
                f"errors: {'; '.join(map(_error_text, state.errors)) or '(none)'}\n"
                f"stderr tail:\n{state.stderr_text()}",
                state.errors,
            )
        return load()

    def stage_mcp_config(self, run_tmp_root: Path, cfg, servers=None) -> dict:
        """Translate the servers into the `mcp.servers` of OpenCode's config,
        which ships to the child through `OPENCODE_CONFIG_CONTENT`.
        """
        mcp: dict[str, dict] = {}
        for name, server in resolve_servers(cfg, servers).items():
            entry: dict[str, Any]
            if "url" in server:
                entry = {"type": "remote", "url": server["url"]}
                if server.get("headers"):
                    entry["headers"] = server["headers"]
            else:
                entry = {
                    "type": "local",
                    "command": [server["command"], *server.get("args", [])],
                }
                if server.get("env"):
                    entry["environment"] = server["env"]
            # By default, the agent does not get these tools as such: it writes
            # code that calls them, and all calls are of a tool named `execute`.
            entry["codemode"] = False
            mcp[name] = entry
        if not mcp:
            return {}
        return {"mcp_config": mcp, "mcp_server_names": sorted(mcp)}

    def get_global_skills(self, pure: bool = False) -> list[str]:
        """The skills OpenCode loads from outside the project: those in its
        own config directory and those it shares with other harnesses, unless
        *pure* keeps them out."""
        from ..skill_staging import discover_skills

        home = Path.home()
        paths = [home / ".agents" / "skills"]
        if not pure:
            config_home = os.environ.get("XDG_CONFIG_HOME") or home / ".config"
            config_dir = Path(
                os.environ.get("OPENCODE_CONFIG_DIR") or Path(config_home, "opencode")
            )
            paths += [config_dir / "skill", config_dir / "skills"]
            paths.append(home / ".claude" / "skills")
        return [name for path in paths for name, _ in discover_skills([path])]

    def preflight(self, cfg=None) -> list[CheckResult]:
        results: list[CheckResult] = []
        try:
            out = subprocess.run(
                ["opencode", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except FileNotFoundError:
            return [
                CheckResult(
                    name="opencode binary", status="FAIL", hint="opencode not on PATH"
                )
            ]
        if out.returncode != 0:
            return [
                CheckResult(
                    name="opencode binary",
                    status="FAIL",
                    hint=f"`opencode --version` exited {out.returncode}",
                )
            ]
        version = out.stdout.strip()
        major = re.search(r"\d+", version)
        if major and int(major[0]) < _MIN_VERSION:
            return [
                CheckResult(
                    name="opencode binary",
                    status="FAIL",
                    hint=f"{version} is too old: update it to {_MIN_VERSION}.0 or later",
                )
            ]
        results.append(CheckResult(name="opencode binary", status="OK", hint=version))
        from ..skill_staging import check_global_skills_against_staged
        from .doctor_probes import check_db_exists, check_db_schema

        results.append(check_db_exists())
        results.append(check_db_schema())
        results.append(
            check_global_skills_against_staged(
                self.get_global_skills(
                    pure=cfg is None or cfg.provider(self.name).pure
                ),
                cfg,
                self.name,
                check_name="global opencode skills",
            )
        )
        return results

    def probe_checks(self, probe_result, cfg=None) -> list[CheckResult]:
        from .doctor_probes import check_probe_model

        results = [check_probe_model(probe_result)]
        results.extend(probe_connection_check(probe_result, cfg))
        return results

    def pre_run_warnings(self, cfg=None) -> list[CheckResult]:
        return []


def _without_personal_config(config_dir: Path) -> dict[str, str]:
    """The environment that keeps what the user has set up for OpenCode out of
    a run: their config, plugins, instructions and skills.

    *config_dir* is made, to be the config directory instead of theirs.
    OpenCode has no way to leave out the skills in `~/.agents`.
    """
    config_dir.mkdir()
    # Without one, OpenCode takes `~/.claude/CLAUDE.md`.
    (config_dir / "AGENTS.md").touch()
    return {
        "OPENCODE_CONFIG_DIR": str(config_dir),
        "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS": "1",
    }


def _error_text(error: dict) -> str:
    if error.get("message"):
        return f"{error.get('type')}: {error['message']}"
    return json.dumps(error)


def _failure(message: str, errors: list[dict]) -> AgentExamError:
    """The error that a run OpenCode gave up on with *errors* is."""
    if any(error.get("type") in _PLAN_EXHAUSTED for error in errors):
        return RateLimitExhausted(message)
    for error in errors:
        if (
            error.get("type") == "provider.rate-limit"
            or error.get("status") in _RATE_LIMIT_STATUSES
        ):
            wait = error.get("retryAfterMs")
            return RateLimitError(message, None if wait is None else wait / 1000)
    return FrameworkError(message)


def build_permission_config(
    *,
    permission: dict | None,
    allowed_tools: list[str] | tuple[str, ...] | None,
    mcp_servers: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Compose the OpenCode `permission` mapping for one invocation.

    - If ``permission`` is provided, it's used as-is.
    - Else if ``allowed_tools`` is provided, translate the allowlist
      into OpenCode's permission shape using the global ``"*"``
      wildcard: deny everything, then explicitly allow each listed
      tool. OpenCode honors this by hiding non-allowed tools from the
      model entirely (matching Claude Code's ``--allowed-tools``
      semantics).
    - ``external_directory`` is always force-denied if absent — its
      OpenCode default of ``ask`` would cause headless runs to hang
      waiting for user approval that never arrives.

    An allowlist also allows every tool of each server in *mcp_servers*:
    one that doesn't name them denies them, so the tools the task is about
    never run. A permission key is matched as a wildcard against the tool
    name, so ``<server>*`` covers a server's tool set whichever way
    OpenCode joins server and tool. Added even when ``permission`` is an
    explicit override, so an attached server isn't left to whatever that
    override's own default (e.g. a bare ``"*": "ask"``) would do to it.
    """
    permission_config = dict(permission or {})
    if not permission_config and allowed_tools is not None:
        permission_config["*"] = "deny"
        for tool in allowed_tools:
            permission_config[tool] = "allow"
    for name in mcp_servers or ():
        permission_config.setdefault(f"{name}*", "allow")
    if "external_directory" not in permission_config:
        permission_config["external_directory"] = "deny"
    return permission_config
