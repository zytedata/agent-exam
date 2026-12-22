from __future__ import annotations

import json
import subprocess
import uuid
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, field_validator

from ..._models import _StrictModel
from ...errors import FrameworkError
from ...mcp import probe_connection_check, resolve_servers
from ...schemas import CheckResult, RunResult
from ..base import Provider
from ..child_env import apply_env_overrides, build_child_env
from ..harness_run import raw_stream_path, run_harness, timeout_error
from .stream_parser import StreamState, drain_stderr, drain_stream
from .transcripts import build_run_result

_RATE_LIMIT_STATUSES = frozenset({429, 529})


class OpenCodeTaskConfig(_StrictModel):
    """The `opencode:` block on a task YAML.

    `permission` is `{tool: action}` or `{tool: {pattern: action}}` —
    actions are "allow" | "ask" | "deny". A bare `"deny"` on certain
    tools (bash, edit, write, read) can hang opencode in headless mode;
    use the object form (`{"bash": {"*": "deny"}}`) instead.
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
                if rules == "deny" and tool_name in _BARE_DENY_HANG_TOOLS:
                    raise ValueError(
                        f'{tool_name}: bare string "deny" on '
                        f"{tool_name} may cause opencode to hang in "
                        f"headless mode; use object syntax instead, e.g. "
                        f'{{"{tool_name}": {{"*": "deny"}}}}'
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
        opts: dict = {"pure": framework_cfg.pure}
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
        cmd = ["opencode", "run", "--format", "json"]
        pure = provider_options.get("pure", True)
        if pure:
            cmd.append("--pure")
        if model and model != "opencode":
            cmd.extend(["--model", model])
        agent = provider_options.get("agent")
        if agent:
            cmd.extend(["--agent", agent])
        cmd.extend(["--dir", str(cwd.resolve())])
        if provider_options.get("mcp_config"):
            # Whether each server connected is logged and nothing else
            # reports it — not the JSON stream, not the exit code.
            cmd.extend(["--print-logs", "--log-level", "INFO"])
        cmd.append(prompt)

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
            config["mcp"] = provider_options["mcp_config"]
        if config:
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
        if provider_options.get("xdg_config_home"):
            # OpenCode merges the developer's own ~/.config/opencode/opencode.json
            # into OPENCODE_CONFIG_CONTENT rather than being replaced by it, so
            # keeping the run hermetic means pointing it at an empty config dir.
            env["XDG_CONFIG_HOME"] = str(provider_options["xdg_config_home"])
        # Overrides last, so a task can still replace anything set above.
        apply_env_overrides(env, provider_options.get("env_overrides"))

        cwd = cwd.resolve()
        raw_path = raw_stream_path(cwd)
        state = StreamState(provider=self)
        # Needed whether or not the run is cut short: the trajectory is
        # named after these too, not just the kill decision.
        state.mcp_server_names = tuple(provider_options.get("mcp_server_names") or ())
        if stop_on_first_trigger:
            state.watch_for_trigger(provider_options)
        run = run_harness(
            cmd,
            cwd=cwd,
            env=env,
            state=state,
            drain_stdout=partial(drain_stream, state=state, raw_path=raw_path),
            drain_stderr=drain_stderr,
            timeout_seconds=timeout_seconds,
            # OpenCode defers shutdown until the current inference step
            # finishes (~2s), then runs tool calls in the extra step. The
            # default grace of 1s lets the DB flush before SIGKILL but stops
            # before the next tool executes.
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
            raise FrameworkError(
                f"opencode run exited with {run.returncode}. "
                f"stderr tail:\n{state.stderr_text()}"
            )
        return load()

    def stage_mcp_config(self, run_tmp_root: Path, cfg, servers=None) -> dict:
        """Translate the servers into OpenCode's own `mcp` config block,
        which ships to the child through `OPENCODE_CONFIG_CONTENT`.
        """
        mcp: dict[str, dict] = {}
        for name, server in resolve_servers(cfg, servers).items():
            if "url" in server:
                entry = {"type": "remote", "url": server["url"], "enabled": True}
                if server.get("headers"):
                    entry["headers"] = server["headers"]
            else:
                entry = {
                    "type": "local",
                    "command": [server["command"], *server.get("args", [])],
                    "enabled": True,
                }
                if server.get("env"):
                    entry["environment"] = server["env"]
            mcp[name] = entry
        if not mcp:
            return {}
        # OpenCode always merges ~/.config/opencode/opencode.json into the
        # env-supplied config rather than being replaced by it, so a
        # developer's own MCP servers would otherwise leak into every run.
        # An isolated, empty XDG_CONFIG_HOME (see `invoke`) keeps it
        # out — rendered next to the attempt cwd, not inside it, like the
        # MCP config itself.
        xdg_config_home = run_tmp_root / f"{uuid.uuid4().hex[:12]}.opencode-config"
        xdg_config_home.mkdir(parents=True, exist_ok=True)
        return {
            "mcp_config": mcp,
            "mcp_server_names": sorted(mcp),
            "xdg_config_home": xdg_config_home,
        }

    def get_global_skills(self) -> list[str]:
        """Discover global skills from ``~/.config/opencode/skills/``
        (native) and ``~/.claude/skills/`` (Claude compatibility)."""
        from ..skill_staging import discover_skills

        global_paths = [
            Path.home() / ".config" / "opencode" / "skills",
            Path.home() / ".claude" / "skills",
        ]
        skills: list[str] = []
        for p in global_paths:
            if p.is_dir():
                skills.extend(name for name, _ in discover_skills([p]))
        return skills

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
        results.append(
            CheckResult(name="opencode binary", status="OK", hint=out.stdout.strip())
        )
        from ..skill_staging import check_global_skills_against_staged
        from .doctor_probes import check_db_exists, check_db_schema

        results.append(check_db_exists())
        results.append(check_db_schema())
        results.append(
            check_global_skills_against_staged(
                self.get_global_skills(),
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


# Bare-string "deny" on these tools may cause opencode to hang in headless
# mode (a known opencode bug). Object syntax {"*": "deny"} is safe.
_BARE_DENY_HANG_TOOLS = frozenset({"bash", "edit", "write", "read"})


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
