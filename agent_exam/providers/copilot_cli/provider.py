from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from ..._models import _StrictModel
from ...errors import FrameworkError, RateLimitError
from ...mcp import probe_connection_check, stage_mcp_json
from ..base import Provider
from ..child_env import build_child_env
from ..harness_run import raw_stream_path, run_harness, timeout_error
from .doctor_probes import personal_mcp_servers
from .stream_parser import StreamState, drain_stream
from .transcripts import build_run_result

if TYPE_CHECKING:
    from pydantic import BaseModel

    from ...schemas import CheckResult, RunResult


class CopilotCliTaskConfig(_StrictModel):
    """The `copilot_cli:` block on a task YAML."""

    allowed_tools: list[str] | None = None


class CopilotCliProvider(Provider):
    name = "copilot_cli"
    skills_rel_path: ClassVar[str] = ".github/skills"
    # Copilot CLI's read-only file inspection tools per GitHub's CLI
    # command reference: view (read files/dirs), glob (find by pattern),
    # grep (search text). All accepted as `--available-tools` /
    # `--allow-tool` values.
    safe_judge_tools = ("view", "glob", "grep")
    task_config_model: ClassVar[type[BaseModel]] = CopilotCliTaskConfig

    def task_options(
        self, task_cfg: CopilotCliTaskConfig | None, framework_cfg, task_kind: str
    ) -> dict:
        opts: dict = {}
        if task_cfg and task_cfg.allowed_tools:
            opts["allowed_tools"] = list(task_cfg.allowed_tools)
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
        cmd = ["copilot", "-p", prompt, "--output-format", "json"]
        if model:
            cmd.extend(["--model", model])

        # `--additional-mcp-config` augments Copilot CLI's other MCP sources.
        # There is no strict counterpart, so each source is turned off by
        # hand — they would otherwise compete for tool calls with the
        # servers under evaluation. The built-in servers go as a set; the
        # developer's user config and installed plugins go by name. The
        # remaining source is the workspace, which here is the attempt's own
        # staged directory.
        #
        # A name this run attaches is left alone: `--disable-mcp-server`
        # works on the merged set, so disabling it would take the attached
        # server with it. Copilot CLI merges the additional config last, so
        # that name resolves to the configured definition either way.
        cmd.append("--disable-builtin-mcps")
        attached = tuple(provider_options.get("mcp_server_names") or ())
        for name in personal_mcp_servers():
            if name not in attached:
                cmd.extend(["--disable-mcp-server", name])
        mcp_config = provider_options.get("mcp_config_path")
        if mcp_config:
            cmd.extend(["--additional-mcp-config", f"@{mcp_config}"])

        # Per-task tool restriction: if `allowed_tools` is provided, restrict
        # the model to exactly those tools (plus skill + report_intent which are
        # always needed) using --available-tools and --allow-tool.  The model
        # simply cannot call tools outside the list — no prompt, no hang.
        # If no `allowed_tools` is set, fall through to extra_args (the config
        # default includes --allow-all-tools for backward-compatible headless use).
        allowed = list(provider_options.get("allowed_tools") or [])
        if allowed:
            # Precise mode: only the listed tools (plus internal ones) are
            # visible to the model — anything else is hidden entirely.
            # A server name stands for its whole tool set on both flags,
            # the only way to name MCP tools here: their own names are
            # unknown until the server is dialed.
            tools = list(dict.fromkeys([*allowed, *attached, "skill", "report_intent"]))
            cmd.extend(["--available-tools", ",".join(tools)])
            for t in tools:
                cmd.extend(["--allow-tool", t])
        else:
            # Default headless mode: allow all tools (required to avoid
            # interactive permission prompts blocking the subprocess).
            cmd.append("--allow-all-tools")

        cmd.extend(provider_options.get("extra_args") or [])

        env = build_child_env(provider_options.get("env_overrides"))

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
        )
        load = partial(
            build_run_result,
            state,
            wall_time_seconds=run.wall_time,
            raw_transcript_path=raw_path,
            user_prompt=prompt,
        )
        if run.timed_out:
            raise timeout_error("copilot", timeout_seconds, load)
        if run.failed:
            message = (
                f"copilot exited with {run.returncode}: {state.error or 'no detail'}"
            )
            if state.rate_limited:
                raise RateLimitError(message)
            raise FrameworkError(f"{message}\nstderr tail:\n{state.stderr_text()}")
        return load()

    def get_global_skills(self) -> list[str]:
        """Discover skills installed globally for Copilot CLI."""
        from ..skill_staging import discover_skills

        copilot_dir = Path.home() / ".copilot"
        skill_roots = [copilot_dir / "skills"]
        installed_plugins = copilot_dir / "installed-plugins"
        if installed_plugins.is_dir():
            skill_roots.extend(installed_plugins.glob("*/*/skills"))

        return [name for name, _ in discover_skills(skill_roots)]

    def stage_mcp_config(self, run_tmp_root: Path, cfg, servers=None) -> dict:
        """Render `{"mcpServers": ...}` for `--additional-mcp-config`."""
        return stage_mcp_json(run_tmp_root, cfg, servers)

    def preflight(self, cfg=None) -> list[CheckResult]:
        """Binary version check + personal skill and MCP server leak warnings."""
        from ..skill_staging import check_global_skills_against_staged
        from .doctor_probes import check_binary, check_personal_mcp_servers

        results = [check_binary()]
        if results[0].status == "FAIL":
            return results
        results.append(
            check_global_skills_against_staged(
                self.get_global_skills(),
                cfg,
                self.name,
                check_name="personal skills",
            )
        )
        results.append(check_personal_mcp_servers(cfg))
        return results

    def probe_checks(self, probe_result, cfg=None) -> list[CheckResult]:
        """Post-probe: verify the model name was captured and every
        attached MCP server connected."""
        from .doctor_probes import check_probe_model

        results = [check_probe_model(probe_result)]
        results.extend(probe_connection_check(probe_result, cfg))
        return results

    def pre_run_warnings(self, cfg=None) -> list[CheckResult]:
        """Warn before any trial if personal skills or MCP servers could leak."""
        from ..skill_staging import check_global_skills_against_staged
        from .doctor_probes import check_personal_mcp_servers

        results = [
            check_global_skills_against_staged(
                self.get_global_skills(),
                cfg,
                self.name,
                check_name="personal skills",
            ),
            check_personal_mcp_servers(cfg),
        ]
        # Only surface as warnings at run-start when non-empty.
        return [r for r in results if r.status == "WARN"]
