from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BeforeValidator,
    Field,
    PrivateAttr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from ._models import _StrictModel, render_validation_error
from ._validate import (
    load_yaml_mapping,
    reject_misnamed,
    reject_unknown_keys,
    require_str,
)
from .errors import UsageError

DEFAULT_EVALS_DIR = "evals"
DEFAULT_SKILLS_DIR = "skills"
DEFAULT_HARNESS = "claude_code"
DEFAULT_TASK_TIMEOUT = 300


@dataclass
class PreRunRequest:
    harness: str


@dataclass
class PreRunResult:
    skills_dirs: list[Path] | None = None


class ProviderConfig(_StrictModel):
    """One model for every section under `providers:`, harness-specific
    fields included — a deliberate tradeoff. The provider name is the
    mapping *key*, not a field, so pydantic can't discriminate a union
    here; and the per-provider config models would have to come from the
    provider registry, which sits above this module in the import graph
    (task-level configs get their strict per-provider models that way —
    see `Provider.task_config_model` — because task loading happens above
    the registry). The cost: a harness-specific field under the wrong
    provider (e.g. `pure` under `codex_cli:`) validates and is silently
    ignored, unlike the unknown-key typos `_StrictModel` rejects.

    Some Codex CLI behavior is fixed in its provider rather than
    configurable here: `--ask-for-approval never`, `--ignore-user-config`,
    `--ignore-rules`, and the `workspace-write` sandbox (tasks can override
    the sandbox). User skill roots can still be discovered by Codex, so the
    provider keeps separate staged-vs-global skill checks.
    """

    default_model: str | None = None
    judge_model: str | None = None
    model_aliases: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)
    # Default permission mode for agent calls. One of Claude Code's values
    # (`auto`, `bypassPermissions`, `acceptEdits`, `dontAsk`, `default`,
    # `plan`) or `None` to leave the flag off entirely. Per-task override
    # lives on the Task itself. Passed through as-is; typos surface as
    # `claude -p` errors.
    permission_mode: str | None = None
    # Names of Claude Code plugins whose presence in the agent session
    # would invalidate eval results — typically a plugin that ships the
    # same skills this repo stages via `skills_dirs`: its `<plugin>:<skill>`
    # would load alongside our staged `<skill>`, where `--without-skill`
    # can't touch it. Runs use `--setting-sources project,local`, so the
    # plugins enabled in `~/.claude/settings.json` don't load; doctor's probe
    # check warns if one appears in the loaded skill listing all the same.
    blocked_plugins: list[str] = Field(default_factory=list)
    # OpenCode-specific: keep the user's own config, plugins, instructions and
    # skills out of runs.
    pure: bool = True
    # Codex CLI-specific: extra paths the workspace-write sandbox may write
    # to (`sandbox_workspace_write.writable_roots`). Codex expands `~`.
    # Needed for tools with home-directory caches — e.g. uv fails on
    # `~/.cache/uv` inside the default sandbox. A task's `codex_cli:` block
    # can override this list (replace, not extend). Ignored by tasks that
    # use permission profiles, which define their own write rules.
    writable_roots: list[str] = Field(default_factory=list)
    # Codex CLI-specific: default for `sandbox_workspace_write.network_access`
    # across all tasks. Codex's own default is off, but that makes codex runs
    # stricter than claude_code/opencode (which run with full network) — and
    # skills whose scripts declare PEP 723 deps need PyPI at run time. A
    # task's `codex_cli:` block overrides this. Judge invocations are not
    # affected (they keep the read-only, network-off judge profile).
    network_access: bool | None = None

    def resolve_model(self, name: str) -> str:
        return self.model_aliases.get(name, name)


class JudgeConfig(_StrictModel):
    provider: str | None = None
    """Harness that runs ``judge:`` and ``judge_agent:`` calls. Unset, the
    judge runs on the harness under evaluation.
    """

    model: str | None = None
    """Model for ``judge:`` and ``judge_agent:`` calls. Unset, the
    ``judge_model`` of the provider the judge runs on applies.
    """

    timeout_seconds: int = 60
    # Separate budget for ``judge_agent`` — its multi-turn tool loop
    # rarely fits in the plain-judge default. Higher default reflects
    # the typical 3-tool-call round trip on real tasks.
    agent_timeout_seconds: int = 300
    include_trajectory: bool = True
    pass_on: list[str] = Field(default_factory=lambda: ["YES"])


class TagConfig(_StrictModel):
    """One entry under `tags:` in `evals/config.yaml`.

    A tag is a plain label — agent-exam attaches no meaning to the name, only
    to *exclude_by_default*, which keeps the tasks wearing it out of a run
    that did not ask for them narrowly enough (see `select_by_tags`).
    """

    exclude_by_default: bool = False


class McpOAuth(_StrictModel):
    """OAuth 2.0 credentials for a server, under its `oauth:`.

    Resolving the server exports an access token into `env_var`, so the
    server's own `env`/`headers` reference it as `${<env_var>}` the same way
    they would a token obtained any other way. An HTTP server needs neither:
    without `env_var` the token goes into its `Authorization` header as a
    bearer token. With `client_secret`, the token comes from the client
    credentials grant against `token_url`; without it, from refreshing the
    browser login `agent-exam mcp login` stored for the server, where
    `client_id` names a client registered by hand instead of one registered
    dynamically. `${VAR}` in `token_url`, `client_id`, `client_secret` and
    `scope` is substituted like any other MCP server field.
    """

    env_var: str | None = None
    token_url: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    scope: str | None = None

    @model_validator(mode="after")
    def _check_grant(self) -> McpOAuth:
        if self.client_secret is not None:
            if self.token_url is None or self.client_id is None:
                raise ValueError("client_secret needs token_url and client_id with it")
        elif self.token_url is not None:
            raise ValueError(
                "token_url is discovered from the server; set client_secret too "
                "for the client credentials grant"
            )
        return self


def _reject_bare_oauth(value: Any) -> Any:
    if value is None:
        raise ValueError("is empty; write `oauth: {}` for the browser login")
    return value


_OAuthBlock = Annotated[McpOAuth | None, BeforeValidator(_reject_bare_oauth)]
"""The `oauth:` of a server. YAML reads the key with nothing after it as null,
which would leave the server without the credentials it was meant to get."""


class McpStdioServer(_StrictModel):
    """A stdio MCP server entry under `mcp_servers:`, in the standard MCP
    JSON shape — so a server block can be copy-pasted from its README.
    """

    type: Literal["stdio"] = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    oauth: _OAuthBlock = None

    @field_validator("oauth")
    @classmethod
    def _check_oauth(cls, oauth: McpOAuth | None) -> McpOAuth | None:
        if oauth is not None and oauth.client_secret is None:
            raise ValueError(
                "a stdio server has no URL to log in to; set client_secret for "
                "the client credentials grant"
            )
        if oauth is not None and oauth.env_var is None:
            raise ValueError("a stdio server takes its token from env; set env_var")
        return oauth


class McpHttpServer(_StrictModel):
    """An HTTP or SSE MCP server entry under `mcp_servers:`. `type` defaults
    to `http`, the transport a bare `{url: ...}` block means.
    """

    type: Literal["http", "sse"] = "http"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    oauth: _OAuthBlock = None


McpServerConfig = McpStdioServer | McpHttpServer
"""One entry under `mcp_servers:`. A plain union rather than a discriminated
one: `type` is optional in the MCP JSON everyone copy-pastes, so the two
branches are told apart by `command` vs `url`.
"""

McpServerName = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*$")
]
"""A server name under `mcp_servers:`. Narrow because the name is both half
of the `mcp__<server>__<tool>` tool names assertions match on — where a
doubled underscore would split in the wrong place — and a bare TOML key
path in the config codex_cli renders, where a dot would nest.
"""


class Config(_StrictModel):
    """The eval framework's runtime config — `evals/config.yaml`
    overlaid with `evals/config.local.yaml`, plus the project + evals
    directories computed by `load_config`.
    """

    project_root: Path
    evals_dir: Path
    default_harness: str = DEFAULT_HARNESS
    skills_dirs: list[Path] | None = None
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    default_task_timeout_seconds: int = DEFAULT_TASK_TIMEOUT
    concurrency_groups: dict[str, Annotated[int, Field(ge=1)]] = Field(
        default_factory=dict
    )
    # Every tag a suite or task may wear. Undeclared tags are a validation
    # error, so a typo can't silently exclude nothing — or everything.
    tags: dict[str, TagConfig] = Field(default_factory=dict)
    # MCP servers available to the agent under evaluation. Tasks attach a
    # subset with their own `mcp_servers:`; definitions live here so
    # credentials stay out of task files, which reports serialize verbatim.
    mcp_servers: dict[McpServerName, McpServerConfig] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _default_oauth_header(cls, data: Any) -> Any:
        """Give an HTTP server whose `oauth` names no `env_var` one derived
        from the server name, and an `Authorization` bearer header reading it
        unless the server sets that header itself.
        """
        servers = data.get("mcp_servers") if isinstance(data, dict) else None
        for name, server in (servers or {}).items():
            oauth = server.get("oauth") if isinstance(server, dict) else None
            if (
                not isinstance(oauth, dict)
                or "url" not in server
                or oauth.get("env_var")
            ):
                continue
            var = f"MCP_{re.sub(r'[^A-Za-z0-9]', '_', str(name)).upper()}_TOKEN"
            oauth["env_var"] = var
            headers = server.setdefault("headers", {})
            if isinstance(headers, dict) and not any(
                k.lower() == "authorization" for k in headers
            ):
                headers["Authorization"] = f"Bearer ${{{var}}}"
        return data

    # Dotted module:callable path for the pre-run hook, e.g.
    # ``"evals.hooks:pre_run_hook"``. Loaded from ``pyproject.toml
    # [tool.agent-exam] pre_run_hook``.
    pre_run_hook: str | None = None

    # True when `skills_dirs` was set in `evals/config.local.yaml` — the
    # pre-run hook must not override an explicit local override. Set by
    # `load_config` after validation; preserved across `model_copy`.
    _skills_dirs_locked: bool = PrivateAttr(default=False)

    # True when `skills_dirs` is empty only because the project declares MCP
    # servers and has no skills to be found. Suites that name a skill after all
    # fail validation then, see `validate_suite`.
    _skills_assumed_absent: bool = PrivateAttr(default=False)

    def provider(self, name: str) -> ProviderConfig:
        if name not in self.providers:
            self.providers[name] = ProviderConfig()
        return self.providers[name]


def find_project_root(start: Path | None = None) -> Path:
    path = (start or Path.cwd()).resolve()
    while True:
        if (path / "pyproject.toml").exists():
            return path
        if path == path.parent:
            raise UsageError(
                "no pyproject.toml found from cwd up to /; not in a project?"
            )
        path = path.parent


def _read_pyproject_section(project_root: Path) -> dict:
    pyproject = project_root / "pyproject.toml"
    if not pyproject.exists():
        return {}
    try:
        with pyproject.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"{pyproject}: not valid TOML: {exc}") from exc
    section = data.get("tool", {}).get("agent-exam", {})
    label = f"{pyproject}: [tool.agent-exam]"
    reject_unknown_keys(section, ("evals_dir", "pre_run_hook"), label=label)
    for key, value in section.items():
        require_str(value, f"{label}: {key}")
    return section


def _read_evals_yaml(evals_dir: Path, name: str) -> dict:
    cfg_path = evals_dir / name
    reject_misnamed(cfg_path.with_suffix(".yml"), name)
    return load_yaml_mapping(cfg_path, "config") if cfg_path.exists() else {}


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with override merged on top of base.

    Dicts are merged recursively so a local config can set a single key
    inside a provider block without repeating the whole block.  All other
    types (scalars, lists) are replaced outright by the override value.
    """
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_dirs(entries: Any, project_root: Path) -> Any:
    """Resolve relative skill-dir string entries to absolute paths.

    Type-tolerant on purpose: anything that isn't a list of strings is
    passed through unchanged so pydantic's `list[Path]` validator
    surfaces a clean error (instead of `Path(1)` crashing here).
    """
    if not isinstance(entries, list):
        return entries
    out: list[Any] = []
    for entry in entries:
        if isinstance(entry, str):
            p = Path(entry)
            if not p.is_absolute():
                p = (project_root / p).resolve()
            out.append(p)
        else:
            out.append(entry)  # pydantic catches the bad element type
    return out


def load_config(project_root: Path | None = None) -> Config:
    project_root = project_root or find_project_root()
    pyproject_section = _read_pyproject_section(project_root)
    evals_dir = project_root / pyproject_section.get("evals_dir", DEFAULT_EVALS_DIR)
    local_raw = _read_evals_yaml(evals_dir, "config.local.yaml")
    raw = _deep_merge(_read_evals_yaml(evals_dir, "config.yaml"), local_raw)

    skills_assumed_absent = False
    # Resolve relative skills_dirs paths before validation — pydantic's
    # `Path` field has no concept of project_root.
    if "skills_dirs" in raw:
        raw["skills_dirs"] = _resolve_dirs(raw["skills_dirs"], project_root)
    elif (project_root / DEFAULT_SKILLS_DIR).is_dir():
        # A `skills/` directory at the project root is the common layout, so
        # it needs no configuration. A pre-run hook still overrides this, the
        # same way it overrides an explicit `skills_dirs` in `config.yaml`.
        raw["skills_dirs"] = [project_root / DEFAULT_SKILLS_DIR]
    elif raw.get("mcp_servers") and not pyproject_section.get("pre_run_hook"):
        # What is under evaluation is an MCP server, so having no skills is
        # not an oversight to report. Unless there is a pre-run hook: it is
        # there to supply them, so a run without them is one where it failed to.
        raw["skills_dirs"] = []
        skills_assumed_absent = True

    # Inject the computed paths so pydantic validates them as fields.
    # YAML shouldn't define these (project_root is per-machine, evals_dir
    # is set in pyproject.toml, pre_run_hook lives in pyproject too); we
    # don't bother rejecting if it does — our injection wins.
    raw["project_root"] = project_root
    raw["evals_dir"] = evals_dir
    raw["pre_run_hook"] = pyproject_section.get("pre_run_hook")

    config_path = evals_dir / "config.yaml"
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as exc:
        raise UsageError(render_validation_error(str(config_path), exc)) from exc

    # Here rather than in the model, since the registry is above it in the
    # import graph.
    from .providers import PROVIDERS

    reject_unknown_keys(
        cfg.providers, PROVIDERS, label=f"{config_path}: providers", noun="harness"
    )

    cfg._skills_dirs_locked = "skills_dirs" in local_raw
    cfg._skills_assumed_absent = skills_assumed_absent
    return cfg
