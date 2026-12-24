from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .config import McpOAuth, McpStdioServer
from .env_refs import PROJECT_ROOT_VAR, env_refs, expand_env_refs
from .errors import UsageError
from .oauth import expires_in, has_login, post, refresh_login
from .schemas import CheckResult
from .trajectory_walk import iter_tool_calls

if TYPE_CHECKING:
    from collections.abc import Iterable, MutableMapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from .config import Config, McpServerConfig
    from .providers.base import Provider
    from .schemas import RunResult, Turn
    from .tasks import Task


def _resolves_command(command: str, project_root: Path) -> bool:
    """Whether *command* names an executable. One that refers to an unset
    variable passes, as that is reported on its own."""
    try:
        command = expand_env_refs(command, "command", project_root)
    except UsageError:
        return True
    return shutil.which(command) is not None


def _oauth_ref_values(oauth: McpOAuth) -> tuple[str, ...]:
    values = (oauth.token_url, oauth.client_id, oauth.client_secret, oauth.scope)
    return tuple(v for v in values if v)


def _fetch_oauth_token(
    oauth: McpOAuth, where: str, project_root: Path
) -> tuple[str, int | None]:
    """Run *oauth*'s client credentials grant and return the access token
    and its lifetime."""
    token_url = expand_env_refs(oauth.token_url, f"{where}.token_url", project_root)
    body = {
        "grant_type": "client_credentials",
        "client_id": expand_env_refs(
            oauth.client_id, f"{where}.client_id", project_root
        ),
        "client_secret": expand_env_refs(
            oauth.client_secret, f"{where}.client_secret", project_root
        ),
    }
    if oauth.scope:
        body["scope"] = expand_env_refs(oauth.scope, f"{where}.scope", project_root)
    payload = post(token_url, body, where)
    token = payload.get("access_token")
    if not token:
        raise UsageError(
            f"{where}: token response from {token_url} has no access_token"
        )
    return token, expires_in(payload)


# The access token of each OAuth server, by server name, as
# ``{"token", "lifetime", "expires_at"}``. The pool workers of a run replace
# both of these with proxies they share, so that they all mint through one
# cache under one lock; on their own they serve a single process.
_TOKENS: MutableMapping[str, dict] = {}
_TOKEN_LOCK: AbstractContextManager = threading.Lock()

# The share of its life a token has left when it is as good as a new one.
_FRESH = 0.8


def use_token_cache(
    tokens: MutableMapping[str, dict], lock: AbstractContextManager
) -> None:
    """Mint OAuth access tokens through *tokens*, guarded by *lock*.

    Refreshing a stored login rotates the refresh token, and an authorization
    server that detects replay revokes the whole family when a superseded one
    arrives — so the processes a run fans out to have to mint through one
    cache, behind one lock, rather than each asking for a token of its own.
    """
    global _TOKENS, _TOKEN_LOCK
    _TOKENS, _TOKEN_LOCK = tokens, lock


def held_tokens() -> dict[str, dict]:
    """The tokens minted so far, to start another process's cache from."""
    return dict(_TOKENS)


def token_lifetimes() -> dict[str, int]:
    """How long the access token held for each OAuth server lives, as the
    grant that minted it declared."""
    return {
        name: entry["lifetime"]
        for name, entry in _TOKENS.items()
        if entry["lifetime"] is not None
    }


def oauth_servers(cfg: Config, names: list[str] | None = None) -> list[str]:
    """The selected servers that obtain their token through OAuth.

    *names* selects a subset of ``cfg.mcp_servers`` the way
    :py:func:`resolve_servers` does.
    """
    return [name for name, s in _selected(cfg, names).items() if s.oauth is not None]


def renew_tokens(cfg: Config, names: list[str] | None, budget: float) -> None:
    """Have every selected OAuth server hold a token that is good for *budget*
    seconds, or, if its tokens are shorter-lived than that, a fresh one."""
    for name in oauth_servers(cfg, names):
        _oauth_token(cfg.mcp_servers[name], name, cfg.project_root, budget)


def _live_token(name: str, budget: float) -> dict | None:
    entry = _TOKENS.get(name)
    if entry is None or entry["lifetime"] is None:
        return entry
    left = entry["expires_at"] - time.time()
    # Without the second bound a token that never lasts for the budget would
    # be minted anew for each of the attempts that start together.
    return entry if left > min(budget, entry["lifetime"] * _FRESH) else None


def _oauth_token(
    server: McpServerConfig, name: str, project_root: Path, budget: float = 0
) -> str:
    """The access token for *server*, minted when the held one does not last
    for *budget* seconds.

    A grant that declares no lifetime is taken to outlast the run, since
    there is nothing to say when to mint the next one.
    """
    entry = _live_token(name, budget)
    if entry is not None:
        return entry["token"]
    where = f"mcp_servers.{name}.oauth"
    with _TOKEN_LOCK:
        # Another process may have minted while this one waited for the lock.
        entry = _live_token(name, budget)
        if entry is None:
            requested_at = time.time()
            if server.oauth.client_secret is not None:
                token, lifetime = _fetch_oauth_token(server.oauth, where, project_root)
            else:
                token, lifetime = refresh_login(server.url, name, where)
            entry = {
                "token": token,
                "lifetime": lifetime,
                "expires_at": requested_at + (lifetime or 0),
            }
            _TOKENS[name] = entry
    return entry["token"]


def _selected(cfg: Config, names: list[str] | None) -> dict:
    if names is None:
        return dict(cfg.mcp_servers)
    return {name: cfg.mcp_servers[name] for name in names}


def resolve_servers(cfg: Config, names: list[str] | None = None) -> dict[str, dict]:
    """Return the selected servers as MCP JSON, with ``${VAR}`` expanded.

    *names* selects a subset of ``cfg.mcp_servers``; ``None`` selects all of
    them. Raises :py:class:`UsageError` when a referenced environment
    variable is unset, so a missing credential surfaces before the agent
    runs rather than as a tool failure mid-task. A stdio server's
    ``command``/``args`` also get ``${PROJECT_ROOT}`` expanded, the builtin
    ``${VAR}`` case handled by :py:func:`expand_env_refs`.

    A server carrying ``oauth`` obtains its access token here — from the
    client credentials grant, or by refreshing its stored login — and exports
    it into ``os.environ[oauth.env_var]``, ahead of the server's own
    ``env``/``headers`` expansion below, so a ``${VAR}`` reference to it
    resolves like any other credential.
    """
    out: dict[str, dict] = {}
    for name, server in _selected(cfg, names).items():
        data = server.model_dump()
        data.pop("oauth", None)
        if server.oauth is not None:
            os.environ[server.oauth.env_var] = _oauth_token(
                server, name, cfg.project_root
            )
        if isinstance(server, McpStdioServer):
            # Optional in the MCP JSON everyone copy-pastes, and rejected
            # by some harnesses' own config schemas.
            data.pop("type")
            data["command"] = expand_env_refs(
                data["command"], f"mcp_servers.{name}.command", cfg.project_root
            )
            data["args"] = [
                expand_env_refs(v, f"mcp_servers.{name}.args[{i}]", cfg.project_root)
                for i, v in enumerate(data["args"])
            ]
        for key in ("env", "headers"):
            if key in data:
                data[key] = {
                    k: expand_env_refs(
                        v, f"mcp_servers.{name}.{key}.{k}", cfg.project_root
                    )
                    for k, v in data[key].items()
                }
        out[name] = data
    return out


def render_mcp_json(run_tmp_root: Path, servers: dict[str, dict]) -> Path:
    """Write *servers* as an MCP config file and return its path.

    The file lands directly under *run_tmp_root*, next to the attempt cwd
    rather than in it, so a rendered credential is not archived with the
    run's artifacts. The name is random so that the configs of the several
    server sets a run attaches cannot collide.
    """
    path = run_tmp_root / f"{uuid.uuid4().hex[:12]}.mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}))
    return path


def stage_mcp_json(run_tmp_root: Path, cfg: Config, servers: list[str] | None) -> dict:
    """Resolve and render *servers* as an MCP JSON file, for providers whose
    CLI takes one as a flag argument (Claude Code's ``--mcp-config``,
    Copilot CLI's ``--additional-mcp-config``).
    """
    resolved = resolve_servers(cfg, servers)
    if not resolved:
        return {}
    return {
        "mcp_config_path": render_mcp_json(run_tmp_root, resolved),
        "mcp_server_names": sorted(resolved),
    }


@dataclass(frozen=True)
class ToolInventory:
    """What the servers asked say they serve, for the trigger tool checks.

    ``tools`` maps each server that answered to its tool names; ``errors``
    maps each one that could not be asked to the reason, so the checks
    leave the targets it might serve alone and doctor can say why.
    """

    tools: dict[str, frozenset[str]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def tool_inventory(
    cfg: Config, names: Iterable[str], *, timeout: float = 30.0
) -> ToolInventory:
    """Ask each server in *names* for its tools.

    Each is resolved the way the harness gets it — ``${VAR}`` expanded, an
    OAuth token minted — and asked over its own transport. A server that
    cannot be resolved or answered lands in ``errors`` rather than failing
    the lot: the others' listings are still worth checking against. So does one
    that lists no tools, as it may announce them only later, once it has
    connected to the servers behind it.
    """
    inventory = ToolInventory()
    names = sorted(set(names))
    if not names:
        return inventory

    # Not at the top, as importing the MCP SDK is slow.
    from .mcp_client import list_tools

    for name in names:
        try:
            (resolved,) = resolve_servers(cfg, [name]).values()
            tools = list_tools(resolved, timeout=timeout)
        except Exception as exc:
            inventory.errors[name] = str(exc) or type(exc).__name__
            continue
        if tools:
            inventory.tools[name] = frozenset(tools)
        else:
            inventory.errors[name] = "it lists no tools"
    return inventory


_CANONICAL_PREFIX = "mcp__"
_SEPARATORS = ("__", "_", "-")
_ANY_SERVER = "*"


def join_canonical_tool_name(server: str, tool: str) -> str:
    """Build the canonical ``mcp__<server>__<tool>`` spelling of a call.

    The one place that joins *server* and *tool* this way, so a harness that
    reports them as separate fields (rather than one joined string) doesn't
    hand-rolled its own copy of the format.
    """
    return f"{_CANONICAL_PREFIX}{server}__{tool}"


def canonical_server_prefix(server: str) -> str:
    """Build the ``mcp__<server>`` prefix that names every tool of *server*.

    What Claude Code's ``--allowed-tools`` expects to pre-approve a whole
    MCP server rather than one tool of it.
    """
    return f"{_CANONICAL_PREFIX}{server}"


def split_canonical_tool_name(name: str) -> tuple[str | None, str]:
    """Split a canonical MCP tool name into its server and tool. The server
    is `None` for a target that stands for the tool on any server."""
    server, _, tool = name[len(_CANONICAL_PREFIX) :].partition("__")
    return (None if server == _ANY_SERVER else server), tool


def canonical_tool_server(name: str) -> str | None:
    """The server *name* belongs to, if it is a canonical MCP tool name of
    one particular server."""
    if not is_mcp_tool(name):
        return None
    return split_canonical_tool_name(name)[0]


def _match_server(bare: str, servers: list[str]) -> tuple[str, str] | None:
    # Longest first, so a server named `github` doesn't claim a tool of
    # `github-actions`.
    for server in servers:
        for separator in _SEPARATORS:
            prefix = f"{server}{separator}"
            if bare.startswith(prefix):
                return server, bare[len(prefix) :]
    return None


def canonical_tool_name(name: str, servers: Iterable[str]) -> str:
    """Rewrite an MCP tool name into Claude Code's ``mcp__<server>__<tool>``.

    For harnesses that report an MCP call as one joined string and nothing
    else, so the only way back to the server is to match the configured
    names against the spellings in use. A name that belongs to no
    configured server is returned unchanged.

    Harnesses that name the server in a field of their own resolve the call
    from that field instead; this guesses, and a native tool whose name
    happens to start with a server name would be guessed wrong.
    """
    if name.startswith(_CANONICAL_PREFIX):
        return name
    servers = sorted(servers, key=len, reverse=True)
    match = _match_server(name, servers)
    if match is None and name.startswith(("mcp_", "mcp-")):
        # A generic `mcp_`/`mcp-` marker some harnesses add on top of the
        # server name, tried only once the name itself matches no
        # configured server outright, so a server actually named `mcp`
        # still resolves from the name as given.
        match = _match_server(name[4:], servers)
    if match is None:
        return name
    server, tool = match
    return join_canonical_tool_name(server, tool)


def is_mcp_tool(name: str) -> bool:
    """Whether *name* is an MCP tool in its canonical spelling."""
    return name.startswith(_CANONICAL_PREFIX)


def mcp_tool_target(tool: str, server: str | None) -> str:
    """Spell the tool a task or assertion targets, in the canonical form
    calls are compared against. Without *server*, the target stands for
    *tool* on whichever server serves one.
    """
    return join_canonical_tool_name(server or _ANY_SERVER, tool)


def as_identifier(tool: str) -> str:
    """Spell *tool* the way harnesses do that cannot show the model its name as
    it is, for a hyphen or a dot in it."""
    return re.sub(r"[^A-Za-z0-9_]", "_", tool)


def same_tool_name(one: str, other: str) -> bool:
    """Whether two names, without their server, are of the same tool.

    A server may use characters in the name of a tool that not every harness
    can offer to the model. Claude Code and OpenCode offer ``docs.search`` as
    ``docs_search``, and Pi does the same to ``docs-search``, while Copilot CLI
    reports both as they are. What the server calls the tool is not always known
    then, so names are told apart only by what :func:`as_identifier` keeps.
    """
    return as_identifier(one) == as_identifier(other)


def is_mcp_tool_target(name: str, target: str) -> bool:
    """Whether a call to *name* is a call to the tool *target* spells."""
    if name == target:
        return True
    if not is_mcp_tool(name):
        return False
    server, tool = split_canonical_tool_name(name)
    target_server, target_tool = split_canonical_tool_name(target)
    return target_server in (None, server) and same_tool_name(tool, target_tool)


def settles_tool_trigger(name: str, target: str, negative: bool) -> bool:
    """Whether a call to *name* settles a trigger aimed at tool *target*.

    The target itself always does. A positive case is settled by a call to
    any MCP tool: the case grades on the first one, so reaching for another
    server's tool answers it just as decisively. A negative case has to run
    the turn out, since the agent can call one MCP tool and still reach for
    the target afterwards.
    """
    return is_mcp_tool_target(name, target) or (not negative and is_mcp_tool(name))


def canonicalize_tool_names(trajectory: list[Turn], servers: Iterable[str]) -> None:
    """Rename every MCP tool call in *trajectory* to its canonical spelling,
    in place, so one ``tool_called:`` line grades on any harness.
    """
    servers = list(servers)
    for call in iter_tool_calls(trajectory):
        call.name = canonical_tool_name(call.name, servers)


def _planned(cfg: Config, tasks: Iterable[Task]) -> dict[str, McpServerConfig]:
    names: set[str] = set()
    for task in tasks:
        if task.mcp_servers is None:
            return _selected(cfg, None)
        names.update(task.mcp_servers)
    return _selected(cfg, sorted(names))


def _login_problem(servers: dict[str, McpServerConfig]) -> str | None:
    """What keeps the stored logins from serving *servers*, if anything."""
    try:
        not_logged_in = sorted(
            name
            for name, server in servers.items()
            if server.oauth is not None
            and server.oauth.client_secret is None
            and not has_login(server.url)
        )
    except UsageError as exc:
        return str(exc)
    if not not_logged_in:
        return None
    return "not logged in: " + ", ".join(
        f"{name} (run `agent-exam mcp login {name}`)" for name in not_logged_in
    )


def preflight(
    cfg: Config, provider: Provider, tasks: Iterable[Task] | None = None
) -> list[CheckResult]:
    """Static checks for the MCP servers in play: stdio commands resolve on
    ``PATH``, referenced environment variables are set, and the selected
    harness can actually attach servers.

    *tasks* narrows the checks to the servers those tasks attach between
    them, so a credentialed server that no selected task asks for does not
    stand in the way of the run. ``None`` checks every configured server.
    """
    servers = cfg.mcp_servers if tasks is None else _planned(cfg, tasks)
    if not servers:
        return []

    if not provider.supports_mcp:
        return [
            CheckResult(
                name="mcp servers supported",
                status="WARN",
                hint=(
                    f"{provider.name} attaches no MCP servers, so the "
                    f"{len(servers)} configured under mcp_servers: "
                    "do nothing in this run"
                ),
            )
        ]

    results: list[CheckResult] = []

    if not provider.reports_mcp_connections:
        results.append(
            CheckResult(
                name="mcp connection status",
                status="WARN",
                hint=(
                    f"{provider.name} reports no MCP connection status at "
                    "session start, so a server that fails to attach reads "
                    "as a plain task failure instead of an MCP error"
                ),
            )
        )

    problems = provider.validate_mcp_servers(servers)
    if problems:
        results.append(
            CheckResult(
                name="mcp server configuration",
                status="FAIL",
                hint="; ".join(problems),
            )
        )

    missing_cmd = sorted(
        name
        for name, server in servers.items()
        if isinstance(server, McpStdioServer)
        and not _resolves_command(server.command, cfg.project_root)
    )
    if missing_cmd:
        results.append(
            CheckResult(
                name="mcp server commands",
                status="FAIL",
                hint=f"not on PATH: {', '.join(missing_cmd)}",
            )
        )

    # Exported by the grant itself when the server is resolved, so absent
    # from the environment until then.
    oauth_vars = {
        server.oauth.env_var for server in servers.values() if server.oauth is not None
    }
    missing_vars = sorted(
        {
            var
            for server in servers.values()
            for value in (
                *(
                    (server.command, *server.args)
                    if isinstance(server, McpStdioServer)
                    else ()
                ),
                *getattr(server, "env", {}).values(),
                *getattr(server, "headers", {}).values(),
                *(_oauth_ref_values(server.oauth) if server.oauth is not None else ()),
            )
            for var in env_refs(value)
            if var != PROJECT_ROOT_VAR
            and var not in oauth_vars
            and var not in os.environ
        }
    )
    if missing_vars:
        results.append(
            CheckResult(
                name="mcp server environment",
                status="FAIL",
                hint=f"referenced but unset: {', '.join(missing_vars)}",
            )
        )

    login_problem = _login_problem(servers)
    if login_problem:
        results.append(
            CheckResult(name="mcp server logins", status="FAIL", hint=login_problem)
        )

    if not problems and not missing_cmd and not missing_vars and not login_problem:
        results.append(
            CheckResult(
                name="mcp servers",
                status="OK",
                hint=f"{len(servers)} configured",
            )
        )
    return results


def server_status_map(servers: object) -> dict[str, str] | None:
    """Read a harness's session-start server list as name -> status.

    Claude Code and Copilot CLI both announce the servers they attached as a
    list of ``{"name": ..., "status": ...}`` objects. Anything else reads as
    ``None``, the "the harness said nothing" :py:func:`connection_check`
    passes on.
    """
    if not isinstance(servers, list):
        return None
    return {
        str(s.get("name")): str(s.get("status"))
        for s in servers
        if isinstance(s, dict) and s.get("name")
    }


def connection_check(
    statuses: dict[str, str] | None, expected: Iterable[str] = ()
) -> CheckResult:
    """Report the MCP connection statuses a harness announced at session
    start, against the *expected* server names. A server that failed to
    connect — or that the harness never mentions, because the config never
    reached it — leaves the agent silently without its tools, which reads
    as a skill failure.

    A disabled server that is not expected is left out: it is one the run
    turned off, such as the server that comes with Copilot CLI.

    *statuses* is ``None`` when the harness announces nothing, which says
    nothing either way.
    """
    if statuses is None:
        return CheckResult(
            name="mcp servers connected",
            status="OK",
            hint="harness reports no connection status",
        )
    expected = set(expected)
    statuses = {
        name: status
        for name, status in statuses.items()
        if status != "disabled" or name in expected
    }
    problems = sorted(
        f"{name} ({statuses.get(name) or 'not attached'})"
        for name in {*statuses, *expected}
        if statuses.get(name) != "connected"
    )
    if problems:
        hint = f"did not connect: {', '.join(problems)}"
        if "pending" in statuses.values():
            hint += (
                "; the agent started before they finished connecting, which"
                " Claude Code does in -p mode before 2.1.221, so upgrade it"
            )
        return CheckResult(
            name="mcp servers connected",
            status="FAIL",
            hint=hint,
        )
    if not statuses:
        return CheckResult(
            name="mcp servers connected",
            status="OK",
            hint="no MCP servers attached",
        )
    return CheckResult(
        name="mcp servers connected",
        status="OK",
        hint=f"{len(statuses)} connected at session start",
    )


def probe_connection_check(
    probe_result: RunResult, cfg: Config | None
) -> list[CheckResult]:
    """The `probe_checks` MCP connection check, when *cfg* attaches any
    servers — shared by every provider whose round-trip probe reports
    connection status.
    """
    if cfg is None or not cfg.mcp_servers:
        return []
    return [connection_check(probe_result.mcp_server_status, cfg.mcp_servers)]
