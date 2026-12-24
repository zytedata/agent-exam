from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from ...mcp import (
    as_identifier,
    canonical_server_prefix,
    join_canonical_tool_name,
    split_canonical_tool_name,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

_MAX_NAME_LENGTH = 64


class ToolNames:
    """Restores the names of MCP tools that pi rewrites.

    pi spells an MCP tool ``mcp__<server>__<tool>`` as well, but with every
    character that a script identifier cannot hold replaced by ``_``, so
    ``get-doc`` of ``my-files`` becomes ``mcp__my_files__get_doc``. A name that
    is too long, or that several tools would have, ends in a hash instead.

    The original names come with the result of a call that ran. Until one has,
    the *target* of the trigger being run is recognized by what pi makes of it,
    and for any other tool only the server can be restored, by looking it up
    among the attached *servers*.
    """

    def __init__(self, servers: Iterable[str] = (), target: str | None = None) -> None:
        self._servers = tuple(servers)
        self._known: dict[str, str] = {}
        if target:
            target_server, tool = split_canonical_tool_name(target)
            for server in self._servers if target_server is None else (target_server,):
                for name in _spellings(server, tool):
                    self._known[name] = join_canonical_tool_name(server, tool)

    def learn(self, name: str, details: object) -> None:
        """Take the original names from the *details* of a call to *name*."""
        if not name.startswith("mcp__") or not isinstance(details, dict):
            return
        server, tool = details.get("server"), details.get("tool")
        if isinstance(server, str) and isinstance(tool, str) and server and tool:
            self._known[name] = join_canonical_tool_name(server, tool)

    def canonical(self, name: str) -> str:
        if name in self._known:
            return self._known[name]
        for server in self._servers:
            prefix = canonical_server_prefix(as_identifier(server)) + "__"
            if name.startswith(prefix):
                return join_canonical_tool_name(server, name[len(prefix) :])
        return name


def _spellings(server: str, tool: str) -> Iterator[str]:
    """Yield the names pi may give *tool*, as `createMcpToolName` in its
    ``pi-mcp`` package makes them."""
    name = as_identifier(join_canonical_tool_name(server, tool))
    if len(name) <= _MAX_NAME_LENGTH:
        yield name
    digest = hashlib.sha256(f"{server}\0{tool}".encode()).hexdigest()[:8]
    yield f"{name[: _MAX_NAME_LENGTH - len(digest) - 1]}_{digest}"
