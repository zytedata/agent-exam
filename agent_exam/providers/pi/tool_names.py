from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ...mcp import (
    canonical_server_prefix,
    join_canonical_tool_name,
    split_canonical_tool_name,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


class ToolNames:
    """Restores the names of MCP tools that pi rewrites.

    pi spells an MCP tool ``mcp__<server>__<tool>`` as well, but with every
    character that a script identifier cannot hold replaced by ``_``, so
    ``get-doc`` of ``my-files`` becomes ``mcp__my_files__get_doc``. The
    original names come with the result of a call that ran. Until one has, the
    server is looked up among the attached *servers*, and the tool can only be
    recognized if it is the *target* of the trigger being run.
    """

    def __init__(self, servers: Iterable[str] = (), target: str | None = None) -> None:
        self._servers = tuple(servers)
        self._target_tool = split_canonical_tool_name(target)[1] if target else None
        self._seen: dict[str, str] = {}

    def learn(self, name: str, details: object) -> None:
        """Take the original names from the *details* of a call to *name*."""
        if not name.startswith("mcp__") or not isinstance(details, dict):
            return
        server, tool = details.get("server"), details.get("tool")
        if isinstance(server, str) and isinstance(tool, str) and server and tool:
            self._seen[name] = join_canonical_tool_name(server, tool)

    def canonical(self, name: str) -> str:
        if name in self._seen:
            return self._seen[name]
        for server in self._servers:
            prefix = canonical_server_prefix(_identifier(server)) + "__"
            if name.startswith(prefix):
                tool = name[len(prefix) :]
                if self._target_tool and _identifier(self._target_tool) == tool:
                    tool = self._target_tool
                return join_canonical_tool_name(server, tool)
        return name


def _identifier(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)
