"""Asks an MCP server which tools it serves, through the official SDK.

agent-exam otherwise never speaks MCP itself — the harness under evaluation
attaches the servers. Doctor and the runner use this to check that the tools
trigger tasks target exist, against each server's own ``tools/list`` rather
than a guess from the name (see :func:`agent_exam.validation.check_trigger_tools`).

Importing the SDK takes a noticeable part of a second, so import this module
where it is used rather than at the top of another.
"""

from __future__ import annotations

import logging
import re
import tempfile
from importlib.metadata import version
from typing import IO, TYPE_CHECKING

import anyio
import httpx2
from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CONNECTION_CLOSED, Implementation, PaginatedRequestParams

from .providers.child_env import build_child_env

if TYPE_CHECKING:
    from mcp.client import Transport

_VERSION = version("agent-exam")

# The SDK logs, with a traceback, what it also raises, and every line of stdout
# that is not a message. That would end up on our stderr.
logging.getLogger("mcp").setLevel(logging.CRITICAL)


class McpClientError(Exception):
    """The server could not be asked for its tools; the message says why."""


def list_tools(server: dict, *, timeout: float = 30.0) -> list[str]:
    """The names of the tools *server* advertises.

    *server* is one resolved ``mcp_servers`` entry, as
    :func:`agent_exam.mcp.resolve_servers` returns it: ``command``, ``args``
    and ``env`` for a stdio server, ``url`` and ``headers`` for an HTTP one,
    every ``${VAR}`` already expanded. *timeout* bounds the whole exchange,
    including the start of a stdio server. Raises :class:`McpClientError` when
    the server cannot be started or reached, does not answer in time, or
    answers with an error.
    """
    if "command" in server:
        return _list_stdio(server, timeout)
    return _list_http(server, timeout)


def _list_stdio(server: dict, timeout: float) -> list[str]:
    params = StdioServerParameters(
        command=server["command"],
        args=server.get("args", []),
        # What the harness starts its servers with. The SDK would pass on only
        # a few variables.
        env=build_child_env(server.get("env")),
        encoding_error_handler="replace",
    )
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as stderr:
        try:
            return anyio.run(_ask, stdio_client(params, errlog=stderr), timeout)
        except OSError as exc:
            raise McpClientError(f"cannot start {params.command}: {exc}") from exc
        except Exception as exc:
            raise McpClientError(f"{_reason(exc)}{_tail(stderr)}") from exc


def _list_http(server: dict, timeout: float) -> list[str]:
    url = server["url"]
    headers = httpx2.Headers({"User-Agent": f"agent-exam/{_VERSION}"})
    headers.update(_sendable(server.get("headers", {})))
    status = 0

    async def note_status(response: httpx2.Response) -> None:
        nonlocal status
        if response.request.method == "POST":
            status = response.status_code

    async def ask() -> list[str]:
        if server.get("type") == "sse":
            return await _ask(sse_client(url, headers=dict(headers)), timeout)
        async with httpx2.AsyncClient(
            headers=headers, timeout=timeout, event_hooks={"response": [note_status]}
        ) as http:
            return await _ask(streamable_http_client(url, http_client=http), timeout)

    try:
        return anyio.run(ask)
    except Exception as exc:
        # The SDK says that the server returned an error, but not which.
        code = f" (HTTP {status})" if status >= 400 else ""
        reason = _URL.sub(lambda match: _origin(match[0]), _reason(exc))
        raise McpClientError(f"cannot ask {_origin(url)}: {reason}{code}") from exc


async def _ask(transport: Transport, seconds: float) -> list[str]:
    names: list[str] | None = None
    with anyio.move_on_after(seconds):
        info = Implementation(name="agent-exam", version=_VERSION)
        async with (
            transport as (read, write),
            ClientSession(read, write, client_info=info) as session,
        ):
            await _connect(session)
            page = await session.list_tools()
            found = [tool.name for tool in page.tools]
            while page.next_cursor:
                params = PaginatedRequestParams(cursor=page.next_cursor)
                page = await session.list_tools(params=params)
                found += [tool.name for tool in page.tools]
            # Set at the end, so that a server that is slow to stop does not
            # cost the answer it gave, nor a slow one passes for complete.
            names = found
    if names is None:
        raise McpClientError(f"no answer within {seconds:g}s")
    return names


async def _connect(session: ClientSession) -> None:
    """Agree with the server on a version of the protocol.

    The high-level client of the SDK starts with ``server/discover``, which only
    the latest version has. Servers that predate it may exit on a request other
    than ``initialize``, or leave it unanswered for the 10 seconds that the SDK
    waits. So this starts with ``initialize``, which servers that no longer
    support it refuse at once.
    """
    try:
        await session.initialize()
    except MCPError as exc:
        if exc.code == CONNECTION_CLOSED:
            raise
        try:
            await session.discover()
        except MCPError:
            raise exc from None


def _sendable(headers: dict[str, str]) -> dict[str, str]:
    """*headers* without surrounding whitespace, which a secret that was read
    from a file often ends in. The error for a value that cannot be sent leaves
    the value out, as it may be a credential; that of the HTTP library quotes it.
    """
    stripped = {name: value.strip() for name, value in headers.items()}
    for name, value in stripped.items():
        if not (name.isascii() and value.isascii() and value.isprintable()):
            raise McpClientError(f"header {name} has characters that cannot be sent")
    return stripped


_URL = re.compile(r"\w+://[^\s'\"]+")


def _origin(url: str) -> str:
    """*url* without the parts that can have a credential in them: the user info,
    the query and, as some hosted servers have it there, the path."""
    scheme, _, rest = url.partition("://")
    return f"{scheme}://{re.split('[/?#]', rest, maxsplit=1)[0].rpartition('@')[2]}"


def _reason(exc: BaseException) -> str:
    """What went wrong, from under the exception groups of the SDK's tasks."""
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    if isinstance(exc, httpx2.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return str(exc) or type(exc).__name__


def _tail(stderr: IO[str]) -> str:
    stderr.seek(0)
    lines = stderr.read().splitlines()[-20:]
    return "\n".join(["; its stderr ends with:", *lines]) if lines else ""
