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
import os
import tempfile
from importlib.metadata import version
from typing import IO, TYPE_CHECKING

import anyio
import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Implementation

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
        # The SDK passes on only a few variables unless told otherwise.
        env={**os.environ, **server.get("env", {})},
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
        raise McpClientError(f"cannot ask {url}: {_reason(exc)}{code}") from exc


async def _ask(transport: Transport, seconds: float) -> list[str]:
    names: list[str] | None = None
    with anyio.move_on_after(seconds):
        client_info = Implementation(name="agent-exam", version=_VERSION)
        async with Client(transport, client_info=client_info) as client:
            page = await client.list_tools()
            found = [tool.name for tool in page.tools]
            while page.next_cursor:
                page = await client.list_tools(cursor=page.next_cursor)
                found += [tool.name for tool in page.tools]
            # Set at the end, so that a server that is slow to stop does not
            # cost the answer it gave, nor a slow one passes for complete.
            names = found
    if names is None:
        raise McpClientError(f"no answer within {seconds:g}s")
    return names


def _sendable(headers: dict[str, str]) -> dict[str, str]:
    """*headers* without surrounding whitespace, which a secret that was read
    from a file often ends in. The error for a value that cannot be sent leaves
    the value out, as it may be a credential; that of the HTTP library quotes it.
    """
    stripped = {name: value.strip() for name, value in headers.items()}
    for name, value in stripped.items():
        if not (value.isascii() and value.isprintable()):
            raise McpClientError(f"header {name} has characters that cannot be sent")
    return stripped


def _reason(exc: BaseException) -> str:
    """What went wrong, from under the exception groups of the SDK's tasks."""
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__


def _tail(stderr: IO[str]) -> str:
    stderr.seek(0)
    lines = stderr.read().splitlines()[-20:]
    return "\n".join(["; its stderr ends with:", *lines]) if lines else ""
