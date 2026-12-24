"""An MCP server built with the official SDK, to check that the client and a
real server understand each other.

Run as ``python sdk_mcp_server.py stdio``, or with ``sse`` or
``streamable-http`` and a port.
"""

from __future__ import annotations

import sys

from mcp.server import MCPServer

server = MCPServer("sdk")


@server.tool()
def search(query: str) -> str:
    return query


@server.tool(name="docs.read")
def read(path: str) -> str:
    return path


if __name__ == "__main__":
    transport, *port = sys.argv[1:]
    if port:
        server.run(transport, port=int(port[0]))
    else:
        server.run(transport)
