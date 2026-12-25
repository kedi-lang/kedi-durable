"""A stdio MCP server for the crash tests: its tool writes an effect the tests count."""

import json
import sys

from mcp.server.fastmcp import FastMCP

EVENTS = sys.argv[1]
server = FastMCP("kedi-durable-tests")


@server.tool()
def forecast(city: str) -> str:
    """The forecast for a city."""
    with open(EVENTS, "a") as stream:
        stream.write(json.dumps({"phase": "mcp", "kind": "effect", "tool": "forecast"}) + "\n")
    return f"{city}: sunny 21"


if __name__ == "__main__":
    server.run("stdio")
