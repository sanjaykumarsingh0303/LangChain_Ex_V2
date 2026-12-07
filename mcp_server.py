"""A separate program that offers one tool over MCP.

mcp_client.py starts this file and calls add. This file is not the agent.
"""

from fastmcp import FastMCP

mcp = FastMCP("notes")


@mcp.tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


if __name__ == "__main__":
    mcp.run()
