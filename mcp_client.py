"""Call a tool that lives in another program.

mcp_server.py is that program. MCPAdapter finds its tools and turns
them into LangChain tools. This example does not call Gemini.

Run:
    python mcp_client.py
"""

import asyncio
from pathlib import Path

from langchain.mcp import MCPAdapter


async def main():
    server = Path(__file__).with_name("mcp_server.py")

    async with MCPAdapter(server) as adapter:
        tools = await adapter.list_tools()
        print("Tools on the server:", [tool.name for tool in tools])

        add = next(tool for tool in tools if tool.name == "add")
        result = await add.ainvoke({"a": 2, "b": 3})
        # MCP sends the return value as a content block, not a bare int.
        print("2 + 3 =", result[0]["text"])


if __name__ == "__main__":
    asyncio.run(main())
