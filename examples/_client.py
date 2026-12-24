"""Start the local MCP server in the current Python environment."""
import json
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def session():
    params = StdioServerParameters(command=sys.executable, args=["-m", "brainmu_mcp.server"], env=dict(os.environ))
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        yield client


async def call(client, name, **kwargs):
    result = await client.call_tool(name, kwargs)
    text = result.content[0].text
    if getattr(result, "is_error", False) or getattr(result, "isError", False):
        raise RuntimeError(f"{name} failed. {text}")
    payload = getattr(result, "structured_content", None)
    if isinstance(payload, dict) and "status" in payload:
        return payload
    return json.loads(text)
