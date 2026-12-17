"""Start the server over stdio and call its tools, as any MCP client would.

    python client_demo.py
"""

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

CALLS = [
    ("classify_request", {"message": "J'ai été débité deux fois pour la même consultation."}),
    ("search_knowledge_base", {"query": "double paiement", "top_k": 1}),
    ("classify_document", {"filename": "resultat_analyse_medicale.md"}),
    ("usage_stats", {}),
    ("ask_llm", {"prompt": "Bonjour", "provider": "gemini"}),  # refused unless ALLOW_CLOUD=true
]


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("server.py"))],
        env=dict(os.environ),
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        print("Tools:", ", ".join(tool.name for tool in tools))
        for name, arguments in CALLS:
            result = await session.call_tool(name, arguments)
            print(f"\n> {name} {arguments}")
            print("\n".join(block.text for block in result.content))


asyncio.run(main())
