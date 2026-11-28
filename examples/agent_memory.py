"""Follow a print decision across two MCP client sessions in a temporary notebook."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect(database):
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "fieldnote", "--db", str(database), "mcp"]
    )
    async with (
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer) as client,
    ):
        await client.initialize()
        yield client


async def call(client, name, **arguments):
    response = await client.call_tool(name, arguments)
    if response.isError:
        raise RuntimeError(f"{name}: {response.content}")
    return [json.loads(item.text) for item in response.content]


async def run(database):
    title = "Print format"
    first = "Use A4 for the print edition."
    correction = "Use A5 for print. Keep the PDF at A4."
    async with connect(database) as client:
        (prior,) = await call(
            client,
            "remember",
            title=title,
            quote=first,
            message=first,
            source="Print review / turn 1",
        )
        (current,) = await call(
            client,
            "remember",
            title=title,
            quote=correction,
            message=correction,
            source="Print review / turn 3",
            replaces=prior["id"],
        )

    async with connect(database) as client:
        hits = await call(client, "recall", query="print format", owner_only=True)
        hit = hits[0]
        assert hit["id"] == current["id"] and hit["quote"] == correction
        chain = await call(client, "revisions", receipt=hit["id"])
        assert [row["quote"] for row in chain] == [first, correction]
        for row in chain:
            print(f"{row['source']}  {row['quote']}")
        print(f"Current decision: {hit['quote']}")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory) / "project.sqlite"))
