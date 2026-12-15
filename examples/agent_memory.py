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
        command=sys.executable, args=["-m", "elephas", "--db", str(database), "mcp"]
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
        action = {"tool": "print_preview", "arguments": {"paper": "A4", "copies": 1}}
        (plan,) = await call(client, "checkpoint", topic="print", goal="Print the A4 edition",
                             receipts=["ev://" + prior["id"]], action=action)
        bound = {"topic": "print", "checkpoint_id": plan["id"]}
        (matched,) = await call(client, "preflight", **bound, action=action)
        assert matched["ok"]
        changed = {"tool": "print_preview", "arguments": {"paper": "A4", "copies": 10}}
        (blocked,) = await call(client, "preflight", **bound, action=changed)
        assert blocked == {"ok": False, "reason": "action_changed"}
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
        (stale,) = await call(client, "preflight", **bound, action=action)
        assert not stale["ok"] and stale["reason"] == "receipt_review"
        print("Preflight flagged a changed copy count and a superseded rule across two MCP sessions.")
        (versions,) = await call(client, "check_revisions", receipts=[prior["id"]])
        assert not versions["ok"] and versions["items"][0]["current_receipt"] == "ev://" + current["id"]
        hits = await call(client, "recall", query="print format", owner_only=True)
        hit = hits[0]
        assert hit["id"] == current["id"] and hit["quote"] == correction
        chain = await call(client, "revisions", receipt=hit["id"])
        assert [row["quote"] for row in chain] == [first, correction]
        for row in chain:
            print(f"{row['source']}  {row['quote']}")
        print(f"Current decision: {hit['quote']}")
        summary = "Use A5 for print. Do not keep the PDF at A4."
        (report,) = await call(client, "resume", task="Print format", summary=summary)
        assert report["checkpoint"] is None and report["revision_check"] == versions
        assert "CHECKPOINT WITHHELD" in report["resume_brief"]
        (finding,) = report["summary_audit"]["needs_review"]
        assert finding["id"] == current["id"]
        assert finding["changed_qualifiers"] == ["negation"]
        (brief,) = await call(client, "resume", task="Print format", summary=summary, brief_only=True)
        assert set(brief) == {"resume_brief"}
        assert "VERIFY NEGATION" in brief["resume_brief"] and correction in brief["resume_brief"]
        print("The handoff reversed the PDF rule. Verified the original quote in the short brief.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory) / "project.sqlite"))
