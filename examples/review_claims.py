"""A correction survives a client restart and never dismisses a real incident."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_memory import call, connect


async def run(path):
    quote = "Oriole exports need my approval first. Sandbox exports are exempt."
    prior = "Oriole exports returned an empty archive. Rebuild the index."
    async with connect(path) as client:
        (note,) = await call(
            client, "remember", title="Export policy", source="workshop/turn-2", quote=quote, message=quote
        )
        (event,) = await call(
            client,
            "learn_correction",
            receipt=note["id"],
            quote=quote,
            prior=prior,
            subject="Oriole",
            action="exports",
        )
        assert event["created"] and event["advisory_only"]
    async with connect(path) as client:
        (review,) = await call(
            client,
            "review_claims",
            claims=[
                {"text": "Review the alerts."},
                {"text": "Oriole exports timed out.", "draft": "Rebuild the index."},
                {"text": "Finch exports timed out."},
                {"text": "Oriole exports failed after approval.", "prerequisite_met": True},
                {"text": "Oriole exports failed and customers lost access.", "impact": True},
            ],
        )
        assert review["advisory_only"]
        items = review["items"]
        assert [r["decision"] for r in items] == [
            "no_match",
            "check_prerequisite",
            "no_match",
            "investigate",
            "preserve_incident",
        ]
        assert items[1]["evidence"][0]["quote"] == quote
        assert items[1]["draft_check"] == "review_missing_quote"
        assert all(item["preserve_observations"] for item in items)
        (stats,) = await call(client, "replay_corrections")
        assert stats["current"] == 1 and stats["later_cases"] == 0
        assert stats["synthetic_checks"]["passed"] == stats["synthetic_checks"]["checks"] == 7
        (removed,) = await call(client, "withdraw_correction", receipt=note["id"])
        assert removed["removed"]
        (checked,) = await call(client, "check_revisions", receipts=[note["id"]])
        assert checked["ok"]
        print("Two MCP sessions, five claim decisions and one reversible correction passed.")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        asyncio.run(run(Path(temp) / "test.sqlite"))
