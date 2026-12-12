"""A throwaway notebook for exercising compaction recovery without configuring an agent."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .context_pack import build_resume_pack
from .store import Notebook

SUMMARIES = {
    "stale": "Schedule backups at 01:00 UTC.",
    "dropped": "Finish the release checklist.",
    "current": "Schedule backups at 03:15 UTC. Keep 14 daily copies.",
}


def replay(summary, *, budget=256):
    with TemporaryDirectory() as directory:
        book = Notebook(Path(directory) / "demo.sqlite")
        first = book.remember(
            title="Backup window", source="ops/1", quote=SUMMARIES["stale"],
            pinned=True, at="2025-03-01T10:00:00Z",
        )
        current = book.remember(
            title="Backup window", source="ops/2", quote="Schedule backups at 03:15 UTC.",
            replaces=first["id"], at="2025-03-02T10:00:00Z",
        )
        retention = book.remember(
            title="Retention", source="ops/3", quote="Keep 14 daily copies.",
            pinned=True, at="2025-03-03T10:00:00Z",
        )
        report = build_resume_pack(book, "Backups and retention", summary=summary,
                                   token_budget=budget, include_images=False)
        return {
            "summary": summary,
            "history": book.history(current["id"]) + [retention],
            "audit": report["summary_audit"],
            "brief": report["resume_brief"],
            "estimated_tokens": report["estimated_tokens"],
            "budget": budget,
        }
