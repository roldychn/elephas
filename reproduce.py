"""Run with Python 3.11+ and elephas-mcp 0.5.1 or 0.6.0. Uses fictional data."""
from pathlib import Path
from tempfile import TemporaryDirectory

from elephas.context_pack import build_resume_pack
from elephas.store import Notebook

with TemporaryDirectory() as work:
    notebook = Notebook(Path(work) / "example.sqlite")
    rule = "Only run after 03:15 UTC."
    notebook.remember(title="Ship", quote=rule, source="s", pinned=True,
                      at="2025-01-01T01:00:00Z")
    notebook.remember(title="Metrics", quote="Telemetry history and " + "example event " * 680,
                      source="s")
    notebook.save_checkpoint(topic="storage", goal="Restore storage",
                             rejected=["x" * 350 for _ in range(6)])
    result = build_resume_pack(notebook, "telemetry", topic="storage", token_budget=256)
    print("Estimated tokens:", result["estimated_tokens"])
    print("Pinned quote present:", rule in result["resume_brief"])
