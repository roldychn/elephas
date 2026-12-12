import asyncio
import json
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from elephas.context_pack import (
    audit_summary,
    build_context_pack,
    build_resume_pack,
    split_facets,
)
from elephas.retention import is_injected_prompt
from elephas.semantic import calibrate_and_filter
from elephas.spark import retrieve
from elephas.spark import search as spark_search
from elephas.store import Notebook
from elephas.turn import from_turn


class _FakeResponse:
    def __init__(self, payload):
        self._buf = BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self, *args, **kwargs):
        return self._buf.read(*args, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _StubEngine:
    """Minimal GPU-engine stand-in for deterministic CPU unit tests."""

    def __init__(self, logits, cosines=None):
        self.logits = logits
        self.cosines = cosines or {}
        self.rerank_calls = 0

    def sync(self, book):
        return 0

    def rank(
        self,
        db,
        select,
        where,
        args,
        lexical,
        query,
        picture,
        limit,
        *,
        allow_low_confidence=False,
    ):
        rows = [dict(r) for r in db.execute(select + " WHERE " + where, args)]
        if not rows:
            return []
        self.rerank_calls += 1
        cosine_by_id = {r["id"]: self.cosines.get(r["title"], 0.7) for r in rows}
        logit_by_id = {}
        if picture is None:
            for r in rows:
                if not r["image"] and r["title"] in self.logits:
                    logit_by_id[r["id"]] = self.logits[r["title"]]
        ordered = sorted(
            rows,
            key=lambda r: (
                logit_by_id.get(r["id"], -9.0)
                if picture is None and not r["image"]
                else cosine_by_id.get(r["id"], 0.0)
            ),
            reverse=True,
        )
        return calibrate_and_filter(
            ordered,
            cosine_by_id=cosine_by_id,
            logit_by_id=logit_by_id,
            picture_query=picture is not None,
            allow_low_confidence=allow_low_confidence,
        )[:limit]


class AbstentionAndMetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.book = Notebook(self.dir / "notes.sqlite")

    def test_epistemic_metadata_on_current_and_superseded(self):
        first = self.book.remember(
            title="Print format",
            quote="Use A4 for print.",
            source="Review / turn 1",
            at="2025-01-01T12:00:00Z",
        )
        second = self.book.remember(
            title="Print format",
            quote="Use A5 for print.",
            source="Review / turn 2",
            replaces=first["id"],
            at="2025-01-02T12:00:00Z",
        )
        self.assertEqual(second["recorded_at"], "2025-01-02T12:00:00Z")
        self.assertEqual(second["status"], "current")

        hits = self.book.search("print", history=True)
        by_id = {row["id"]: row for row in hits}
        self.assertEqual(by_id[second["id"]]["status"], "current")
        self.assertEqual(by_id[second["id"]]["cautions"], [])
        self.assertEqual(by_id[first["id"]]["status"], "superseded")
        self.assertIn("superseded_revision", by_id[first["id"]]["cautions"])

    def test_reference_caution_and_fts_match_mode(self):
        self.book.remember(
            title="Vendor note",
            quote="Quoted 45 ms latency.",
            source="Vendor PDF",
            role="reference",
        )
        hits = self.book.search("latency", scope="all")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["match_mode"], "fts5")
        self.assertIn("reference_not_owner_decision", hits[0]["cautions"])

    def test_ood_abstention_trailing_pruning_and_override(self):
        self.book.remember(title="Print format", quote="Use A5 for print.", source="s1")
        self.book.remember(
            title="Backup policy", quote="Run backups at 03:00 UTC.", source="s2"
        )

        # Single relevant hit + irrelevant tail note pruned
        engine = _StubEngine({"Print format": -3.42, "Backup policy": -3.79})
        hits = self.book.search("paper size", scope="owner", engine=engine)
        self.assertEqual([h["title"] for h in hits], ["Print format"])
        self.assertEqual(hits[0]["relevance"], "high")
        self.assertEqual(hits[0]["rerank_logit"], -3.42)
        self.assertEqual(hits[0]["cautions"], [])

        # OOD query -> clean empty abstention
        ood_engine = _StubEngine({"Print format": -3.78, "Backup policy": -3.81})
        self.assertEqual(
            self.book.search("favorite coffee beans", scope="owner", engine=ood_engine),
            [],
        )

        # Override escape hatch surfaces borderline matches with explicit caution
        forced = self.book.search(
            "favorite coffee beans",
            scope="owner",
            engine=ood_engine,
            allow_low_confidence=True,
        )
        self.assertEqual(len(forced), 2)
        self.assertTrue(
            all("low_confidence_match" in row["cautions"] for row in forced)
        )

    def test_single_note_notebook_still_abstains_on_ood(self):
        self.book.remember(title="Only note", quote="Use A5 for print.", source="s1")
        ood_engine = _StubEngine({"Only note": -3.76})
        self.assertEqual(
            self.book.search("airline miles", scope="owner", engine=ood_engine), []
        )
        self.assertEqual(ood_engine.rerank_calls, 1)

    def test_injected_prompt_blocked_in_retention_and_turn_import(self):
        self.assertTrue(is_injected_prompt("<heartbeat>check status</heartbeat>"))
        self.assertTrue(is_injected_prompt("<automation-run>sync</automation-run>"))
        self.assertTrue(
            is_injected_prompt("<system-reminder>internal</system-reminder>")
        )
        self.assertFalse(is_injected_prompt("Use A5 for print edition."))

        log = self.dir / "rollout.jsonl"
        events = [
            {
                "type": "response_item",
                "timestamp": "2025-05-04T01:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "<heartbeat>Use A5</heartbeat>"}
                    ],
                },
            }
        ]
        log.write_text(
            "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            from_turn(self.book, log, title="Print", quote="Use A5")

    def test_spark_adapter_preserves_abstention_and_flags(self):
        captured = {}

        def fake_urlopen(req, timeout=40):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResponse(
                {
                    "scope": "owner",
                    "abstained": True,
                    "retrieval_confidence": "none",
                    "epistemic_guidance": "No reliable memory matched.",
                    "chunks": [],
                }
            )

        with patch("elephas.spark.urlopen", side_effect=fake_urlopen):
            res = retrieve(
                "http://127.0.0.1:8080",
                "coffee beans",
                "owner",
                5,
                include_historical=True,
                allow_low_confidence=False,
            )
            self.assertTrue(res["abstained"])
            self.assertEqual(res["retrieval_confidence"], "none")
            self.assertEqual(res["chunks"], [])
            self.assertTrue(captured["body"]["include_historical"])
            self.assertFalse(captured["body"]["allow_low_confidence"])
            self.assertEqual(captured["body"]["candidate_multiplier"], 3)

            chunks = spark_search("http://127.0.0.1:8080", "coffee beans", "owner", 5)
            self.assertEqual(chunks, [])

    def test_mcp_rejects_injected_prompt_and_returns_epistemic_fields(self):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            self.skipTest("agent extra not installed")

        db_path = self.dir / "mcp.sqlite"

        @asynccontextmanager
        async def connect():
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "elephas", "--db", str(db_path), "mcp"],
            )
            async with (
                stdio_client(server) as (reader, writer),
                ClientSession(reader, writer) as client,
            ):
                await client.initialize()
                yield client

        async def exercise():
            async with connect() as client:
                bad = await client.call_tool(
                    "remember",
                    {
                        "title": "Leak",
                        "quote": "check status",
                        "message": "<heartbeat>check status</heartbeat>",
                        "source": "auto",
                    },
                )
                self.assertTrue(bad.isError)

                good = await client.call_tool(
                    "remember",
                    {
                        "title": "Print",
                        "quote": "Use A5 for print.",
                        "message": "Use A5 for print.",
                        "source": "turn 1",
                    },
                )
                self.assertFalse(good.isError)

                hits = await client.call_tool(
                    "recall",
                    {"query": "print", "owner_only": True, "include_history": False},
                )
                self.assertFalse(hits.isError)
                payload = json.loads(hits.content[0].text)
                self.assertEqual(payload["status"], "current")
                self.assertIn("recorded_at", payload)
                self.assertEqual(payload["match_mode"], "fts5")

                empty = await client.call_tool(
                    "recall",
                    {"query": "unrelated topic", "owner_only": True},
                )
                self.assertFalse(empty.isError)
                self.assertEqual(empty.content, [])

        asyncio.run(exercise())


    def test_context_pack_multifacet_diffs_and_pinned(self):
        v1 = self.book.remember(
            title="Print format",
            quote="Use A4 for print.",
            source="Sprint 1",
            at="2025-01-01T10:00:00Z",
        )
        v2 = self.book.remember(
            title="Print format",
            quote="Use A5 for print. Keep PDF at A4.",
            source="Sprint 4",
            replaces=v1["id"],
            at="2025-01-10T10:00:00Z",
        )
        self.book.remember(
            title="Backup schedule",
            quote="Run SQLite backups at 03:00 UTC off-site.",
            source="Sprint 2",
            at="2025-01-05T10:00:00Z",
        )
        pin_v1 = self.book.remember(
            title="Release discipline",
            quote="Never retag a published release.",
            source="Sprint 3",
            at="2025-01-06T10:00:00Z",
            pinned=True,
        )
        # Revision inherits pinned=True automatically when pinned is omitted
        pin_v2 = self.book.remember(
            title="Release discipline",
            quote="Never retag a published release; bump version and verify SHA256SUMS.",
            source="Sprint 5",
            replaces=pin_v1["id"],
            at="2025-01-12T10:00:00Z",
        )
        self.assertTrue(pin_v2["pinned"])

        facets = split_facets("Check print format, backup schedule, and release rules")
        self.assertGreaterEqual(len(facets), 3)

        pack = build_context_pack(
            self.book,
            "Check print format and backup schedule",
            scope="owner",
            token_budget=900,
        )
        self.assertFalse(pack["abstained"])
        titles = {item["title"] for item in pack["evidence"]}
        self.assertIn("Print format", titles)
        self.assertIn("Backup schedule", titles)
        # Revision diff attached for Print format
        pf = next(item for item in pack["evidence"] if item["id"] == v2["id"])
        self.assertEqual(pf["superseded_quotes"][0]["quote"], "Use A4 for print.")
        self.assertGreaterEqual(pack["superseded_conflicts_resolved"], 1)
        # Standing pinned constraint surfaced separately
        self.assertEqual(
            [p["title"] for p in pack["pinned_constraints"]], ["Release discipline"]
        )
        self.assertIn("SUPERSEDED", pack["working_set"])
        self.assertLessEqual(pack["estimated_tokens"], 900)

    def test_context_pack_ood_abstention_and_legacy_db_migration(self):
        # Simulate a legacy v0.2.1 SQLite schema without the `pinned` column
        import sqlite3

        legacy = self.dir / "legacy.sqlite"
        conn = sqlite3.connect(legacy)
        conn.executescript("""
            CREATE TABLE assets(hash TEXT PRIMARY KEY, mime TEXT NOT NULL, fingerprint TEXT NOT NULL, bytes BLOB NOT NULL);
            CREATE TABLE notes(id TEXT PRIMARY KEY, title TEXT NOT NULL, quote TEXT NOT NULL,
                context TEXT NOT NULL, source TEXT NOT NULL, role TEXT NOT NULL, at REAL NOT NULL,
                image TEXT REFERENCES assets(hash), parent TEXT UNIQUE REFERENCES notes(id) ON DELETE CASCADE);
            CREATE VIRTUAL TABLE lex USING fts5(title, quote, context, source);
            CREATE TABLE vectors(note TEXT REFERENCES notes(id) ON DELETE CASCADE, model TEXT, value BLOB NOT NULL, PRIMARY KEY(note,model));
        """)
        conn.commit()
        conn.close()

        migrated = Notebook(legacy)
        row = migrated.remember(
            title="Only rule", quote="Keep timeout at 20 seconds.", source="s1", pinned=True
        )
        self.assertTrue(row["pinned"])
        pack = build_context_pack(
            migrated,
            "favorite coffee roast level",
            scope="owner",
            include_pinned=False,
        )
        self.assertTrue(pack["abstained"])
        self.assertEqual(pack["confidence"], "none")
        self.assertIn("ABSTAINED", pack["working_set"])


    def test_checkpoint_audit_summary_and_resume(self):
        v1 = self.book.remember(
            title="Backup schedule",
            quote="Run nightly SQLite backups at 01:00 UTC to local disk only.",
            source="Sprint 1",
            at="2025-01-01T10:00:00Z",
        )
        self.book.remember(
            title="Backup schedule",
            quote="Move nightly SQLite online backups to 03:00 UTC and replicate encrypted snapshots off-site.",
            source="Sprint 8",
            replaces=v1["id"],
            at="2025-02-20T10:00:00Z",
        )
        self.book.remember(
            title="Release discipline",
            quote="Never retag a published release; bump the version and verify SHA256SUMS.",
            source="Sprint 5",
            at="2025-02-02T10:00:00Z",
            pinned=True,
        )
        ckpt = self.book.save_checkpoint(
            topic="atlas-release",
            goal="Prepare v0.3.0 release",
            next_step="Run package verification",
            rejected=["Overwriting v0.2.1 git tag in place"],
            open_questions=["Confirm checksum manifest"],
            source="Session 12",
        )
        self.assertEqual(ckpt["topic"], "atlas-release")
        self.assertEqual(self.book.latest_checkpoint("atlas-release")["id"], ckpt["id"])

        # Lossy compaction summary regressed to superseded 01:00 UTC and dropped Release discipline!
        bad_summary = (
            "Project summary: we discussed Atlas ops. Nightly backups run at 01:00 UTC. "
            "Continue preparing the next release."
        )
        audit = audit_summary(self.book, bad_summary)
        self.assertTrue(audit["drift_detected"])
        self.assertEqual(len(audit["regressed_to_superseded"]), 1)
        self.assertIn("01:00", audit["regressed_to_superseded"][0]["stale_markers_in_summary"])
        self.assertEqual(
            [m["title"] for m in audit["missing_constraints"]], ["Release discipline"]
        )

        resumed = build_resume_pack(
            self.book,
            "Check nightly backup schedule and release policy",
            topic="atlas-release",
            summary=bad_summary,
            token_budget=1200,
        )
        self.assertFalse(resumed["abstained"])
        self.assertTrue(resumed["summary_audit"]["drift_detected"])
        self.assertIn("CHECKPOINT (atlas-release", resumed["resume_brief"])
        self.assertIn("COMPACTION AUDIT:", resumed["resume_brief"])
        self.assertIn("[REGRESSION IN SUMMARY:", resumed["resume_brief"])
        self.assertIn("Overwriting v0.2.1 git tag", resumed["resume_brief"])

    def test_mcp_checkpoint_context_pack_and_resume(self):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            self.skipTest("agent extra not installed")

        db_path = self.dir / "mcp_resume.sqlite"

        @asynccontextmanager
        async def connect():
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "elephas", "--db", str(db_path), "mcp"],
            )
            async with (
                stdio_client(server) as (reader, writer),
                ClientSession(reader, writer) as client,
            ):
                await client.initialize()
                yield client

        async def exercise():
            async with connect() as client:
                first = json.loads(
                    (
                        await client.call_tool(
                            "remember",
                            {
                                "title": "Print format",
                                "quote": "Use A4 for print.",
                                "message": "Use A4 for print.",
                                "source": "s1",
                                "pinned": True,
                            },
                        )
                    ).content[0].text
                )
                await client.call_tool(
                    "remember",
                    {
                        "title": "Print format",
                        "quote": "Use A5 for print. Keep PDF at A4.",
                        "message": "Use A5 for print. Keep PDF at A4.",
                        "source": "s2",
                        "replaces": first["id"],
                    },
                )
                await client.call_tool(
                    "checkpoint",
                    {
                        "topic": "print-project",
                        "goal": "Ship edition",
                        "next_step": "Verify cover PDF",
                        "rejected": ["B5 trim"],
                    },
                )
                pack = json.loads(
                    (
                        await client.call_tool(
                            "context_pack",
                            {"query": "print edition format", "token_budget": 900},
                        )
                    ).content[0].text
                )
                self.assertFalse(pack["abstained"])
                self.assertEqual(pack["superseded_conflicts_resolved"], 1)

                resumed = json.loads(
                    (
                        await client.call_tool(
                            "resume",
                            {
                                "task": "Verify print edition format",
                                "topic": "print-project",
                                "summary": "Print edition is still A4.",
                            },
                        )
                    ).content[0].text
                )
                self.assertEqual(resumed["checkpoint"]["topic"], "print-project")
                self.assertIn("B5 trim", resumed["resume_brief"])
                for name, param, field in (("resume", "task", "resume_brief"),
                                           ("context_pack", "query", "working_set")):
                    response = await client.call_tool(name, {param: "print", "brief_only": True})
                    payload = json.loads(response.content[0].text)
                    self.assertEqual(list(payload), [field])
                    self.assertIn("Use A5 for print.", payload[field])

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
