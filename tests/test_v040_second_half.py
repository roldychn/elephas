"""Unit and CPU-only end-to-end tests for Elephas v0.4.0 second-half primitives.

Covers:
  1. Explicit revert edges (A -> B -> revert(B) restores A with conflict_status='reverted_active',
     preserves B immutably for history=True, and flags regression to reverted B in audit_summary).
  2. Cheap write-time symbolic conflict detection (port/db_engine/polarity/framework, 0 LLM calls).
  3. Lossless Observation Masking & Reversible Folding (spill_observation, expand_observation, fold_observations).
  4. Progressive Disclosure L0 (view='compact', ev:// handles, token reduction) + L1 fetch_evidence().
  5. Offline CPU-only consolidation (consolidate dry-run/apply + rollback_consolidation).
  6. Legacy v0.3.0 SQLite DB migration compatibility & Spark adapter v0.4.0 fields.
"""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elephas import spark
from elephas.consolidate import consolidate, rollback_consolidation
from elephas.context_pack import audit_summary, build_context_pack, fold_observations
from elephas.store import Notebook


class SecondHalfPrimitivesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.sqlite"
        self.book = Notebook(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_explicit_revert_restores_predecessor_and_flags_summary_regression(self):
        a = self.book.remember(
            title="Ledger database engine",
            quote="Use PostgreSQL 16 on port 5432 for all production ledgers.",
            source="turn-1",
            at="2026-01-01T10:00:00Z",
            pinned=True,
        )
        b = self.book.remember(
            title="Ledger database engine",
            quote="Switch production ledgers to MongoDB 7 on port 27017.",
            source="turn-2",
            replaces=a["id"],
            at="2026-01-02T10:00:00Z",
        )
        # Before revert: B is current, A is superseded
        hits_before = self.book.search("Ledger database engine port", scope="owner")
        self.assertEqual(hits_before[0]["id"], b["id"])

        # Explicit revert of B -> restores A non-destructively
        rev = self.book.revert(b["id"], reason="ACID regression in MongoDB 7", at="2026-01-03T10:00:00Z")
        self.assertEqual(rev["restored"]["id"], a["id"])
        self.assertEqual(rev["reverted"]["status"], "reverted")
        self.assertEqual(rev["restored"]["conflict_status"], "reverted_active")

        # Default search returns restored A and hides reverted B
        hits_after = self.book.search("Ledger database engine port", scope="owner")
        self.assertEqual(hits_after[0]["id"], a["id"])
        self.assertEqual(hits_after[0]["conflict_status"], "reverted_active")
        self.assertTrue(all(h["id"] != b["id"] for h in hits_after))

        # Historical search recovers both A and reverted B with explicit cautions
        hist_hits = self.book.search("Ledger database engine port", scope="owner", history=True)
        by_id = {h["id"]: h for h in hist_hits}
        self.assertIn(b["id"], by_id)
        self.assertEqual(by_id[b["id"]]["status"], "reverted")
        self.assertIn("reverted_revision", by_id[b["id"]]["cautions"])

        # Full history trace includes both A and B
        chain = self.book.history(a["id"])
        self.assertEqual([c["id"] for c in chain], [a["id"], b["id"]])

        # audit_summary detects if a compacted summary regresses back to reverted MongoDB 7!
        bad_summary = "Production ledgers run on MongoDB 7 on port 27017."
        audit = audit_summary(self.book, bad_summary, scope="owner")
        self.assertTrue(audit["drift_detected"])
        self.assertTrue(any(r["id"] == a["id"] for r in audit["regressed_to_superseded"]))

        # Subsequent replacement after revert (A -> B -> revert(B) -> C) must succeed cleanly!
        c = self.book.remember(
            title="Ledger database engine",
            quote="Migrate production ledgers to CockroachDB 24 on port 26257.",
            source="turn-4",
            replaces=a["id"],
            at="2026-01-04T10:00:00Z",
        )
        self.assertEqual(c["status"], "current")
        self.assertEqual([n["id"] for n in self.book.history(c["id"])], [a["id"], b["id"], c["id"]])
        hits_c = self.book.search("Ledger database engine port", scope="owner")
        self.assertEqual(hits_c[0]["id"], c["id"])

    def test_write_time_symbolic_conflict_detection_zero_llm(self):
        n1 = self.book.remember(
            title="Gateway service port",
            quote="Gateway API listens on port 8081 using FastAPI.",
            source="turn-1",
            at="2026-01-01T10:00:00Z",
            check_conflicts=True,
        )
        n2 = self.book.remember(
            title="Gateway service port",
            quote="Gateway API switched to port 9091 using FastAPI.",
            source="turn-2",
            at="2026-01-02T10:00:00Z",
            check_conflicts=True,
        )
        warnings = n2.get("conflict_warnings") or []
        self.assertTrue(any(w["id"] == n1["id"] for w in warnings))
        edges = self.book.list_conflicts(edge_type="contested_with")
        self.assertTrue(any(e["from_note"] == n2["id"] and e["to_note"] == n1["id"] for e in edges))

    def test_lossless_observation_spill_expand_and_fold_messages(self):
        self.book.remember(
            title="Auth header rule",
            quote="Always send X-Service-Token header and never install pyyaml.",
            source="turn-0",
            at="2026-01-01T09:00:00Z",
            pinned=True,
        )
        bulky_log = "\n".join(f"step_{i:03d}: compiled module ok [0.02s]" for i in range(90))
        bulky_log += "\nFATAL_MARKER: checksum=deadbeef42\n"

        # Direct spill & lossless roundtrip
        spilled = self.book.spill_observation(
            bulky_log, tool_name="pytest", session_id="s1", threshold_chars=400, metadata={"exit_code": 1}
        )
        self.assertTrue(spilled["spilled"])
        self.assertGreater(spilled["saved_chars"], 2000)
        expanded_full = self.book.expand_observation(spilled["handle"], offset=0, limit=20000)
        self.assertEqual(expanded_full["content"], bulky_log)
        expanded_q = self.book.expand_observation(spilled["handle"], query="deadbeef42", limit=500)
        self.assertIn("deadbeef42", expanded_q["content"])

        # End-to-end message folding with pinned constraints preserved in system prefix
        messages = [
            {"role": "user", "content": "Run build and verify"},
            {"role": "tool", "tool_name": "pytest", "content": bulky_log, "is_observation": True},
            {"role": "assistant", "content": "Build logged."},
            {"role": "user", "content": "Recent turn 1"},
            {"role": "assistant", "content": "Recent turn 2"},
        ]
        folded, stats = fold_observations(
            self.book, messages, keep_recent_turns=2, threshold_chars=400, session_id="s1"
        )
        self.assertEqual(stats["spilled_count"], 1)
        self.assertGreater(stats["token_savings_pct"], 50.0)
        self.assertIn("X-Service-Token", folded[0]["content"])
        self.assertIn("obs://", folded[2]["content"])

    def test_progressive_disclosure_l0_compact_and_l1_drilldown(self):
        long_quote = (
            "Deploy API gateway on port 18443 with strict mTLS verification, automated daily backups to "
            "/var/backups/gateway-prod, dry-run validation flag --check-only mandatory on every migration, "
            "and zero unverified third-party YAML parsers allowed in production builds."
        )
        rec = self.book.remember(
            title="Production deployment rules",
            quote=long_quote,
            source="turn-1",
            at="2026-01-01T10:00:00Z",
            pinned=True,
        )
        pack_full = build_context_pack(self.book, "Production deployment rules port 18443", view="full")
        pack_compact = build_context_pack(self.book, "Production deployment rules port 18443", view="compact")

        self.assertEqual(pack_compact["disclosure_level"], "L0_compact")
        self.assertLess(pack_compact["estimated_tokens"], pack_full["estimated_tokens"])
        handle = pack_compact["evidence"][0]["evidence_handle"]
        self.assertEqual(handle, f"ev://{rec['id']}")

        l1 = self.book.fetch_evidence([handle])
        self.assertEqual(l1["count"], 1)
        self.assertEqual(l1["items"][0]["quote"], long_quote)

    def test_cpu_only_consolidate_dry_run_apply_and_rollback(self):
        self.book.remember(
            title="Retry lesson 1",
            quote="Always backoff exponentially when upstream storage returns HTTP 429 rate limits.",
            source="s1",
            role="reference",
            at="2026-01-01T10:00:00Z",
        )
        self.book.remember(
            title="Retry lesson 2",
            quote="Always backoff exponentially when upstream storage returns HTTP 429 rate limits!",
            source="s2",
            role="reference",
            at="2026-01-02T10:00:00Z",
        )
        dry = consolidate(self.book, dry_run=True)
        self.assertEqual(dry["duplicate_candidates"], 1)
        self.assertEqual(dry["applied_merges"], 0)

        manifest = Path(self.tmp.name) / "sleep_manifest.json"
        applied = consolidate(self.book, dry_run=False, manifest_path=manifest)
        self.assertEqual(applied["applied_merges"], 1)
        self.assertTrue(manifest.is_file())
        self.assertEqual(len(self.book.search("", scope="all")), 1)

        # Idempotent re-run finds 0 duplicates
        dry2 = consolidate(self.book, dry_run=True)
        self.assertEqual(dry2["duplicate_candidates"], 0)

        # Rollback restores the merged duplicate cleanly
        rb = rollback_consolidation(self.book, manifest)
        self.assertEqual(rb["rolled_back"], 1)
        self.assertEqual(len(self.book.search("", scope="all")), 2)

    def test_legacy_v030_db_migrates_cleanly(self):
        legacy_path = Path(self.tmp.name) / "legacy_v030.sqlite"
        conn = sqlite3.connect(legacy_path)
        conn.executescript(
            """
            CREATE TABLE assets(hash TEXT PRIMARY KEY, mime TEXT NOT NULL, fingerprint TEXT NOT NULL, bytes BLOB NOT NULL);
            CREATE TABLE notes(id TEXT PRIMARY KEY, title TEXT NOT NULL, quote TEXT NOT NULL,
                context TEXT NOT NULL, source TEXT NOT NULL, role TEXT NOT NULL, at REAL NOT NULL,
                image TEXT, parent TEXT UNIQUE, pinned INTEGER NOT NULL DEFAULT 0);
            CREATE VIRTUAL TABLE lex USING fts5(title, quote, context, source);
            CREATE TABLE vectors(note TEXT, model TEXT, value BLOB NOT NULL, PRIMARY KEY(note,model));
            """
        )
        conn.commit()
        conn.close()

        migrated = Notebook(legacy_path)
        a = migrated.remember(title="Rule", quote="Keep port 9000.", source="t1", at="2026-01-01T00:00:00Z")
        b = migrated.remember(title="Rule", quote="Switch to port 9001.", source="t2", replaces=a["id"], at="2026-01-02T00:00:00Z")
        rev = migrated.revert(b["id"], reason="rollback", at="2026-01-02T12:00:00Z")
        self.assertEqual(rev["restored"]["id"], a["id"])
        # Critical P0 regression guard: A -> B -> revert(B) -> C must succeed on migrated legacy DBs too!
        c = migrated.remember(title="Rule", quote="Switch to port 9002.", source="t3", replaces=a["id"], at="2026-01-03T00:00:00Z")
        self.assertEqual(c["status"], "current")
        self.assertEqual([n["id"] for n in migrated.history(c["id"])], [a["id"], b["id"], c["id"]])
        hits = migrated.search("Rule port", scope="owner")
        self.assertEqual(hits[0]["id"], c["id"])

    def test_spark_adapter_v040_progressive_and_revert_payloads(self):
        captured = []

        class _Resp:
            def __init__(self, body):
                self._body = json.dumps(body).encode()
            def read(self):
                return self._body
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        def fake_open(req, timeout=40):
            captured.append((req.full_url, json.loads(req.data.decode()) if req.data else None))
            if req.full_url.endswith("/api/retrieve"):
                return _Resp({"scope": "all", "abstained": False, "disclosure_level": "L0_compact", "chunks": [{"id": "d1"}]})
            return _Resp({"status": "ok", "items": [{"id": "d1"}], "count": 1})

        with patch("elephas.spark._open", side_effect=fake_open):
            res = spark.retrieve("http://127.0.0.1:7861", "status", "all", 5, view="compact")
            self.assertEqual(res["disclosure_level"], "L0_compact")
            spark.fetch_evidence("http://127.0.0.1:7861", ["ev://d1"])
            spark.revert("http://127.0.0.1:7861", "b1", reason="undo")

        self.assertEqual(captured[0][1]["view"], "compact")
        self.assertTrue(captured[1][0].endswith("/api/evidence/batch"))
        self.assertTrue(captured[2][0].endswith("/api/revert"))


if __name__ == "__main__":
    unittest.main()
