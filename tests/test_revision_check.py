import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from elephas.consolidate import consolidate
from elephas.context_pack import build_resume_pack
from elephas.store import Notebook


def date(day):
    return f"2025-01-{day:02d}T12:00:00Z"


class RevisionCheckTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / "memory.sqlite"
        self.book = Notebook(self.path)

    def note(self, quote, day, **kwargs):
        return self.book.remember(title="Operations", quote=quote, source="test",
                                  at=date(day), **kwargs)["id"]

    def test_unrelated_update_preserves_explicit_dependency(self):
        saved = self.note("Archive staging logs.", 1)
        checkpoint = self.book.save_checkpoint(topic="ops", goal="Check archive",
                                               receipts=[saved, f"ev://{saved}"])
        self.note("Use a larger report font.", 2)
        receipts = self.book.latest_checkpoint("ops")["receipts"]
        self.assertEqual(receipts, [f"ev://{saved}"])
        self.assertEqual(checkpoint["receipts"], receipts)
        self.assertEqual(self.book.check_revisions(receipts), {
            "ok": True,
            "checked_count": 1,
            "items": [{"receipt": f"ev://{saved}", "status": "current", "current_receipt": f"ev://{saved}"}],
        })

    def test_replacement_chains_and_explicit_reversion(self):
        first = self.note("Archive staging logs.", 1)
        second = self.note("Archive production logs.", 2, replaces=first)
        third = self.note("Keep production logs.", 3, replaces=second)
        outcome = self.book.check_revisions([first, f"ev://{third}", second])
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["checked_count"], 3)
        self.assertEqual([item["status"] for item in outcome["items"]], ["superseded", "current", "superseded"])
        self.assertEqual([item["current_receipt"] for item in outcome["items"]], [f"ev://{third}"] * 3)
        self.book.revert(third, at=date(4))
        reverted, restored = self.book.check_revisions([third, second])["items"]
        self.assertEqual((reverted["status"], reverted["current_receipt"]), ("reverted", f"ev://{second}"))
        self.assertEqual((restored["status"], restored["current_receipt"]), ("current", f"ev://{second}"))
        fourth = self.note("Archive deleted tasks only.", 5, replaces=second)
        self.assertEqual(self.book.check_revisions([third])["items"][0]["current_receipt"], f"ev://{fourth}")

    def test_batch_uses_one_snapshot_when_a_concurrent_window_revises_an_item(self):
        archive = self.note("Archive staging logs.", 1)
        report = self.note("Keep the report short.", 1)
        revision_at = self.book._revision_at

        def inspect(db, select, uid, stamp):
            result = revision_at(db, select, uid, stamp)
            if uid == archive:
                concurrent = Notebook(self.path)
                concurrent.remember(title="Operations", quote="Use the long report.", source="other window",
                                    at=date(2), replaces=report)
            return result

        with patch.object(Notebook, "_revision_at", side_effect=inspect):
            self.assertTrue(self.book.check_revisions([archive, report])["ok"])
        self.assertEqual(self.book.check_revisions([report])["items"][0]["status"], "superseded")

    def test_resume_withholds_checkpoint_whose_dependency_was_replaced(self):
        archive = self.note("Archive staging logs.", 1)
        self.book.save_checkpoint(topic="ops", goal="Prepare archive", next_step="Continue staging run",
                                  receipts=[archive], at=date(2))
        current = build_resume_pack(self.book, "Archive logs", topic="ops", include_images=False)
        self.assertTrue(current["revision_check"]["ok"])
        self.assertIn("Continue staging run", current["resume_brief"])
        production = self.note("Archive production logs.", 3, replaces=archive)
        stale = build_resume_pack(self.book, "Archive logs", topic="ops", include_images=False)
        self.assertFalse(stale["revision_check"]["ok"])
        self.assertEqual(stale["revision_check"]["items"][0]["current_receipt"], f"ev://{production}")
        self.assertIsNone(stale["checkpoint"])
        self.assertIn("CHECKPOINT WITHHELD", stale["resume_brief"])
        self.assertNotIn("Continue staging run", stale["resume_brief"])

    def test_as_of_does_not_follow_a_later_replacement_or_restore(self):
        first = self.note("Archive staging logs.", 1)
        second = self.note("Archive production logs.", 3, replaces=first)
        self.book.revert(second, at=date(5))
        early, absent = self.book.check_revisions([first, second], as_of=date(2))["items"]
        self.assertEqual(early["status"], "current")
        self.assertEqual((absent["status"], absent["current_receipt"]), ("not_yet_recorded", None))
        superseded, then_current = self.book.check_revisions([first, second], as_of=date(4))["items"]
        self.assertEqual((superseded["status"], superseded["current_receipt"]), ("superseded", f"ev://{second}"))
        self.assertEqual(then_current["status"], "current")

    def test_unknown_forgotten_and_invalid_receipts_fail_without_evidence(self):
        note = self.note("Example private note.", 1)
        self.book.save_checkpoint(topic="ops", goal="Review archive", receipts=[note])
        self.book.forget(note)
        outcome = self.book.check_revisions([note, "f" * 32, "unexpected input", None])
        self.assertFalse(outcome["ok"])
        self.assertEqual([item["status"] for item in outcome["items"]],
                         ["unavailable", "unavailable", "invalid", "invalid"])
        self.assertEqual(outcome["items"][2]["receipt"], None)
        self.assertNotIn("Example private note.", json.dumps(outcome))
        self.assertNotIn("unexpected input", json.dumps(outcome))
        self.assertEqual(self.book.check_revisions([]), {"ok": False, "checked_count": 0, "items": []})
        self.assertFalse(self.book.check_revisions(self.book.latest_checkpoint("ops")["receipts"])["ok"])
        with self.assertRaises(ValueError):
            self.book.save_checkpoint(topic="ops", goal="Review archive", receipts=["unexpected input"])
        with self.assertRaises(ValueError):
            self.book.check_revisions([note] * 51)

    def test_contested_versions_require_review(self):
        original = self.note("Use port 7500 for the data service.", 1)
        disputed = self.note("Use port 7800 for the data service.", 2, check_conflicts=True)
        outcome = self.book.check_revisions([original, disputed])
        self.assertFalse(outcome["ok"])
        self.assertEqual([item["status"] for item in outcome["items"]], ["contested", "contested"])
        self.assertEqual([item["current_receipt"] for item in outcome["items"]], [None, None])
        self.book.revert(disputed, at=date(3))
        self.assertTrue(self.book.check_revisions([original])["ok"])

    def test_consolidated_versions_point_to_canonical_and_follow_its_replacement(self):
        duplicate = self.note("Retry the request with backoff.", 1, role="reference")
        canonical = self.note("Retry the request with backoff!", 2, role="reference")
        merge = consolidate(self.book, dry_run=False, manifest_path=self.path.with_name("merge.json"))
        self.assertEqual(merge["applied_merges"], 1)
        item = self.book.check_revisions([duplicate])["items"][0]
        self.assertEqual((item["status"], item["current_receipt"]), ("superseded", f"ev://{canonical}"))
        newest = self.book.remember(title="Operations", quote="Retry at most twice.", source="test",
                                   role="reference", replaces=canonical)["id"]
        self.assertEqual(self.book.check_revisions([duplicate])["items"][0]["current_receipt"], f"ev://{newest}")

    def test_additive_checkpoint_migration(self):
        legacy = self.path.with_name("legacy.sqlite")
        with closing(sqlite3.connect(legacy)) as db, db:
            db.executescript("""
                CREATE TABLE checkpoints (
                    id TEXT PRIMARY KEY, topic TEXT NOT NULL, goal TEXT NOT NULL,
                    next_step TEXT NOT NULL DEFAULT '', rejected TEXT NOT NULL DEFAULT '[]',
                    open_questions TEXT NOT NULL DEFAULT '[]', source TEXT NOT NULL DEFAULT '',
                    at REAL NOT NULL
                );
                INSERT INTO checkpoints (id, topic, goal, at) VALUES ('old', 'ops', 'Check archive', 1);
            """)
        migrated = Notebook(legacy)
        self.assertEqual(migrated.latest_checkpoint("ops")["id"], "old")
        self.assertEqual(Notebook(legacy).latest_checkpoint("ops")["receipts"], [])
        dated = migrated.save_checkpoint(topic="ops", goal="Check archive", at=date(1))
        again = migrated.save_checkpoint(topic="ops", goal="Check archive", at=date(1), receipts=[])
        self.assertEqual(dated["id"], again["id"])
        self.assertEqual(len(migrated.list_checkpoints()), 2)

    def test_read_only_verification_uses_active_wal_and_does_not_migrate(self):
        # Exercise URI escaping and a committed update that stays in the writer's WAL.
        path = self.path.with_name("read only #.sqlite")
        book = Notebook(path)
        first = book.remember(title="Ops", quote="Archive staging logs.", source="first")["id"]
        with book.connect() as writer:
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("ALTER TABLE checkpoints DROP COLUMN receipts")
            second = book.remember(title="Ops", quote="Archive production logs.", source="second",
                                   replaces=first)["id"]
            result = Notebook.verify_existing(path, [f"ev://{first}", second])
            self.assertFalse(result["ok"])
            self.assertEqual([item["status"] for item in result["items"]], ["superseded", "current"])
            self.assertEqual(result["items"][0]["current_receipt"], f"ev://{second}")
            self.assertNotIn("receipts", {column["name"] for column in writer.execute("PRAGMA table_info(checkpoints)")})

    def test_read_only_verification_never_initializes_foreign_or_missing_database(self):
        foreign = self.path.with_name("unrelated.sqlite")
        with closing(sqlite3.connect(foreign)) as db, db:
            db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
            db.execute("INSERT INTO notes (body) VALUES ('unrelated')")
        original = foreign.read_bytes()
        directory_contents = sorted(foreign.parent.iterdir())
        with self.assertRaisesRegex(ValueError, "supported Elephas notebook"):
            Notebook.verify_existing(foreign, ["a" * 32])
        with self.assertRaisesRegex(ValueError, "existing notebook"):
            Notebook.verify_existing(self.path.with_name("missing.sqlite"), [])
        self.assertEqual(foreign.read_bytes(), original)
        self.assertEqual(sorted(foreign.parent.iterdir()), directory_contents)


if __name__ == "__main__":
    unittest.main()
