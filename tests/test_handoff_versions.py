import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from elephas.cli import main
from elephas.context_pack import build_resume_pack, estimate_tokens
from elephas.hooks import handle_post_compact, handle_pre_compact
from elephas.store import Notebook


class HandoffVersions(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "test.sqlite"
        self.book = Notebook(self.path)
        self.old = self.book.remember(
            title="Logs", quote="Archive logs from staging after 30 days.",
            source="demo/1", pinned=True,
        )
        self.receipt = "ev://" + self.old["id"]

    def cli(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(["--db", str(self.path), *args])
        return json.loads(stream.getvalue())

    def test_only_changed_dependencies_withhold_the_checkpoint(self):
        self.cli("checkpoint", "--topic", "logs", "--goal", "old procedure",
                 "--next-step", "old next action", "--receipt", self.receipt, "--json")
        self.book.remember(title="UI", quote="Use dark theme.", source="demo/2")
        self.assertTrue(self.cli("verify", self.receipt)["ok"])
        report = self.cli("resume", "Logs", "--topic", "logs", "--json")
        self.assertTrue(report["revision_check"]["ok"])
        self.assertIn("old next action", report["resume_brief"])
        revision = self.book.remember(
            title="Logs", quote="Archive logs from production after 30 days.",
            source="demo/3", replaces=self.old["id"], pinned=True,
        )
        with self.assertRaises(SystemExit) as exc:
            self.cli("verify", self.receipt)
        self.assertEqual(exc.exception.code, 2)
        for budget in (128, 1500):
            report = build_resume_pack(self.book, "Logs", topic="logs", token_budget=budget,
                                       summary=self.old["quote"])
            self.assertIsNone(report["checkpoint"])
            self.assertEqual(report["revision_check"]["items"][0]["current_receipt"], "ev://" + revision["id"])
            self.assertTrue(report["summary_audit"]["drift_detected"])
            self.assertNotIn("old next action", json.dumps(report))
            self.assertIn("CHECKPOINT WITHHELD", report["resume_brief"])
            self.assertLessEqual(estimate_tokens(report["resume_brief"]), budget)

    def test_auto_compaction_preserves_explicit_dependencies(self):
        self.book.save_checkpoint(topic="logs", goal="old procedure", receipts=[self.receipt],
                                  rejected=["avoid this step"], next_step="old plan")
        self.book.remember(title="Logs", quote="Keep the archives.", source="demo/2", replaces=self.old["id"])
        result = handle_pre_compact(self.book, {}, topic="logs")
        self.assertEqual(result["checkpoint"]["receipts"], [self.receipt])
        self.assertIn("CHECKPOINT WITHHELD", result["stdout"])
        for text in ("old procedure", "avoid this step", "old plan"):
            self.assertNotIn(text, json.dumps(result))
        resumed = handle_post_compact(self.book, {}, topic="logs")
        self.assertIn("CHECKPOINT WITHHELD", resumed["stdout"])
        self.assertNotIn("old procedure", resumed["stdout"])

    def test_spark_cli_does_not_open_notebook_or_echo_summary(self):
        with patch("elephas.cli.Notebook") as opened, patch("elephas.spark.verify_receipts") as verify:
            verify.return_value = {"ok": False, "checked_count": 1, "items": []}
            stream = io.StringIO()
            with patch("sys.stdin", io.StringIO("Test handoff")), redirect_stdout(stream):
                with self.assertRaises(SystemExit) as exc:
                    main(["verify", "--spark", self.receipt, "--summary-file", "-"])
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(verify.call_args.kwargs["summary"], "Test handoff")
            self.assertNotIn("Test handoff", stream.getvalue())
            opened.assert_not_called()

    def test_restore_during_resume_does_not_mix_versions(self):
        self.book.save_checkpoint(topic="logs", goal="Archive staging", receipts=[self.receipt])
        later = self.book.remember(title="Logs", quote="Archive logs from production after 30 days.",
                                   source="demo/2", replaces=self.old["id"])
        check = self.book.check_revisions

        def restore_then_check(receipts, **kwargs):
            self.book.revert(later["id"])
            return check(receipts, **kwargs)

        # Simulate a coarse system clock. A revert committed during resume can
        # have the exact same timestamp as the original read.
        with patch("elephas.store.time.time", return_value=int(later["at"]) + 1):
            with patch.object(self.book, "check_revisions", side_effect=restore_then_check):
                report = build_resume_pack(self.book, "Logs", topic="logs")
            self.assertTrue(check([self.receipt])["ok"])
        self.assertFalse(report["revision_check"]["ok"])
        self.assertIsNone(report["checkpoint"])
        self.assertIn("production", report["resume_brief"])

    def test_invalid_resume_does_not_start_vector_indexing(self):
        engine = Mock()
        for task, options in [("", {}), ("Logs", {"token_budget": 0}), ("Logs", {"max_items": 0})]:
            with self.assertRaises(ValueError):
                build_resume_pack(self.book, task, engine=engine, **options)
        engine.sync.assert_not_called()
