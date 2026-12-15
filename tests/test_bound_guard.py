import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from elephas import guard, spark
from elephas.cli import main
from elephas.store import Notebook

ACTION = {"tool": "preview", "arguments": {"label": "test-only-marker", "count": 1}}
SESSION = "test-only-session"


class SessionGuardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = self.root / "example.db"
        self.book = Notebook(self.db)
        self.receipt = self.book.remember(title="Print", quote="One copy.", source="meeting")["id"]
        self.plan = self.book.save_checkpoint(
            topic="draft", goal="Check the draft", receipts=[self.receipt], action=ACTION,
        )["id"]
        self.cwd = str(self.root.resolve())
        self.event = {
            "session_id": SESSION, "tool_name": ACTION["tool"], "cwd": self.cwd,
            "tool_input": ACTION["arguments"], "hook_event_name": "PreToolUse",
        }

    def bind(self, host="codex"):
        return guard.bind(self.db, host, SESSION, self.plan, ACTION, self.cwd)

    def check(self, **changes):
        return guard.hook_response(self.db, "codex", {**self.event, **changes})

    def assert_denied(self, output, reason):
        result = output["hookSpecificOutput"]
        self.assertEqual(result["permissionDecision"], "deny")
        self.assertEqual(result["hookEventName"], "PreToolUse")
        self.assertIn(reason, result["permissionDecisionReason"])
        self.assertNotIn(SESSION, str(output))
        self.assertNotIn("test-only-marker", str(output))

    def test_unbound_no_database_or_network(self):
        other = self.root / "uncreated" / "other.db"
        with patch.object(guard, "_check", side_effect=AssertionError):
            self.assertEqual(guard.hook_response(other, "codex", self.event), {})
        self.assertFalse(other.parent.exists())

    def test_exact_host_session_and_tool_then_one_shot(self):
        self.assertTrue(self.bind()["ok"])
        self.assertFalse(self.bind()["ok"])
        scope = guard.scope_path(self.db, "codex", SESSION, "preview")
        self.assertTrue(scope.is_dir())
        self.assertNotIn(SESSION, scope.name)
        self.assertEqual(next(scope.iterdir()).read_bytes(), b"")
        with patch.object(guard, "_check", side_effect=AssertionError):
            self.assertEqual(self.check(session_id="other"), {})
            self.assertEqual(self.check(tool_name="read"), {})
            self.assertEqual(guard.hook_response(self.db, "hermes", self.event), {})
        self.assert_denied(self.check(cwd=str(self.root / "other")), "working_directory_changed")
        self.assert_denied(self.check(tool_input={"count": 10}), "action_changed")
        self.assert_denied(self.check(tool_input=None), "verification_unavailable")
        self.assertTrue(scope.exists())
        self.assertEqual(self.check(), {})
        self.assertFalse(scope.exists())
        self.assertEqual(self.check(tool_input={"count": 5}), {})

    def test_plan_update_and_cancel_require_exact_id(self):
        self.bind()
        other = self.book.save_checkpoint(topic="draft", goal="Review print quality")["id"]
        self.assert_denied(self.check(), "checkpoint_changed")
        self.assertFalse(guard.unbind(self.db, "codex", SESSION, other, "preview")["ok"])
        self.assert_denied(self.check(), "checkpoint_changed")
        self.assertTrue(guard.unbind(self.db, "codex", SESSION, self.plan, "preview")["ok"])
        self.assertEqual(self.check(), {})
        self.assertFalse(self.bind()["ok"])

    def test_hermes_denies_changed_decision_and_keeps_other_tools_clear(self):
        self.assertTrue(self.bind("hermes")["ok"])
        self.book.remember(title="Print", quote="Two copies.", source="meeting-2", replaces=self.receipt)
        event = {"session_id": SESSION, "tool_name": "preview", "args": ACTION["arguments"]}
        blocked = guard.hook_response(self.db, "hermes", event)
        self.assertEqual(blocked["action"], "block")
        self.assertIn("receipt_review", blocked["message"])
        self.assertNotIn("test-only-marker", str(blocked))
        self.assertEqual(guard.hook_response(self.db, "hermes", {**event, "tool_name": "read"}), {})

    def test_missing_notebook_and_corrupt_binding_do_not_silently_pass(self):
        self.bind()
        self.db.rename(self.root / "moved.db")
        self.assert_denied(self.check(), "verification_unavailable")
        self.assertFalse(self.db.exists())
        scope = guard.scope_path(self.db, "codex", SESSION, "preview")
        next(scope.iterdir()).unlink()
        self.assert_denied(self.check(), "verification_unavailable")
        self.assertEqual(self.check(tool_name="read"), {})

    def test_remote_rechecked_even_immediately_after_binding(self):
        handle = "ev://user_codex_" + "a" * 16 + "_" + "b" * 16
        self.plan = self.book.save_checkpoint(
            topic="remote", goal="Preview", spark_receipts=[handle], action=ACTION,
        )["id"]
        with patch.object(spark, "verify_receipts", side_effect=[{"ok": True}, {"ok": False}, {"ok": True}]) as check:
            self.assertTrue(self.bind()["ok"])
            self.assert_denied(self.check(), "receipt_review")
            self.assertEqual(self.check(), {})
            self.assertEqual(check.call_count, 3)

    def test_replaced_binding_cannot_be_consumed_by_an_inflight_check(self):
        self.bind()
        original = guard._check

        def replace(*args):
            outcome = original(*args)
            guard.unbind(self.db, "codex", SESSION, self.plan, "preview")
            with patch.object(guard, "_check", original):
                self.bind()
            return outcome

        with patch.object(guard, "_check", side_effect=replace):
            self.assert_denied(self.check(), "verification_unavailable")
        self.assert_denied(self.check(tool_input={}), "action_changed")
        self.assertEqual(self.check(), {})

    def test_cli_uses_host_session_id_and_stdin(self):
        def invoke(cmd, *args, payload=None):
            stream = io.StringIO()
            with patch.dict(os.environ, {"CODEX_THREAD_ID": SESSION}), patch(
                "sys.stdin", io.StringIO(json.dumps(payload)),
            ), redirect_stdout(stream):
                main(["--db", str(self.db), cmd, "--host", "codex", *args])
            return json.loads(stream.getvalue())
        self.assertTrue(invoke("bind", "--checkpoint-id", self.plan, "--cwd", self.cwd,
                               "--action-file", "-", payload=ACTION)["ok"])
        self.assert_denied(invoke("guard", payload={**self.event, "tool_input": {}}), "action_changed")
        self.assertTrue(invoke("unbind", "--checkpoint-id", self.plan, "--tool", "preview")["ok"])
        self.assertEqual(invoke("guard", payload=self.event), {})


if __name__ == "__main__":
    unittest.main()
