import io
import json
import os
import queue
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from elephas import spark
from elephas.cli import main
from elephas.context_pack import build_resume_pack
from elephas.hooks import handle_post_compact, handle_pre_compact
from elephas.preflight import action_digest, guarded_call, preflight, read_object
from elephas.server import serve
from elephas.store import Notebook

ACTION = {"tool": "export", "arguments": {"folder": "staging-a", "rows": [1, 2], "dry_run": True}}
SPARK = "ev://user_codex_" + "a" * 16 + "_" + "b" * 16
CURRENT = {"ok": True, "checked_count": 1, "items": [{"receipt": SPARK, "status": "current"}]}
DOWN = {"ok": False, "checked_count": 1, "items": [{"receipt": SPARK, "status": "unavailable"}]}


class PreflightTest(unittest.TestCase):
    def setUp(self):
        depot = tempfile.TemporaryDirectory()
        self.addCleanup(depot.cleanup)
        self.path = Path(depot.name) / "test.sqlite"
        self.book = Notebook(self.path)
        self.note = self.book.remember(title="Archive", quote="Keep the original.", source="test/1")["id"]

    def save(self, **kwargs):
        return self.book.save_checkpoint(
            topic="archive", goal="Export preview", next_step="Run the preview", receipts=[self.note],
            action=ACTION, **kwargs,
        )["id"]

    def revise(self):
        self.book.remember(title="Archive", quote="Keep two copies.", source="test/2", replaces=self.note)

    def test_exact_action_only_does_not_save_arguments_or_echo_them(self):
        key = self.save()
        alternate = {"arguments": {"dry_run": True, "rows": [1, 2], "folder": "staging-a"}, "tool": "export"}
        self.assertTrue(preflight(self.book, "archive", key, alternate)["ok"])
        for other in [
            {"tool": "import", "arguments": ACTION["arguments"]},
            *({"tool": "export", "arguments": {**ACTION["arguments"], **change}} for change in [
                {"rows": [2, 1]}, {"dry_run": 1}, {"folder": "staging-a "}, {"extra": None},
            ]),
            {"tool": "export", "arguments": {}},
        ]:
            self.assertEqual(preflight(self.book, "archive", key, other), {"ok": False, "reason": "action_changed"})
        self.assertNotIn("staging-a", json.dumps(self.book.list_checkpoints()))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertNotIn("staging-a", "\n".join(db.iterdump()))

    def test_reject_invalid_or_ambiguous_input(self):
        for action in [
            {}, {**ACTION, "extra": False}, {"tool": " ", "arguments": {}},
            *({"tool": "export", "arguments": args} for args in [
                [1], {"x": float("nan")}, {1: "value"}, {"x": ["不要记住这个"]},
                {"x": [{"api_key": None}]}, {"x": "x" * 65536},
            ]),
        ]:
            with self.subTest(keys=list(action)), self.assertRaises(ValueError):
                action_digest(action)
        for raw in ('[]', '{"a":{"b":1,"b":2}}', " " * 65537, "bad"):
            with self.assertRaises(ValueError):
                read_object(io.StringIO(raw))
        with self.assertRaises(ValueError):
            self.book.save_checkpoint(topic="a", goal="b", action=ACTION)
        for ids in (SPARK, [self.note], [SPARK] * 51, ["https://example.org/"]):
            with self.assertRaises(ValueError):
                self.book.save_checkpoint(topic="a", goal="b", spark_receipts=ids, action=ACTION)

    def test_no_dispatch_on_change_or_unbound_plan(self):
        call = Mock(return_value="sent")
        key = self.save()
        report = guarded_call(self.book, "archive", key, ACTION, call)
        self.assertEqual(report, "sent")
        call.assert_called_once_with(ACTION["tool"], ACTION["arguments"])
        self.assertIsNot(call.call_args.args[1], ACTION["arguments"])
        self.assertFalse(preflight(self.book, "other", key, ACTION)["ok"])
        with self.book.read_snapshot(), self.assertRaises(ValueError):
            preflight(self.book, "archive", key, ACTION)
        self.revise()
        with self.assertRaisesRegex(PermissionError, "receipt_review"):
            guarded_call(self.book, "archive", key, ACTION, call)
        new = self.book.save_checkpoint(topic="archive", goal="Fresh plan", receipts=[self.note])
        with self.assertRaisesRegex(PermissionError, "checkpoint_changed"):
            guarded_call(self.book, "archive", key, ACTION, call)
        self.assertEqual(preflight(self.book, "archive", new["id"], ACTION)["reason"], "unbound")
        self.assertEqual(call.call_count, 1)

    def test_snapshot_refresh_after_remote_io(self):
        for mutation, reason in [(self.save, "checkpoint_changed"), (self.revise, "receipt_review")]:
            key = self.save(spark_receipts=[SPARK])
            with patch.object(spark, "verify_receipts", side_effect=lambda *a, **kw: (mutation(), CURRENT)[1]):
                self.assertEqual(preflight(self.book, "archive", key, ACTION)["reason"], reason)

    def test_live_recheck_and_remote_outage_withhold_the_entire_plan(self):
        key = self.save(spark_receipts=[SPARK, SPARK])
        with patch.object(spark, "verify_receipts", side_effect=[CURRENT, DOWN, DOWN, DOWN, DOWN]) as check:
            pack = build_resume_pack(self.book, "archive", topic="archive")
            self.assertIn(key, pack["resume_brief"])
            self.assertEqual(pack["revision_check"]["checked_count"], 2)
            self.assertFalse(preflight(self.book, "archive", key, ACTION)["ok"])
            withheld = build_resume_pack(self.book, "archive", topic="archive", token_budget=128)
            self.assertIsNone(withheld["checkpoint"])
            pre = handle_pre_compact(self.book, {}, topic="archive")
            post = handle_post_compact(self.book, {}, topic="archive")
            for result in [pre, post, withheld]:
                self.assertIn("CHECKPOINT WITHHELD", json.dumps(result))
                self.assertNotIn("Run the preview", json.dumps(result))
            self.assertEqual(check.call_count, 5)
            self.assertTrue(all(c.args[1] == [SPARK] for c in check.call_args_list))
        self.assertEqual(self.book.latest_checkpoint("archive")["id"], key)

    def test_pinned_plan_survives_compaction_and_missing_service_fails_closed(self):
        key = self.save()
        self.assertEqual(handle_pre_compact(self.book, {}, topic="archive")["checkpoint"]["id"], key)
        self.assertTrue(preflight(self.book, "archive", key, ACTION)["ok"])
        remote = self.book.save_checkpoint(
            topic="remote", goal="Check only Spark", spark_receipts=[SPARK], action=ACTION,
        )
        with patch.dict(os.environ, {"ELEPHAS_SPARK_URL": ""}):
            result = preflight(self.book, "remote", remote["id"], ACTION)
            self.assertFalse(result["ok"])
            self.assertEqual(result["revision_check"]["items"][0]["status"], "unavailable")

    def test_loopback_http_checks_the_same_action(self):
        ready = queue.Queue()

        def create(*args):
            server = ThreadingHTTPServer(*args)
            ready.put(server)
            return server

        with patch("elephas.server.ThreadingHTTPServer", side_effect=create), patch("builtins.print"):
            thread = threading.Thread(target=serve, args=(self.book, 0), daemon=True)
            thread.start()
            server = ready.get(timeout=10)
            try:
                client = build_opener(ProxyHandler({}))

                def post(path, **payload):
                    raw = json.dumps(payload).encode() if payload else b'{"tool":1,"tool":2}'
                    req = Request(f"http://127.0.0.1:{server.server_port}/api/{path}", data=raw,
                                  headers={"Content-Type": "application/json"})
                    with client.open(req, timeout=5) as reply:
                        return json.load(reply)

                saved = post("checkpoints", topic="archive", goal="Preview", action=ACTION, receipts=[self.note])
                self.assertNotIn("staging-a", json.dumps(saved))
                bound = {"topic": "archive", "checkpoint_id": saved["id"]}
                self.assertTrue(post("preflight", **bound, action=ACTION)["ok"])
                self.assertFalse(post("preflight", **bound, action={**ACTION, "tool": "other"})["ok"])
                with self.assertRaises(HTTPError) as exc:
                    post("preflight")
                self.assertEqual(exc.exception.code, 400)
                exc.exception.close()
            finally:
                server.shutdown()
                thread.join(timeout=10)

    def test_cli_rechecks_saved_id_and_does_not_create_missing_file(self):
        def invoke(db, args, payload=ACTION, code=0):
            out = io.StringIO()
            with patch("sys.stdin", io.StringIO(json.dumps(payload))), redirect_stdout(out):
                argv = ["--db", str(db), *args, "--action-file", "-"]
                if code:
                    with self.assertRaises(SystemExit) as exc:
                        main(argv)
                    self.assertEqual(exc.exception.code, code)
                else:
                    main(argv)
            self.assertNotIn("staging-a", out.getvalue())
            return json.loads(out.getvalue())
        saved = invoke(self.path, ["checkpoint", "--topic", "archive", "--receipt", self.note, "--goal", "copy", "--json"])
        check = ["preflight", "--topic", "archive", "--checkpoint-id", saved["id"]]
        self.assertTrue(invoke(self.path, check)["ok"])
        self.assertFalse(invoke(self.path, check, {**ACTION, "tool": "other"}, 2)["ok"])
        absent = self.path.with_name("absent.db")
        self.assertFalse(invoke(absent, check, code=2)["ok"])
        self.assertFalse(absent.exists())
        other = self.path.with_name("other.db")
        with closing(sqlite3.connect(other)) as db:
            db.execute("CREATE TABLE unrelated (id TEXT)")
        original = other.read_bytes()
        self.assertFalse(invoke(other, check, code=2)["ok"])
        self.assertEqual(other.read_bytes(), original)
        self.revise()
        self.assertFalse(invoke(self.path, check, code=2)["ok"])


if __name__ == "__main__":
    unittest.main()
