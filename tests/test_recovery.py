import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from elephas.consolidate import consolidate, rollback_consolidation
from elephas.context_pack import (
    build_context_pack,
    build_resume_pack,
    estimate_tokens,
    fold_observations,
)
from elephas.hooks import handle_post_compact, handle_post_tool, handle_pre_compact
from elephas.install import install_claude_code, install_codex
from elephas.rescue import SUMMARIES, replay
from elephas.store import Notebook


def date(day):
    return f"2025-01-{day:02d}T14:00:00Z"


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = Notebook(self.root / "test.sqlite")

    def note(self, text, **kw):
        return self.book.remember(title="Policy", quote=text, source="review", **kw)

    def test_real_text_budget_including_checkpoint_and_oversized_hit(self):
        self.note("仅周三做迁移。", pinned=True)
        self.note("telemetry " * 1100)
        self.book.save_checkpoint(topic="ops", goal="deploy", rejected=["x" * 1200] * 5)
        for budget in (128, 176, 256, 800):
            r = build_resume_pack(
                self.book,
                "telemetry",
                topic="ops",
                token_budget=budget,
                summary="ready",
            )
            self.assertIn("仅周三做迁移。", r["resume_brief"])
            self.assertLessEqual(estimate_tokens(r["resume_brief"]), budget)
            self.assertLessEqual(
                estimate_tokens(r["context_pack"]["working_set"]), budget
            )
            self.assertTrue(r["context_pack"]["deferred"])

    def test_no_partial_pin_or_leaked_context(self):
        quote = "Important rules " * 130 + "except for staging"
        record = self.note(quote, pinned=True, context="unrelated context " + quote)
        self.note("Keep the originals.", pinned=True)
        r = build_resume_pack(self.book, "rules", token_budget=128)
        self.assertNotIn("Important rules", r["resume_brief"])
        self.assertIn("Keep the originals.", r["resume_brief"])
        self.assertIn(record["id"], r["resume_brief"])
        pack = build_context_pack(self.book, "rules", view="compact")
        self.assertNotIn("unrelated context", json.dumps(pack))
        self.assertIn("ev://" + record["id"], pack["working_set"])
        with self.assertRaises(ValueError):
            build_context_pack(self.book, "rules", view="typo")

    def test_time_travel_does_not_reveal_future_events(self):
        a = self.note("Choose A4.", at=date(1), pinned=True)
        b = self.note("Choose A5.", replaces=a["id"], at=date(3))
        r = self.book.revert(b["id"], at=date(5))
        self.assertEqual(r["history"][1]["status"], "reverted")
        for parent, day in ((b["id"], 7), (a["id"], 4)):
            with self.assertRaises(ValueError):
                self.note("Choose B6.", replaces=parent, at=date(day))
        c = self.note("Choose C4.", replaces=a["id"], at=date(7))
        self.book.save_checkpoint(topic="catalog", goal="new goal", at=date(8))
        for day, expected in [(2, a), (4, b), (6, a), (9, c)]:
            self.assertEqual(
                [row["id"] for row in self.book.pinned_current(as_of=date(day))],
                [expected["id"]],
            )
            rows = self.book.search("choose", as_of=date(day))
            self.assertEqual(
                [(r["id"], r["status"]) for r in rows], [(expected["id"], "current")]
            )
        early = build_resume_pack(self.book, "choose", topic="catalog", as_of=date(2))
        for hidden in (b["id"], c["id"], "Choose A5.", "new goal"):
            self.assertNotIn(hidden, json.dumps(early))
        self.assertEqual(
            len(self.book.search("choose", history=True, as_of=date(4))), 2
        )

    def test_conflict_is_bidirectional_and_clears_after_revert(self):
        self.note("Use port 7500 for the data service.", pinned=True)
        second = self.note("Use port 7800 for the data service.", check_conflicts=True)
        pack = build_context_pack(self.book, "port")
        self.assertEqual(pack["confidence"], "contested")
        self.assertEqual(len(pack["evidence"]), 2)
        for hit in pack["evidence"]:
            self.assertIn("contested_belief", hit["cautions"])
        self.assertIn("CONFLICT", pack["working_set"])
        self.book.revert(second["id"])
        self.assertEqual(self.book.search("port")[0]["cautions"], [])

    def test_tool_round_trip_with_whitespace_pagination_and_limit(self):
        text = "  \t" + ("日志 line\r\n" * 200) + "  \n"
        res = handle_post_tool(self.book, {"tool_response": text}, threshold=120)
        self.assertTrue(res["spilled"])
        content = ""
        while True:
            page = self.book.expand_observation(
                res["obs_id"], offset=len(content), limit=97
            )
            content += page["content"]
            if page["next_offset"] is None:
                break
        self.assertEqual(text, content)
        huge = "汉" * 700000
        over = self.book.spill_observation(huge)
        self.assertFalse(over["spilled"])
        self.assertEqual(over["reason"], "exceeds_2_mib")

    def test_fold_preserves_role_tool_id_and_structured_messages(self):
        messages = [
            {"role": "system", "content": "Never upload."},
            {"role": "assistant", "tool_calls": [{"id": "t1"}], "content": None},
            {"role": "tool", "tool_call_id": "t1", "content": "output" * 100},
            {"role": "user", "content": [{"type": "text", "text": "please check"}]},
        ]
        folded, stats = fold_observations(
            self.book, messages, keep_recent_turns=1, threshold_chars=120
        )
        self.assertEqual(stats["spilled_count"], 1)
        self.assertEqual(folded[:2], messages[:2])
        self.assertEqual(folded[-1], messages[-1])
        self.assertEqual(folded[2]["role"], "tool")
        self.assertEqual(folded[2]["tool_call_id"], "t1")
        self.assertIn("obs://", folded[2]["content"])

    def test_consolidation_keeps_distinct_values_and_validates_rollback(self):
        for role in ("owner", "reference"):
            for num in (145, 146):
                self.note(
                    f"Allow at most {num} credits for account renewals each day.",
                    role=role,
                )
        self.note("Retry the request with backoff.", role="reference")
        self.note("Retry the request with backoff!", role="reference")
        path = self.root / "manifest.json"
        path.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            consolidate(self.book, dry_run=False, manifest_path=path)
        self.assertEqual(len(self.book.search("")), 6)
        path.unlink()
        report = consolidate(self.book, dry_run=False, manifest_path=path)
        self.assertEqual(report["applied_merges"], 1)
        self.assertEqual(len(self.book.search("credits")), 4)
        self.assertEqual(rollback_consolidation(self.book, path)["rolled_back"], 1)
        self.assertEqual(rollback_consolidation(self.book, path)["rolled_back"], 0)
        self.assertFalse(self.book.list_conflicts(edge_type="merged_into"))

    def test_codex_transcript_and_non_retention(self):
        path = self.root / "events.jsonl"
        payload = {"cwd": str(self.root), "transcript_path": str(path)}

        def write_user(text):
            event = {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
            path.write_text(
                "x" * 600000 + "\n" + json.dumps(event) + "\n", encoding="utf-8"
            )

        write_user("Check the summary and finish the migration")
        before = handle_pre_compact(self.book, payload)
        self.assertIn("finish the migration", before["checkpoint"]["goal"])
        self.note("Use A5.", pinned=True)
        with path.open("a", encoding="utf-8") as out:
            out.write(
                json.dumps({"type": "compacted", "payload": {"message": "Use A4."}})
            )
        post = handle_post_compact(self.book, payload, budget=128)
        self.assertTrue(post["pack"]["summary_audit"]["drift_detected"])
        self.assertLessEqual(
            estimate_tokens(post["output"]["hookSpecificOutput"]["additionalContext"]),
            128,
        )
        write_user("不要保存这条消息。")
        self.assertFalse(handle_pre_compact(self.book, payload)["checkpoint"])
        self.assertFalse(
            handle_post_tool(self.book, {**payload, "tool_response": "x" * 6000})[
                "spilled"
            ]
        )
        self.assertEqual(len(self.book.list_checkpoints()), 1)

    def test_codex_existing_mcp_and_managed_hooks_roundtrip(self):
        cfg = self.root / "config.toml"
        original = '[mcp_servers.elephas]\ncommand = "uvx"\nargs = ["elephas-mcp"]\n'
        cfg.write_text(original, encoding="utf-8")
        self.assertFalse(install_codex(config_path=cfg)["changed"])
        self.assertTrue(install_codex(config_path=cfg, hooks=True)["changed"])
        self.assertFalse(install_codex(config_path=cfg, hooks=True)["changed"])
        config = tomllib.loads(cfg.read_text(encoding="utf-8"))
        self.assertEqual(set(config["hooks"]), {"SessionStart", "PreCompact"})
        self.assertTrue(install_codex(config_path=cfg, uninstall=True)["changed"])
        self.assertEqual(cfg.read_text(encoding="utf-8"), original)
        with self.assertRaises(ValueError):
            install_codex(config_path=cfg, db_path=self.book.path)
        self.assertEqual(cfg.read_text(encoding="utf-8"), original)

    def test_install_dry_run_and_demo_never_open_user_notebook(self):
        home = self.root / "new-home"
        env = dict(
            os.environ, ELEPHAS_HOME=str(home), CODEX_HOME=str(home), PYTHONUTF8="1"
        )
        for args in (
            ["install", "codex", "--hooks", "--dry-run"],
            ["rescue", "--json"],
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "elephas", *args],
                check=True,
                capture_output=True,
                env=env,
                encoding="utf-8",
            )
            if args[0] == "rescue":
                self.assertTrue(json.loads(proc.stdout)["audit"]["drift_detected"])
        self.assertFalse(home.exists())
        self.assertFalse(replay(SUMMARIES["current"])["audit"]["drift_detected"])
        custom = replay("Schedule backups at 04:00 UTC. Keep 4 daily copies.")
        self.assertEqual(len(custom["audit"]["missing_constraints"]), 2)

    def test_config_backups_survive_repeated_clock_readings(self):
        target = self.root / ".claude" / "settings.json"
        target.parent.mkdir()
        original = b'{"custom": true}\n'
        target.write_bytes(original)
        with patch("elephas.install.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
            first = install_claude_code(project_dir=self.root)
            installed = target.read_bytes()
            second = install_claude_code(project_dir=self.root, uninstall=True)

        self.assertNotEqual(first["backup"], second["backup"])
        self.assertEqual(Path(first["backup"]).read_bytes(), original)
        self.assertEqual(Path(second["backup"]).read_bytes(), installed)
        self.assertNotEqual(installed, original)
        self.assertEqual(json.loads(target.read_bytes()), json.loads(original))

    def test_mixed_claude_handlers_survive_and_archiving_is_opt_in(self):
        target = self.root / ".claude" / "settings.json"
        target.parent.mkdir()
        user_hook = {"type": "command", "command": "echo elephas hook pre-compact"}
        mixed = {
            "hooks": {
                "PreCompact": [
                    {
                        "hooks": [
                            user_hook,
                            {"type": "command", "command": "elephas hook pre-compact"},
                        ]
                    }
                ]
            }
        }
        target.write_text(json.dumps(mixed), encoding="utf-8")
        install_claude_code(project_dir=self.root)
        self.assertNotIn(
            "PostToolUse", json.loads(target.read_text(encoding="utf-8"))["hooks"]
        )
        install_claude_code(project_dir=self.root, uninstall=True)
        hooks = json.loads(target.read_text(encoding="utf-8"))["hooks"]
        self.assertEqual(hooks["PreCompact"][0]["hooks"], [user_hook])
