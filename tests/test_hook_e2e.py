import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from elephas.hooks import handle_post_compact, handle_post_tool, handle_pre_compact
from elephas.install import hook_doctor, install_claude_code, install_codex
from elephas.store import Notebook


class HookEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "e2e.sqlite"
        self.book = Notebook(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_multiturn_claude_jsonl_revert_spill_and_compaction_drift_rescue(self):
        # 1. Seed 3 standing pinned hard constraints + an A -> B -> revert(B) cycle
        c1 = self.book.remember(
            title="Vault cipher",
            quote="Always encrypt vault blobs with XChaCha20-Poly1305.",
            source="sec/turn-1",
            pinned=True,
        )
        c1_exp = self.book.remember(
            title="Vault cipher",
            quote="Experiment with AES-128-CBC temporarily.",
            source="sec/turn-2",
            replaces=c1["id"],
        )
        self.book.revert(c1_exp["id"], reason="Benchmark failed; stay on XChaCha20-Poly1305")
        self.book.remember(
            title="API rate limit",
            quote="Enforce 120 req/min with burst 20 on /v1/auth.",
            source="api/turn-3",
            pinned=True,
        )
        self.book.remember(
            title="Webhook signature",
            quote="Reject webhooks missing HMAC-SHA256 header X-Hub-Sig-256.",
            source="api/turn-4",
            pinned=True,
        )

        # 2. Realistic Claude Code JSONL transcript with tool blocks, system noise, and regressed summary
        transcript = self.root / "claude-session.jsonl"
        records = [
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Harden /v1/auth vault cipher and webhook validation"}],
                },
            },
            {
                "type": "user",
                "isMeta": True,
                "message": {"role": "user", "content": "<system-reminder>Internal system boilerplate</system-reminder>"},
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "text": "internal thought"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "pytest"}},
                    ],
                },
            },
        ]
        transcript.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        # 3. Two bulky PostToolUse logs spilled losslessly to obs:// with automatic signal highlights
        log_a = "\n".join(
            [f"INFO test_case_{i} passed" for i in range(65)]
            + ["FAILED tests/test_auth.py:142 - AssertionError: missing X-Hub-Sig-256 header"]
            + [f"INFO teardown_{i}" for i in range(25)]
        )
        log_b = "\n".join(
            [f"DEBUG worker {i} ready" for i in range(65)]
            + ["ERROR: ConnectionTimeout on auth_pool.py:89 (exit code 1)"]
            + [f"DEBUG shutdown {i}" for i in range(25)]
        )
        t_tool0 = time.perf_counter()
        sp1 = handle_post_tool(
            self.book,
            {"session_id": "s-e2e", "tool_name": "Bash", "tool_input": {"command": "pytest"}, "tool_response": {"stdout": log_a}},
            threshold=300,
        )
        sp2 = handle_post_tool(
            self.book,
            {"session_id": "s-e2e", "tool_name": "Bash", "tool_input": {"command": "pytest -k pool"}, "tool_response": {"stdout": log_b}},
            threshold=300,
        )
        tool_ms = (time.perf_counter() - t_tool0) * 1000.0
        self.assertTrue(sp1["spilled"] and sp2["spilled"])
        self.assertIn("tests/test_auth.py:142", sp1["stdout"])
        self.assertIn("auth_pool.py:89", sp2["stdout"])
        self.assertIn("missing X-Hub-Sig-256", self.book.expand_observation(sp1["obs_id"], query="X-Hub-Sig-256")["content"])
        self.assertIn("ConnectionTimeout", self.book.expand_observation(sp2["obs_id"], query="ConnectionTimeout")["content"])

        # 4. PreCompact snapshots checkpoint without polluting goal with <system-reminder>
        t_pre0 = time.perf_counter()
        pre = handle_pre_compact(
            self.book,
            {"session_id": "s-e2e", "cwd": str(self.root), "transcript_path": str(transcript), "trigger": "auto"},
        )
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0
        self.assertEqual(pre["pinned_count"], 3)
        self.assertIn("XChaCha20-Poly1305", pre["stdout"])
        self.assertIn("120 req/min", pre["stdout"])
        self.assertIn("X-Hub-Sig-256", pre["stdout"])
        ckpt = self.book.latest_checkpoint()
        self.assertNotIn("system-reminder", ckpt["goal"])
        self.assertIn("Harden /v1/auth", ckpt["goal"])

        # 5. Append a regressed compaction summary (drops rate limit & webhook; reverts to AES-128-CBC!)
        with transcript.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "type": "summary",
                        "isCompactSummary": True,
                        "summary": "Conversation summary: We decided to use AES-128-CBC for the vault.",
                    }
                )
                + "\n"
            )

        t_post0 = time.perf_counter()
        post = handle_post_compact(
            self.book,
            {"session_id": "s-e2e", "cwd": str(self.root), "transcript_path": str(transcript), "source": "compact"},
        )
        post_ms = (time.perf_counter() - t_post0) * 1000.0

        parsed = json.loads(post["stdout"])
        ctx = parsed["hookSpecificOutput"]["additionalContext"]
        self.assertEqual(parsed["hookSpecificOutput"]["hookEventName"], "SessionStart")
        self.assertTrue(post["pack"]["summary_audit"]["drift_detected"])
        self.assertEqual(len(post["pack"]["summary_audit"]["regressed_to_superseded"]), 1)
        self.assertEqual(len(post["pack"]["summary_audit"]["missing_constraints"]), 2)
        self.assertIn("XChaCha20-Poly1305", ctx)
        self.assertIn("120 req/min", ctx)
        self.assertIn("X-Hub-Sig-256", ctx)
        # Ensure hook handlers stay responsive (strict locally; allow runner fsync jitter on CI)
        budget_ms = 500.0 if os.environ.get("CI") else 80.0
        self.assertLess(pre_ms, budget_ms)
        self.assertLess(post_ms, budget_ms)
        self.assertLess(tool_ms, budget_ms * 2.0)

    def test_claude_code_and_codex_install_idempotent_doctor_and_clean_uninstall(self):
        # Existing user Claude settings must remain intact
        proj = self.root / "my-repo"
        claude_dir = proj / ".claude"
        claude_dir.mkdir(parents=True)
        settings_file = claude_dir / "settings.json"
        original_settings = {
            "permissions": {"allow": ["Read"]},
            "hooks": {
                "PostToolUse": [
                    {"matcher": "Write", "hooks": [{"type": "command", "command": "prettier --write"}]}
                ]
            },
        }
        original_text = json.dumps(original_settings, indent=2) + "\n"
        settings_file.write_text(original_text, encoding="utf-8")

        # Dry run must not write
        dry = install_claude_code(project_dir=proj, db_path=self.db_path, dry_run=True)
        self.assertTrue(dry["changed"])
        self.assertEqual(settings_file.read_text(encoding="utf-8"), original_text)

        # Install + idempotent second install
        r1 = install_claude_code(project_dir=proj, db_path=self.db_path, guide=True, archive_tools=True)
        self.assertTrue(r1["changed"])
        self.assertIsNotNone(r1["backup"])
        installed_data = json.loads(settings_file.read_text(encoding="utf-8"))
        self.assertEqual(installed_data["permissions"], {"allow": ["Read"]})
        self.assertEqual(len(installed_data["hooks"]["PostToolUse"]), 2)  # prettier + elephas

        r2 = install_claude_code(project_dir=proj, db_path=self.db_path, guide=True, archive_tools=True)
        self.assertFalse(r2["changed"])
        self.assertFalse(r2["guide"]["changed"])

        # Hook doctor verifies full stack PASS
        diag = hook_doctor(self.book, settings_path=settings_file)
        self.assertTrue(diag["ok"])
        self.assertTrue(diag["fully_installed"])

        # Uninstall restores exact original settings object (preserving prettier & permissions)
        u1 = install_claude_code(project_dir=proj, db_path=self.db_path, guide=True, uninstall=True)
        self.assertTrue(u1["changed"])
        self.assertEqual(json.loads(settings_file.read_text(encoding="utf-8")), original_settings)
        self.assertEqual((proj / "CLAUDE.md").read_text(encoding="utf-8").strip(), "")

        # Codex config.toml install -> idempotent -> clean uninstall
        codex_cfg = self.root / "codex-config.toml"
        original_toml = 'model = "o3"\n'
        codex_cfg.write_text(original_toml, encoding="utf-8")
        c1 = install_codex(config_path=codex_cfg, project_dir=proj, db_path=self.db_path, guide=True)
        self.assertTrue(c1["changed"])
        self.assertIn("[mcp_servers.elephas]", codex_cfg.read_text(encoding="utf-8"))
        c2 = install_codex(config_path=codex_cfg, project_dir=proj, db_path=self.db_path, guide=True)
        self.assertFalse(c2["changed"])
        cu = install_codex(config_path=codex_cfg, project_dir=proj, db_path=self.db_path, guide=True, uninstall=True)
        self.assertTrue(cu["changed"])
        self.assertEqual(codex_cfg.read_text(encoding="utf-8"), original_toml)

        # Windows-style backslash paths must also remain idempotent
        win_cfg = self.root / "codex-win.toml"
        win_cfg.write_text('model = "o3"\n', encoding="utf-8")
        w1 = install_codex(config_path=win_cfg, db_path=Path(r"C:\Users\demo\notebook.sqlite"))
        w2 = install_codex(config_path=win_cfg, db_path=Path(r"C:\Users\demo\notebook.sqlite"))
        self.assertTrue(w1["changed"])
        self.assertFalse(w2["changed"])

        # CLI subprocess test for `elephas hook doctor --json`
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "elephas.cli",
                "--db",
                str(self.db_path),
                "hook",
                "doctor",
                "--settings",
                str(settings_file),
                "--json",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        cli_report = json.loads(proc.stdout)
        self.assertTrue(cli_report["ok"])


    def test_cli_version_revert_expand_consolidate_and_compact_resume_matcher(self):
        ver = subprocess.run(
            [sys.executable, "-m", "elephas.cli", "--version"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(ver.stdout.strip(), "elephas 0.9.0")

        n1 = self.book.remember(title="Cache", quote="Use Redis on port 6379.", source="s/1", pinned=True)
        n2 = self.book.remember(title="Cache", quote="Switch to Memcached on port 11211.", source="s/2", replaces=n1["id"])
        rev = subprocess.run(
            [sys.executable, "-m", "elephas.cli", "--db", str(self.db_path), "revert", n2["id"], "--reason", "Keep Redis", "--json"],
            text=True,
            capture_output=True,
            check=True,
        )
        rev_data = json.loads(rev.stdout)
        self.assertEqual(rev_data["restored"]["id"], n1["id"])

        big = "\n".join([f"line {i}" for i in range(60)] + ["CRITICAL_MARKER_777 failure"] + [f"tail {i}" for i in range(40)])
        sp = self.book.spill_observation(big, tool_name="Bash", threshold_chars=200)
        exp = subprocess.run(
            [sys.executable, "-m", "elephas.cli", "--db", str(self.db_path), "expand", sp["handle"], "--query", "CRITICAL_MARKER_777"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("CRITICAL_MARKER_777", exp.stdout)

        con = subprocess.run(
            [sys.executable, "-m", "elephas.cli", "--db", str(self.db_path), "consolidate"],
            text=True,
            capture_output=True,
            check=True,
        )
        con_data = json.loads(con.stdout)
        self.assertTrue(con_data["dry_run"])

        # Verify installer sets compact|resume matcher and hook_doctor includes cli_on_path check
        proj = self.root / "matcher-repo"
        proj.mkdir()
        install_claude_code(project_dir=proj, db_path=self.db_path)
        cfg = json.loads((proj / ".claude" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["hooks"]["SessionStart"][0]["matcher"], "compact|resume")
        diag = hook_doctor(self.book, settings_path=proj / ".claude" / "settings.json")
        self.assertIn("cli_on_path", {c["name"] for c in diag["checks"]})


if __name__ == "__main__":
    unittest.main()
