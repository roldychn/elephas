import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from elephas.hooks import handle_post_compact, handle_post_tool, handle_pre_compact
from elephas.store import Notebook


class HookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "hooks.sqlite"
        self.book = Notebook(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pre_compact_saves_checkpoint_and_emits_pinned_rules(self):
        self.book.remember(
            title="Cipher policy",
            quote="Use XChaCha20-Poly1305 for at-rest vault encryption.",
            source="security/turn-1",
            pinned=True,
        )
        self.book.save_checkpoint(
            topic="demo-app",
            goal="Migrate auth service",
            next_step="Run integration tests",
            rejected=["Do not re-enable legacy MD5 tokens"],
        )

        transcript = Path(self.tmp.name) / "session.jsonl"
        transcript.write_text(
            json.dumps({"role": "user", "content": "Finish cipher migration and audit webhooks"}) + "\n",
            encoding="utf-8",
        )

        res = handle_pre_compact(
            self.book,
            {
                "session_id": "sess-001",
                "cwd": "/workspace/demo-app",
                "transcript_path": str(transcript),
                "trigger": "auto",
            },
        )
        self.assertEqual(res["pinned_count"], 1)
        self.assertIn("XChaCha20-Poly1305", res["stdout"])
        self.assertIn("Do not re-enable legacy MD5 tokens", res["stdout"])
        latest = self.book.latest_checkpoint(topic="demo-app")
        self.assertIsNotNone(latest)
        self.assertIn("cipher migration", latest["goal"])
        self.assertEqual(latest["rejected"], ["Do not re-enable legacy MD5 tokens"])

    def test_post_compact_returns_claude_code_json_and_audits_summary(self):
        old = self.book.remember(
            title="Print size",
            quote="Use A4 for print editions.",
            source="design/turn-1",
            pinned=True,
        )
        self.book.remember(
            title="Print size",
            quote="Switch print editions to A5; keep digital PDF at A4.",
            source="design/turn-4",
            replaces=old["id"],
        )
        transcript = Path(self.tmp.name) / "compact.jsonl"
        transcript.write_text(
            json.dumps({
                "type": "summary",
                "summary": "Conversation summary: Print editions remain A4.",
            }) + "\n",
            encoding="utf-8",
        )

        res = handle_post_compact(
            self.book,
            {
                "session_id": "sess-002",
                "cwd": "/workspace/design",
                "transcript_path": str(transcript),
                "source": "compact",
            },
        )
        parsed = json.loads(res["stdout"])
        hook_out = parsed["hookSpecificOutput"]
        self.assertEqual(hook_out["hookEventName"], "SessionStart")
        self.assertIn("A5", hook_out["additionalContext"])
        self.assertIn("Switch print editions to A5", hook_out["additionalContext"])

    def test_post_compact_silent_on_empty_notebook(self):
        res = handle_post_compact(self.book, {"session_id": "empty", "cwd": "/tmp/blank"})
        self.assertEqual(res["stdout"], "")
        self.assertEqual(res["output"], {})

    def test_post_tool_spills_bulky_output_and_skips_short_or_elephas(self):
        short = handle_post_tool(
            self.book,
            {"session_id": "s1", "tool_name": "Bash", "tool_response": "ok"},
            threshold=200,
        )
        self.assertFalse(short["spilled"])
        self.assertEqual(short["stdout"], "")

        big_log = "\n".join(
            [f"INFO step {i}: processing shard" for i in range(40)]
            + ["ERROR FATAL_TOKEN=ERR-9042 checksum mismatch on shard 41"]
            + [f"INFO step {i}: cleanup" for i in range(42, 60)]
        )
        # Skip Elephas's own MCP calls to prevent recursion
        own = handle_post_tool(
            self.book,
            {"session_id": "s1", "tool_name": "mcp__elephas__expand_observation", "tool_response": big_log},
            threshold=200,
        )
        self.assertFalse(own["spilled"])

        spilled = handle_post_tool(
            self.book,
            {
                "session_id": "s1",
                "tool_name": "Bash",
                "tool_input": {"command": "pytest -vv"},
                "tool_response": {"stdout": big_log, "stderr": ""},
            },
            threshold=200,
        )
        self.assertTrue(spilled["spilled"])
        obs_id = spilled["obs_id"]
        self.assertTrue(obs_id.startswith("obs://"))
        parsed = json.loads(spilled["stdout"])
        self.assertEqual(parsed["hookSpecificOutput"]["hookEventName"], "PostToolUse")
        self.assertIn(obs_id, parsed["hookSpecificOutput"]["additionalContext"])

        expanded = self.book.expand_observation(obs_id, query="ERR-9042")
        self.assertIn("FATAL_TOKEN=ERR-9042", expanded["content"])

    def test_cli_hook_subprocess_and_malformed_stdin_resilience(self):
        self.book.remember(
            title="Rate limit",
            quote="Enforce 120 req/min burst 20 on public endpoints.",
            source="api/turn-2",
            pinned=True,
        )
        proc = subprocess.run(
            [sys.executable, "-m", "elephas.cli", "--db", str(self.db_path), "hook", "post-compact"],
            input="not-valid-json{{{",
            text=True,
            capture_output=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["hookSpecificOutput"]["hookEventName"], "SessionStart")
        self.assertIn("120 req/min", payload["hookSpecificOutput"]["additionalContext"])


    def test_cpu_context_pack_preserves_bm25_relevance_over_recency(self):
        from elephas.context_pack import build_context_pack

        self.book.remember(
            title="Database migration policy",
            quote="Always run Alembic migrations inside an explicit transaction with lock_timeout=5s.",
            source="ops/turn-1",
            at="2025-01-01T10:00:00Z",
        )
        # Newer lexical distractor touching only one incidental token
        self.book.remember(
            title="Coffee chat",
            quote="We talked about explicit vacation dates and lunch plans.",
            source="chat/turn-99",
            at="2026-06-01T10:00:00Z",
        )
        pack = build_context_pack(
            self.book,
            "What is the Alembic database migration lock_timeout policy?",
            scope="all",
            max_items=2,
            allow_low_confidence=True,
        )
        self.assertGreaterEqual(len(pack["evidence"]), 1)
        self.assertEqual(pack["evidence"][0]["title"], "Database migration policy")


if __name__ == "__main__":
    unittest.main()
