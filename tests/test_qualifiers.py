"""Regression checks for rule handoff, including changes that keep every number."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from elephas.context_pack import audit_summary, build_resume_pack
from elephas.rescue import replay
from elephas.store import Notebook


class QualifierTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = Notebook(self.root / "rules.sqlite")

    def test_qualifiers_require_review_without_rewriting_the_rule(self):
        for rule, summary, reason in (
            ("Never publish draft data.", "Publish draft data.", "negation"),
            ("仅保留12小时。", "仅保留12分钟。", "unit"),
            ("保留每月报表。", "保留每周报表。", "frequency"),
            ("Retry at most 3 times.", "Retry at least 3 times.", "limit"),
            ("Keep files except drafts.", "Keep files except images.", "exception"),
            ("保留所有原件，草稿除外。", "保留所有原件。", "exception"),
        ):
            with self.subTest(rule=rule):
                result = replay(summary, rule=rule, budget=128)
                audit = result["audit"]
                self.assertTrue(audit["drift_detected"])
                self.assertEqual(audit["preserved_count"], 0)
                self.assertFalse(audit["missing_constraints"])
                (finding,) = audit["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], [reason])
                self.assertEqual(finding["current_quote"], rule)
                self.assertIn(f"VERIFY {reason.upper()}", result["brief"])
                self.assertIn(rule, result["brief"])
                self.assertNotIn(summary, result["brief"])
                self.assertLessEqual(result["estimated_tokens"], 128)
                self.assertEqual([n["quote"] for n in result["history"]], [rule])

    def test_numbers_with_chinese_neighbors_and_misleading_substrings(self):
        for value, other in (
            ("14", "14.5"),
            ("14", "-14"),
            ("14", "114"),
            ("14", "14:30"),
            ("14", "12-14"),
            ("14", "2026-12-14"),
            ("01:00", "01:00:30"),
            ("2025-03-01", "2025-03-02"),
            ("-3.2", "3.2"),
        ):
            with self.subTest(value=value, other=other):
                quote = f"记录原值{value}并确认。"
                item = self.book.remember(quote=quote, title="Rule", source="demo")
                self.assertFalse(
                    audit_summary(self.book, quote, items=[item])["drift_detected"]
                )
                audit = audit_summary(
                    self.book, quote.replace(value, other), items=[item]
                )
                self.assertTrue(audit["drift_detected"])
                self.assertIn(value, audit["missing_constraints"][0]["missing_markers"])

    def test_duration_requires_a_matching_subject_across_rewordings(self):
        for rule, changed, control in (
            (
                "Keep logs for 30 days.",
                "Erase the logs after 30 hours.",
                "Keep logs. Retry after 30 hours.",
            ),
            ("日志保留30天。", "30小时后删除日志。", "保留日志。30小时后删除备份。"),
        ):
            with self.subTest(rule=rule):
                review = replay(changed, rule=rule)["audit"]["needs_review"]
                self.assertEqual(review[0]["changed_qualifiers"], ["unit"])
                self.assertFalse(replay(control, rule=rule)["audit"]["needs_review"])

    def test_other_clauses_cannot_flip_a_rule(self):
        for rule, summary in (
            ("Keep two copies.", "Do not upload. Keep two copies."),
            ("Never share this file.", "Don't share this file."),
            ("不要公开数据。", "禁止公开数据。每周检查。"),
            (
                "Keep files except drafts.",
                "Keep files except drafts. Never delete the report.",
            ),
            ("Keep originals.", "Keep originals and do not keep copies."),
        ):
            with self.subTest(rule=rule):
                self.assertFalse(replay(summary, rule=rule)["audit"]["drift_detected"])

    def test_semantic_relevance_can_be_high_for_opposites(self):
        class HighSimilarity:
            def compute_score(self, pairs, normalize):
                return [9.0] * len(pairs)

        class Engine:
            reranker = HighSimilarity()

        self.book.remember(
            title="Log storage", quote="Keep logs for 3 days.", source="example"
        )
        result = audit_summary(self.book, "Keep logs for 3 weeks.", engine=Engine())
        self.assertTrue(result["semantic_verifier"])
        self.assertEqual(result["needs_review"][0]["changed_qualifiers"], ["unit"])

    def test_compact_summary_with_a_clashing_instruction_still_warns(self):
        self.book.remember(
            title="Copies", quote="Keep 14 daily copies.", source="example", pinned=True
        )
        result = build_resume_pack(
            self.book,
            "copies",
            token_budget=128,
            summary="Keep 14 daily copies. Do not keep 14 daily copies.",
        )
        self.assertIn("VERIFY NEGATION", result["resume_brief"])

    def test_disposable_cli_with_an_arbitrary_rule(self):
        target = self.root / "untouched"
        env = {**os.environ, "ELEPHAS_HOME": str(target), "PYTHONUTF8": "1"}
        args = [
            sys.executable,
            "-m",
            "elephas",
            "rescue",
            "--rule",
            "保留所有原件，草稿除外。",
        ]
        missing = subprocess.run(args, capture_output=True, encoding="utf-8", env=env)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("--rule requires --summary", missing.stderr)
        result = subprocess.run(
            [*args, "--summary", "保留所有原件。", "--json"],
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(len(report["history"]), 1)
        self.assertEqual(
            report["audit"]["needs_review"][0]["changed_qualifiers"], ["exception"]
        )
        self.assertFalse(target.exists())
