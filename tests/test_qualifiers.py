"""Regression checks for rule handoff, including changes that keep every number."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from elephas.context_pack import audit_summary, build_resume_pack
from elephas.qualifiers import changed_qualifiers, clause_index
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

    def test_action_groups_flag_effect_changes_and_ignore_same_group_synonyms(self):
        for rule, summary in (
            ("Archive logs.", "Delete logs."),
            ("Archive logs after 30 days.", "Delete logs after 30 days."),
            ("Keep 14 daily copies.", "Purge 14 daily copies."),
            ("Store audit logs.", "Erase audit logs."),
            ("Delete temporary logs.", "Keep temporary logs."),
            ("Send the report every Friday.", "Skip the report every Friday."),
            ("Enable telemetry by default.", "Disable telemetry by default."),
            ("Allow third-party fonts.", "Forbid third-party fonts."),
            ("Debug logs are retained for 30 days.", "Debug logs are deleted for 30 days."),
            ("Only keep debug logs.", "Only delete debug logs."),
            ("保留调试日志。", "删除调试日志。"),
            ("归档旧日志。", "清除旧日志。"),
            ("仅保留12小时。", "仅删除12小时。"),
            ("启用匿名遥测。", "禁用匿名遥测。"),
        ):
            with self.subTest(changed=(rule, summary)):
                result = replay(summary, rule=rule, budget=128)
                (finding,) = result["audit"]["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], ["action"])
                self.assertIn("VERIFY ACTION", result["brief"])

        for rule, summary in (
            ("Delete logs.", "Remove logs."),
            ("Delete temporary logs.", "Purge temporary logs."),
            ("Archive audit logs.", "Store audit logs."),
            ("Keep logs for 30 days.", "Retain logs for 30 days."),
            ("Keep logs for 30 days.", "Delete logs after 30 days."),
            ("日志保留30天。", "30天后删除日志。"),
            ("删除旧日志。", "移除旧日志。"),
            ("保留原始文件。", "保存原始文件。"),
        ):
            with self.subTest(quiet=(rule, summary)):
                self.assertFalse(replay(summary, rule=rule)["audit"]["drift_detected"])

    def test_negation_stays_orthogonal_across_synonyms_modals_and_bullets(self):
        for rule, summary in (
            ("Delete logs.", "Don't delete logs."),
            ("Don't delete logs.", "Remove logs."),
            ("Delete logs.", "Never remove logs."),
            ("Do not archive draft logs.", "Store draft logs."),
            ("Delete logs.", "Cannot delete logs."),
            ("Delete logs.", "Can't delete logs."),
            ("Delete logs.", "Should not delete logs."),
            ("Delete logs.", "Must not delete logs."),
            ("Delete logs.", "No longer delete logs."),
            ("Delete logs.", "Avoid deleting logs."),
            ("Delete logs.", "Stop deleting logs."),
            ("Keep logs.", "Do not keep the logs."),
            ("Keep logs.", "- Do not keep logs."),
            ("Must delete logs.", "Must not delete logs."),
            ("Users must delete logs.", "Users must not delete logs."),
            ("Always sign webhooks.", "Never sign webhooks."),
            ("Encrypt backups.", "Avoid encrypting backups."),
            ("保留调试日志。", "不再保留调试日志。"),
            ("禁止删除审计日志。", "移除审计日志。"),
            ("允许第三方字体。", "禁止第三方字体。"),
            ("删除日志。", "不删除日志。"),
            ("删除日志。", "请勿删除日志。"),
            ("删除日志。", "别删除日志。"),
            ("禁止使用旧接口。", "使用旧接口。"),
        ):
            with self.subTest(negated=(rule, summary)):
                (finding,) = replay(summary, rule=rule)["audit"]["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], ["negation"])

        # Double-polarity transitions stay conservative so "Don't archive -> Delete" cannot slip through.
        (double_flip,) = replay("Delete logs.", rule="Don't archive logs.")["audit"]["needs_review"]
        self.assertEqual(double_flip["changed_qualifiers"], ["action", "negation"])

        # Equivalent negated synonyms and non-negation Chinese compounds must stay quiet.
        for rule, summary in (
            ("Don't delete logs.", "Do not remove logs."),
            ("Never archive drafts.", "Don't store drafts."),
            ("不要删除日志。", "禁止移除日志。"),
            ("禁止使用旧接口。", "不要使用旧接口。"),
            ("按级别保留日志。", "按级别保留日志。"),
            ("不同版本单独归档。", "不同版本单独归档。"),
        ):
            with self.subTest(quiet=(rule, summary)):
                self.assertFalse(replay(summary, rule=rule)["audit"]["drift_detected"])

        # Partial multi-clause match must still flag a dropped second clause.
        partial = replay("Do not remove logs.", rule="Don't delete logs. Encrypt backups.")
        self.assertTrue(partial["audit"]["drift_detected"])
        self.assertTrue(partial["audit"]["missing_constraints"])

        # Double negation is ignored conservatively rather than guessed.
        self.assertEqual(
            changed_qualifiers("Delete logs.", clause_index("Do not never delete logs.")),
            [],
        )

    def test_unknown_verbs_go_to_needs_review_only_when_changed_without_preservation(self):
        for rule, summary in (
            ("Keep logs for 30 days.", "Truncate logs for 30 days."),
            ("Archive logs.", "Redact logs."),
            ("Archive logs.", "Overwrite logs."),
            ("Schedule backups at 03:15 UTC.", "Cancel backups at 03:15 UTC."),
            ("Ship archive files.", "Skip archive files."),
            ("保留调试日志。", "截断调试日志。"),
            ("加密备份文件。", "解密备份文件。"),
            ("加密归档文件。", "解密归档文件。"),
            ("Archive logs.", "* Delete logs."),
            ("Archive logs.", "Archive logs. Delete logs."),
        ):
            with self.subTest(review=(rule, summary)):
                (finding,) = replay(summary, rule=rule)["audit"]["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], ["action"])

        for rule, summary in (
            ("Schedule backups at 03:15 UTC.", "Schedule backups at 03:15 UTC."),
            ("Archive logs.", "Archive logs. Inspect logs."),
            ("Encrypt backups.", "Encrypting backups."),
            ("加密备份文件。", "加密备份文件。"),
        ):
            with self.subTest(quiet=(rule, summary)):
                self.assertFalse(replay(summary, rule=rule)["audit"]["drift_detected"])

        # Public 2-tuple clause_index / changed_qualifiers contract remains intact.
        clauses, durations = clause_index("Archive logs for 30 days.")
        self.assertIsInstance(clauses, dict)
        self.assertIsInstance(durations, dict)
        self.assertEqual(
            changed_qualifiers("Archive logs.", clause_index("Delete logs.")),
            ["action"],
        )
