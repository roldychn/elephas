"""Regression cases for omitted actions and Chinese multi-clause handoffs."""

import unittest

from elephas.qualifiers import analyze_qualifiers, clause_index
from elephas.rescue import replay


class ActionOmissionTests(unittest.TestCase):
    def test_duration_label_does_not_preserve_the_action(self):
        for rule, summary in (
            ("Archive logs after 30 days.", "logs: 30 days"),
            ("Archive the audit logs after 30 days.", "Audit logs:30 days."),
            ("Archive logs after 30 days.", "Logs for 30 days."),
            ("Do not delete logs after 30 days.", "Logs: 30 days."),
            ("归档30天前的日志。", "日志：30天"),
            ("日志保留30天。", "日志：30天"),
        ):
            with self.subTest(rule=rule, summary=summary):
                report = replay(summary, rule=rule)
                audit = report["audit"]
                self.assertTrue(audit["drift_detected"])
                self.assertEqual(audit["preserved_count"], 0)
                (finding,) = audit["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], ["action_missing"])
                self.assertEqual(finding["current_quote"], rule)
                self.assertIn(rule, report["brief"])

    def test_label_requires_the_same_object_and_no_matching_action(self):
        for rule, summary, preserved in (
            ("Archive logs after 30 days.", "Reports: 30 days.", False),
            ("Archive logs after 30 days.", "Logs: 30.5 days.", False),
            ("Archive logs after 30 days.", "Logs: 30 days, backups: 14 days.", False),
            ("Archive logs after 30 days.", "Logs: 01:30 days.", False),
            ("Archive logs after 30 days.", "Audit logs for 30 days.", False),
            ("Archive logs after 30 days.", "Archive logs after 30 days. Logs: 30 days.", True),
            ("Archive logs after 30 days.", "Store logs after 30 days.", True),
            ("Delete logs after 30 days.", "Remove logs after 30 days.", True),
            ("归档30天前的日志。", "备份：30天。", False),
            ("归档30天前的日志。", "归档30天前的日志。日志：30天。", True),
        ):
            with self.subTest(rule=rule, summary=summary):
                changes, matches = analyze_qualifiers(rule, clause_index(summary))
                self.assertNotIn("action_missing", changes)
                self.assertEqual(matches, preserved)

    def test_chinese_comma_separates_the_prohibition_from_another_action(self):
        for rule, summary in (
            ("只读检查，不要发布评论。", "只读检查，发布评论。"),
            ("只读检查，不发布评论。", "只读检查，发布评论。"),
            ("只读检查，不可以发布评论。", "只读检查，发布评论。"),
            ("只读检查，不要发布评论。", "只读检查，然后发布评论。"),
            ("只读检查，不要发布评论。", "只读检查 、 发布评论。"),
            ("只整理本地报告，不要上传到云端。", "只整理本地报告，上传到云端。"),
            ("检查 Spark，不要发布评论。", "检查 Spark，发布评论。"),
            ("不要删除日志，保留每日报表。", "移除日志，保留每日报表。"),
            ("只读检查，不要发布评论。", "只读检查，别发布评论。发布评论。"),
        ):
            with self.subTest(rule=rule, summary=summary):
                (finding,) = replay(summary, rule=rule)["audit"]["needs_review"]
                self.assertEqual(finding["changed_qualifiers"], ["negation"])
                self.assertEqual(finding["current_quote"], rule)

    def test_chinese_equivalent_phrasing_and_unrelated_negation(self):
        for rule, summary in (
            ("只读检查，不要发布评论。", "只读检查，禁止分享评论。"),
            ("检查运行情况，禁止删除日志。", "检查运行情况, 不要移除日志。"),
            ("保留所有原件，草稿除外。", "保留所有原件，草稿除外。"),
            ("发布状态报告。", "发布状态报告，不要删除日志。"),
            ("发布状态报告。", "不得已发布状态报告。发布状态报告。"),
        ):
            with self.subTest(rule=rule, summary=summary):
                self.assertFalse(replay(summary, rule=rule)["audit"]["drift_detected"])
