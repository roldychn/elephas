import unittest

from elephas.scope_checks import changed_scope


class ChangedScopeTests(unittest.TestCase):
    def test_environment_changes_keep_the_command_and_object(self):
        quote = "Archive logs from staging after 30 days."
        for summary in [
            "Archive logs from production after 30 days.",
            "Archive logs from all environments after 30 days.",
            "Archive logs from staging and production after 30 days.",
            "Archive logs after 30 days.",
        ]:
            with self.subTest(summary=summary):
                self.assertEqual(changed_scope(quote, summary), ["scope"])

    def test_scope_and_action_can_change_together(self):
        quote = "Archive logs from staging after 30 days."
        changed = "Delete logs from production after 30 days."
        self.assertEqual(changed_scope(quote, changed), ["scope"])
        self.assertEqual(changed_scope(quote, quote + " " + changed), [])
        self.assertEqual(
            changed_scope(
                "Archive logs only in staging after 30 days.",
                "Archive logs in production after 30 days.",
            ),
            ["scope"],
        )

    def test_chinese_environment_and_device_changes(self):
        examples = [
            ("只归档测试环境的日志，保留30天。", "只归档生产环境的日志，保留30天。"),
            ("只重启工作站上的服务。", "只重启 Spark 上的服务。"),
            ("在工作站上重启服务。", "在 DGX Spark 上重启服务。"),
            ("归档测试环境的日志。", "归档所有环境的日志。"),
        ]
        for quote, summary in examples:
            with self.subTest(summary=summary):
                self.assertEqual(changed_scope(quote, summary), ["scope"])

    def test_sources_and_destinations_cannot_be_swapped(self):
        quote = "Copy logs from staging to production."
        self.assertEqual(
            changed_scope(quote, "Copy logs from production to staging."), ["scope"]
        )

    def test_original_and_conflicting_scope_can_coexist_in_summary(self):
        quote = "Archive logs from staging after 30 days."
        self.assertEqual(
            changed_scope(
                quote, quote + " Archive logs from production after 30 days."
            ),
            ["scope"],
        )

    def test_condition_reversal_and_omission(self):
        for quote, summaries in [
            (
                "Delete old files only if backup succeeded.",
                [
                    "Delete old files only if backup failed.",
                    "If backup fails, delete old files.",
                    "Delete old files.",
                ],
            ),
            (
                "只有备份验证通过后才删除旧文件。",
                ["只有备份验证失败后才删除旧文件。", "删除旧文件。"],
            ),
        ]:
            for summary in summaries:
                with self.subTest(summary=summary):
                    self.assertEqual(changed_scope(quote, summary), ["condition"])

    def test_unless_condition_change(self):
        examples = [
            (
                "Do not publish comments unless authorized.",
                "Do not publish comments unless requested.",
            ),
            ("除非审批通过，否则不要发布评论。", "除非审批失败，否则不要发布评论。"),
            ("归档日志，只有备份验证通过后才删除旧文件。", "归档日志，删除旧文件。"),
        ]
        for quote, summary in examples:
            with self.subTest(summary=summary):
                self.assertEqual(changed_scope(quote, summary), ["condition"])

    def test_correct_condition_does_not_hide_unconditional_instruction(self):
        quote = "只有备份验证通过后，才删除旧文件。"
        self.assertEqual(changed_scope(quote, quote + "删除旧文件。"), ["condition"])

    def test_joint_scope_and_condition_change(self):
        quote = "Deploy the service in staging only if tests pass."
        summary = "Deploy the service in production."
        self.assertEqual(changed_scope(quote, summary), ["condition", "scope"])

    def test_condition_of_one_environment_cannot_be_used_in_another(self):
        quote = "Delete old logs in staging only if the backup succeeded. Delete old logs in production."
        summary = "Delete old logs in staging. Delete old logs in production only if the backup succeeded."
        self.assertIn("condition", changed_scope(quote, summary))

    def test_equivalent_wording(self):
        examples = [
            ("Archive staging logs.", "Archive the logs from the staging environment."),
            (
                "Only restart services on the workstation.",
                "Reboot services on the workstation.",
            ),
            ("在工作站上重启服务。", "重新启动工作站的服务。"),
            (
                "Delete the old files only if the backup succeeded.",
                "If backup succeeds, remove old files.",
            ),
            ("只有备份验证通过后才删除旧文件。", "如果备份验证成功，就删除旧文件。"),
        ]
        for quote, summary in examples:
            with self.subTest(summary=summary):
                self.assertEqual(changed_scope(quote, summary), [])

    def test_separate_action_or_object_does_not_create_a_scope_conflict(self):
        quote = "Archive logs in staging."
        for summary in [
            quote + " Delete logs in production.",
            quote + " Archive reports in production.",
            quote + " Archive application logs in production.",
            quote + " Do not archive logs in production.",
            quote + " Restart services on Spark.",
            "Restart services on Spark.",
        ]:
            with self.subTest(summary=summary):
                self.assertEqual(changed_scope(quote, summary), [])
        self.assertEqual(
            changed_scope(
                "归档测试环境的日志。", "归档测试环境的日志，重启 Spark 上的服务。"
            ),
            [],
        )

    def test_unrelated_condition_does_not_create_a_conflict(self):
        quote = "Delete old files only if backup succeeded."
        self.assertEqual(
            changed_scope(quote, quote + " Delete new files only if backup failed."), []
        )

    def test_duration_is_checked_separately_from_condition(self):
        self.assertEqual(
            changed_scope(
                "Archive logs after 30 days.", "Archive logs after 30 hours."
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
