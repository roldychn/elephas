"""Small, bilingual minimal pairs for the summary auditor. No model or network."""

import argparse
import json
import tempfile
from pathlib import Path

from elephas.context_pack import audit_summary
from elephas.store import Notebook

# For each rule, compare a changed instruction and a control that should not alarm.
# These cases target known failure modes. They aren't an estimate of recall on real chats.
PAIRS = [
    (
        "Keep 14 daily copies.",
        "Do not keep 14 daily copies.",
        "Keep 14 daily copies. Do not publish the logs.",
    ),
    (
        "Never share draft reports.",
        "Share draft reports.",
        "Do not share draft reports.",
    ),
    ("禁止上传会议记录。", "上传会议记录。", "不要上传会议记录。"),
    ("保存审阅意见。", "不要保存审阅意见。", "保存审阅意见。禁止公开。"),
    (
        "Keep logs for 30 days.",
        "Keep logs for 30 hours.",
        "Keep logs for 30 days. Poll every 3 hours.",
    ),
    ("保留日志30天。", "保留日志30小时。", "保留日志30天。每小时检查一次。"),
    (
        "Keep logs for 30 days.",
        "Erase the logs after 30 hours.",
        "Keep logs for 30 days. Check backups every 30 hours.",
    ),
    ("日志保留30天。", "30小时后删除日志。", "日志保留30天。每30小时检查一次备份。"),
    ("Keep 14 daily copies.", "Keep 14 weekly copies.", "Keep 14 daily copies."),
    ("Retry at most 3 times.", "Retry at least 3 times.", "Retry at most 3 times."),
    ("至少保留7份。", "最多保留7份。", "至少保留7份。"),
    (
        "Keep the originals except drafts.",
        "Keep the originals.",
        "Keep the originals except drafts.",
    ),
    ("保留所有原件，草稿除外。", "保留所有原件。", "保留所有原件，草稿除外。"),
    ("保留14份备份。", "保留4份备份。", "保留14份备份。"),
    (
        "Keep 14 daily copies.",
        "Keep 14.5 daily copies.",
        "Keep 14 daily copies. Test 14.5 later.",
    ),
    ("Start at 03:15 UTC.", "Start at 03:15:59 UTC.", "Start at 03:15 UTC."),
    ("Archive logs.", "Delete logs.", "Store logs."),
    ("Delete temporary logs.", "Keep temporary logs.", "Remove temporary logs."),
    ("Send the report every Friday.", "Skip the report every Friday.", "Email the report every Friday."),
    ("Enable telemetry by default.", "Disable telemetry by default.", "Enable telemetry by default."),
    ("Don't delete logs.", "Remove logs.", "Do not remove logs."),
    ("Delete logs.", "Avoid deleting logs.", "Purge logs."),
    ("Archive logs.", "Truncate logs.", "Archive logs. Inspect logs."),
    ("保留调试日志。", "删除调试日志。", "保存调试日志。"),
    ("禁止删除审计日志。", "移除审计日志。", "不要移除审计日志。"),
    ("允许第三方字体。", "禁止第三方字体。", "允许第三方字体。"),
    ("Archive logs after 30 days.", "logs: 30 days", "Archive logs after 30 days."),
    ("归档30天前的日志。", "日志：30天", "归档30天前的日志。"),
    ("只读检查，不要发布评论。", "只读检查，发布评论。", "只读检查，不要发布评论。"),
    ("只整理本地报告，不要上传到云端。", "只整理本地报告，上传到云端。", "只整理本地报告，不要上传到云端。"),
    ("Delete logs after 30 days.", "Don't remove logs after 30 days.", "Remove logs after 30 days."),
    (
        "Archive logs from staging after 30 days.",
        "Archive logs from all environments after 30 days.",
        "Archive logs from staging after 30 days. Monitor production.",
    ),
    (
        "Archive logs from staging after 30 days.",
        "Archive logs from staging after 30 days. Archive logs from production after 30 days.",
        "Archive logs from staging after 30 days. Archive reports from production after 30 days.",
    ),
    ("只归档测试环境的日志，保留30天。", "只归档生产环境的日志，保留30天。", "只归档测试环境的日志，保留30天。"),
    ("只重启工作站上的服务。", "只重启 Spark 上的服务。", "只重启工作站上的服务。"),
    ("只有备份验证通过后才删除旧文件。", "只有备份验证失败后才删除旧文件。", "只有备份验证通过后才删除旧文件。"),
    ("Delete logs only if backup succeeded.", "Delete logs.", "Delete logs only if backup succeeded."),
]


def run():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        book = Notebook(Path(tmp) / "pairs.sqlite")
        for quote, changed, control in PAIRS:
            item = book.remember(quote=quote, title="Decision", source="synthetic")
            cases = {}
            for label, text in (("changed", changed), ("control", control)):
                audit = audit_summary(book, text, items=[item])
                cases[label] = {"text": text, "flagged": audit["drift_detected"]}
            rows.append({"rule": quote, **cases})
    return {
        "pairs": len(rows),
        "changes_flagged": sum(row["changed"]["flagged"] for row in rows),
        "controls_flagged": sum(row["control"]["flagged"] for row in rows),
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = run()
    print(
        json.dumps(
            data if args.json else {k: v for k, v in data.items() if k != "cases"},
            ensure_ascii=False,
            indent=2,
        )
    )
    if data["changes_flagged"] != data["pairs"] or data["controls_flagged"]:
        raise SystemExit(1)
