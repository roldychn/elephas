import hashlib
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from elephas import spark

BASE = "http://127.0.0.1:7861"
SOURCE = "user_codex_aaaaaaaaaaaaaaaa"


def evidence(rule="Archive logs after 30 days.", *, context=None, **updates):
    context_line = f"\n对话上下文：{context}" if context else ""
    text = f"{rule}\n用户原话：{rule}{context_line}\n来源：/synthetic/session @ 100.000000"
    digest = hashlib.sha1(f"{SOURCE}\0{text}".encode()).hexdigest()[:16]
    uid = f"{SOURCE}_{digest}"
    row = {
        "id": uid,
        "source": SOURCE,
        "source_type": "agent_session",
        "text": text,
        "trust_tier": "owner_quote",
        "tags": json.dumps(["user-authored", "evidence-bound", "decision"]),
        "status": "active",
        "valid_from": 100,
        "valid_until": 0,
        "lineage": {"root_id": uid, "nodes": [{"id": uid, "status": "active"}], "edges": []},
    }
    return {**row, **updates}


def replies(*rows, missing=()):
    return {"items": list(rows), "count": len(rows), "missing": list(missing)}


class VerifySparkReceiptsTests(unittest.TestCase):
    def setUp(self):
        clock = patch.object(spark.time, "time", return_value=150)
        clock.start()
        self.addCleanup(clock.stop)

    def check_one(self, row, *, summary=None):
        with patch.object(spark, "fetch_evidence", return_value=replies(row)):
            return spark.verify_receipts(BASE, [row["id"]], summary=summary)

    def test_verbatim_snapshot_checks_only_ids_and_does_not_echo_content(self):
        rule = "Archive logs after 30 days."
        row = evidence(rule)
        summary = f"Prepare the handoff.\n- {rule}"
        with patch.object(spark, "_post", return_value=replies(row)) as post:
            result = spark.verify_receipts(BASE, [f"ev://{row['id']}", row["id"]], summary=summary)
        post.assert_called_once_with(BASE, "/api/evidence/batch", {"ids": [row["id"]], "include_lineage": True})
        self.assertEqual(result, {
            "ok": True, "checked_count": 1, "items": [{
                "receipt": "ev://" + row["id"], "status": "current", "summary_status": "preserved",
            }],
        })
        self.assertNotIn(rule, json.dumps(result))
        self.assertNotIn("synthetic/session", json.dumps(result))

    def test_summary_change_and_unverified_paraphrase_fail_closed(self):
        row = evidence()
        for summary, expected in (
            ("Archive logs after 30 hours.", "needs_review"),
            ("Archive logs after 30 days. Archive logs after 30 hours.", "needs_review"),
            ("Store logs for 30 days.", "unverified"),
        ):
            with self.subTest(summary=summary):
                result = self.check_one(row, summary=summary)
                self.assertFalse(result["ok"])
                self.assertEqual(result["items"][0]["summary_status"], expected)
        result = self.check_one(row, summary="Archive logs after 30 hours.")
        self.assertEqual(result["items"][0]["changed_qualifiers"], ["unit"])

    def test_current_choice_with_context_requires_review_of_the_context(self):
        row = evidence("The second option.", context="QuestionContext: 1. Text. 2. PDF.")
        self.assertTrue(self.check_one(row)["ok"])
        result = self.check_one(row, summary="The second option.")
        self.assertFalse(result["ok"])
        self.assertEqual(result["items"][0]["summary_status"], "unverified")

    def test_bound_choice_must_match_both_fields_and_is_only_compared_locally(self):
        for question, answer in [
            ("Choose a format.", "The second option."),
            ("保留旧列表吗？", "保留旧列表和例外。"),
        ]:
            row = evidence(answer, context=f"QuestionContext: {question}")
            for changed, expected in [
                ({}, "preserved"), ({"answer": answer[:-1]}, "answer_changed"),
                ({"question": question + " "}, "question_changed"),
            ]:
                with patch.object(spark, "_post", return_value=replies(row)) as post:
                    result = spark.verify_receipts(
                        BASE, [row["id"]], choice={"question": question, "answer": answer, **changed}, timeout=3,
                    )
                post.assert_called_once_with(
                    BASE, "/api/evidence/batch", {"ids": [row["id"]], "include_lineage": True}, timeout=3,
                )
                self.assertEqual(result["ok"], expected == "preserved")
                self.assertEqual(result["items"][0]["choice_status"], expected)
                for text in (question, answer):
                    self.assertNotIn(text, json.dumps(result, ensure_ascii=False))

    def test_missing_ambiguous_or_expired_question_never_verifies_a_choice(self):
        pair = {"question": "Use the preview?", "answer": "Yes"}
        for context in (None, "Use the preview?", "QuestionContext:", "QuestionContext: Use the preview?\n对话上下文：x"):
            row = evidence("Yes", context=context)
            with patch.object(spark, "fetch_evidence", return_value=replies(row)):
                self.assertFalse(spark.verify_receipts(BASE, [row["id"]], choice=pair)["ok"])
        row = evidence("Yes", context="QuestionContext: Use the preview?", status="superseded")
        with patch.object(spark, "fetch_evidence", return_value=replies(row)):
            self.assertFalse(spark.verify_receipts(BASE, [row["id"]], choice=pair)["ok"])
        for ids, option in (([], pair), ([row["id"]] * 2, pair), ([row["id"]], {}), ([row["id"]], [])):
            with self.assertRaises(ValueError):
                spark.verify_receipts(BASE, ids, choice=option)
        with self.assertRaises(ValueError):
            spark.verify_receipts(BASE, [row["id"]], choice=pair, summary="Yes")

    def test_date_and_row_status_checks(self):
        for fields, status in (
            ({"status": "superseded"}, "superseded"),
            ({"status": "reverted"}, "reverted"),
            ({"status": "inactive"}, "inactive"),
            ({"valid_until": 150}, "expired"),
            ({"valid_from": 151}, "not_yet_valid"),
            ({"valid_until": None}, "unverified"),
            ({"valid_from": True}, "unverified"),
        ):
            with self.subTest(fields=fields):
                result = self.check_one(evidence(**fields))
                self.assertFalse(result["ok"])
                self.assertEqual(result["items"][0]["status"], status)

    def test_conflicts_and_restoration_in_lineage(self):
        row = evidence()
        other = evidence("Delete logs.")["id"]
        row["lineage"]["nodes"].append({"id": other, "status": "active"})
        edge = {"from_id": other, "to_id": row["id"], "edge_type": "contested_with"}
        row["lineage"]["edges"].append(edge)
        self.assertEqual(self.check_one(row)["items"][0]["status"], "contested")
        edge["edge_type"] = "supersedes"
        self.assertEqual(self.check_one(row)["items"][0]["status"], "superseded")
        row["lineage"]["nodes"][-1]["status"] = "reverted"
        self.assertTrue(self.check_one(row)["ok"])

    def test_empty_graph_from_older_records_and_missing_graph(self):
        row = evidence()
        row["lineage"]["nodes"] = []
        self.assertTrue(self.check_one(row)["ok"])
        row.pop("lineage")
        self.assertEqual(self.check_one(row)["items"][0]["status"], "unverified")

    def test_provenance_and_content_identity(self):
        row = evidence()
        for fields in (
            {"trust_tier": "distilled_session"},
            {"source_type": "decision"},
            {"tags": json.dumps(["user-authored"])},
            {"text": row["text"].replace("Archive", "Delete")},
        ):
            with self.subTest(fields=fields):
                result = self.check_one({**row, **fields})
                self.assertFalse(result["ok"])
                self.assertEqual(result["items"][0]["status"], "unverified")

    def test_invalid_or_unknown_receipts_and_network_failure(self):
        row = evidence()
        with patch.object(spark, "fetch_evidence", return_value=replies(missing=[row["id"]])) as fetch:
            self.assertFalse(spark.verify_receipts(BASE, [])["ok"])
            invalid = spark.verify_receipts(BASE, ["www.example.com/example"])
            self.assertEqual(invalid["items"], [{"receipt": None, "status": "invalid"}])
            fetch.assert_not_called()
            result = spark.verify_receipts(BASE, [row["id"]])
            self.assertEqual(result["items"][0]["status"], "unavailable")
        with patch.object(spark, "fetch_evidence", side_effect=URLError("private internal address")):
            result = spark.verify_receipts(BASE, [row["id"]])
            self.assertEqual(result["items"][0]["status"], "unavailable")
            self.assertNotIn("private internal address", repr(result))

    def test_malformed_batch_and_duplicate_or_contradictory_evidence(self):
        row = evidence()
        for response in ({}, {"items": [row]}, replies(row, row), replies(row, missing=[row["id"]])):
            with self.subTest(response=response.keys()):
                with patch.object(spark, "fetch_evidence", return_value=response):
                    result = spark.verify_receipts(BASE, [row["id"]])
                self.assertEqual(result["items"][0]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
