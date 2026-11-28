import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from fieldnote.store import Notebook
from fieldnote.turn import from_turn


class NotebookTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.book = Notebook(self.path / "notes.sqlite")

    def put(self, quote="Use the pocket edition.", **kw):
        return self.book.remember(
            title="Print format", quote=quote, source="meeting", **kw
        )

    def test_duplicate_retry_and_historical_scope(self):
        a = self.put(at="2025-01-01T12:00:00Z")
        b = self.put("改成 A5 印刷。", replaces=a["id"], at="2025-01-02T12:00:00Z")
        self.assertEqual(a["id"], self.put(at="2025-01-01T12:00:00Z")["id"])
        self.assertEqual(
            [x["id"] for x in self.book.search("印刷", scope="owner")], [b["id"]]
        )
        self.assertEqual(self.book.search("pocket"), [])
        self.assertEqual(
            self.book.search("pocket", as_of="2025-01-02T00:00:00Z")[0]["id"], a["id"]
        )
        self.assertEqual(
            [v["id"] for v in self.book.history(b["id"])], [a["id"], b["id"]]
        )
        self.assertEqual(len(self.book.search("print", history=True)), 2)

    def test_evidence_and_identity(self):
        with self.assertRaises(ValueError):
            self.put(context="Something else was said")
        ref = self.put(role="reference")
        self.assertEqual(self.book.search("pocket", scope="owner"), [])
        with self.assertRaises(ValueError):
            self.put("A different role", replaces=ref["id"])
        with self.assertRaises(ValueError):
            self.book.search("a", as_of="2025-01-01")
        self.assertEqual(self.book.search("+++'"), [])

    def test_racing_corrections_claim_only_one_parent(self):
        a = self.put()

        def writer(i):
            try:
                return self.put(str(i), replaces=a["id"])["id"]
            except ValueError:
                return None

        with ThreadPoolExecutor(2) as pool:
            winners = list(filter(None, pool.map(writer, range(2))))
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(self.book.history(winners[0])), 2)

    def test_attachment_roundtrip_and_forget(self):
        data = io.BytesIO()
        Image.new("RGB", (16, 16), "salmon").save(data, format="PNG")
        blob = data.getvalue()
        a = self.put(image=blob)
        b = self.put("Corrected caption", replaces=a["id"])
        other = self.put("Another copy", image=blob)
        self.assertEqual(self.book.asset(b["id"]), ("image/png", blob))
        self.assertEqual(len(self.book.search(picture=blob)), 2)
        self.book.forget(b["id"])
        self.assertEqual(self.book.asset(other["id"])[1], blob)
        self.assertEqual(self.book.search("corrected", history=True), [])
        self.book.forget(other["id"])
        with self.book.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM assets").fetchone()[0], 0)

    def test_turn_binding(self):
        def event(payload):
            return json.dumps(
                dict(
                    type="response_item",
                    timestamp="2025-01-01T12:00:00Z",
                    payload=payload,
                )
            )

        def message(role, text):
            return event(
                dict(
                    type="message",
                    role=role,
                    content=[{"type": "input_text", "text": text}],
                )
            )

        q = ["Which paper size?", "Which cover?"]
        call = event(
            dict(
                type="function_call",
                name="request_user_input_async",
                call_id="call-1",
                arguments=json.dumps({"questions": [{"title": t} for t in q]}),
            )
        )
        items = [
            dict(
                questionItemId=json.dumps(["request_user_input_async", "call-1", idx]),
                question=title,
                answer=answer,
            )
            for idx, (title, answer) in enumerate(zip(q, ["A5", "Linen"]))
        ]

        def reply():
            return message(
                "user",
                "<send_user_message_question_reply>"
                + json.dumps(items)
                + "</send_user_message_question_reply>",
            )

        path = self.path / "sample.jsonl"
        path.write_text("\n".join((call, message("assistant", "A5"), reply())))
        row = from_turn(self.book, path, title="Cover", quote="Linen")
        self.assertEqual(row["context"], "Which cover?\nLinen")
        with path.open("a") as f:
            f.write("\n" + message("user", "Linen"))
        with self.assertRaises(ValueError):
            from_turn(self.book, path, title="Cover", quote="Linen")
        items[1]["question"] = q[0]
        path.write_text("\n".join((call, reply())))
        with self.assertRaises(ValueError):
            from_turn(self.book, path, title="Cover", quote="Linen")


if __name__ == "__main__":
    unittest.main()
