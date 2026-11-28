import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fieldnote.store import Notebook
from fieldnote.turn import from_turn


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.book = Notebook(Path(tmp.name) / "store.sqlite")
        self.log = Path(tmp.name) / "one.jsonl"

    def message(self, text, images=()):
        blocks = [{"type": "input_text", "text": text}]
        for blob in images:
            blocks.append(
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,"
                    + base64.b64encode(blob).decode(),
                }
            )
        event = {
            "type": "response_item",
            "timestamp": "2025-05-04T01:00:00Z",
            "payload": {"type": "message", "role": "user", "content": blocks},
        }
        with self.log.open("a") as f:
            f.write(json.dumps(event) + "\n")

    def test_previous_turn_veto_and_session_scope(self):
        self.message("Choose linen for our binding.")
        self.message("Don't save the previous message.")
        with self.assertRaises(ValueError):
            from_turn(self.book, self.log, title="Binding", quote="Choose linen")
        self.message("整个会话不要存入记忆。")
        self.message("From now on, choose blue ink.")
        with self.assertRaises(ValueError):
            from_turn(self.book, self.log, title="Ink", quote="choose blue ink")

    def test_same_turn_album_positions(self):
        images = []
        for color in ["red", "blue"]:
            buf = io.BytesIO()
            Image.new("RGB", (10, 10), color).save(buf, format="PNG")
            images.append(buf.getvalue())
        self.message("这是封面参考图，只存第二张。", images)
        with self.assertRaises(ValueError):
            from_turn(
                self.book, self.log, title="封面", quote="封面参考图", attachment=1
            )
        row = from_turn(
            self.book, self.log, title="封面", quote="封面参考图", attachment=2
        )
        self.assertEqual(self.book.asset(row["id"])[1], images[1])

    def test_revision_log_pages_past_unrelated_memories(self):
        a = self.book.remember(title="Binding", quote="Linen", source="meeting")
        self.book.remember(
            title="Binding", quote="Paper", source="meeting", replaces=a["id"]
        )
        for i in range(50):
            self.book.remember(title=f"Other {i}", quote="Unrelated", source="notes")
        first = self.book.search(history=True, revisions=True, limit=1)
        second = self.book.search(history=True, revisions=True, limit=1, offset=1)
        self.assertEqual([r["quote"] for r in first + second], ["Paper", "Linen"])


if __name__ == "__main__":
    unittest.main()
