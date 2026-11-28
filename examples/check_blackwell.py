"""Run with Fieldnote installed, from a source checkout that includes docs/notebook.png."""

import json
import tempfile
from importlib.resources import files
from pathlib import Path

from fieldnote.semantic import Semantic
from fieldnote.store import Notebook

with tempfile.TemporaryDirectory() as tmp:
    book = Notebook(Path(tmp) / "check.sqlite")
    originals = [
        files("fieldnote").joinpath("assets/astronaut.png").read_bytes(),
        (Path(__file__).resolve().parents[1] / "docs/notebook.png").read_bytes(),
    ]
    receipts = [
        book.remember(
            title="Reference",
            quote=f"Attachment {i + 1}",
            role="reference",
            source="public example",
            image=blob,
        )["id"]
        for i, blob in enumerate(originals)
    ]
    decision = book.remember(
        title="Issue size", quote="Keep the A5 pocket edition.", source="print meeting"
    )
    engine = Semantic()
    assert engine.sync(book) == 3
    assert engine.sync(book) == 0
    ranks = {}
    for description, expected in [
        ("Portrait of a woman in an orange space suit", receipts[0]),
        (
            "A screenshot of a notebook website with a search bar and navigation",
            receipts[1],
        ),
    ]:
        results = book.search(description, scope="images", engine=engine)
        ranks[description] = [r["id"] for r in results].index(expected) + 1
    assert all(n == 1 for n in ranks.values()), ranks
    for uid, blob in zip(receipts, originals):
        hit = book.search(picture=blob, scope="images", engine=engine)[0]
        assert hit["id"] == uid and book.asset(uid)[1] == blob
    assert (
        book.search("paper size", scope="owner", engine=engine)[0]["id"]
        == decision["id"]
    )
    print(
        json.dumps(
            {
                "image_ranks": ranks,
                "originals_verified": len(receipts),
                "owner_receipt": True,
            },
            indent=2,
        )
    )
