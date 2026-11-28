"""Optional Blackwell backend. SQLite remains the source of truth."""

import io
import os
import threading
from pathlib import Path

MODEL_KEY = "nvfp4:74be9a95780080480b909a4ee4a1d3a70a63d09f:fieldnote-v1"


class Semantic:
    def __init__(self):
        import numpy as np
        import torch

        from .gpu.nemotron_reranker import MODEL_ID as RERANK_MODEL
        from .gpu.nemotron_reranker import REVISION as RERANK_REVISION
        from .gpu.nemotron_reranker import NemotronReranker
        from .gpu.nvfp4_embed import MODEL_ID, REVISION, Encoder
        from .gpu.nvfp4_ops import packer_name

        self.np = np
        paths = []
        for name, revision in (
            ("FIELDNOTE_EMBED_DIR", REVISION),
            ("FIELDNOTE_RERANK_DIR", RERANK_REVISION),
        ):
            path = Path(os.environ.get(name, "")).expanduser()
            if not path.is_dir() or path.name != revision:
                raise ValueError(
                    f"Set {name} to the official snapshot directory ending in {revision}"
                )
            paths.append(path)
        self.encoder = Encoder(paths[0])
        self.reranker = NemotronReranker(paths[1])
        self.runtime = {
            "device": torch.cuda.get_device_name(self.encoder.device),
            "encoder": MODEL_ID,
            "activation_packer": packer_name(),
            "reranker": RERANK_MODEL,
            "rerank_device": self.reranker.device,
        }
        self.lock = threading.RLock()

    @staticmethod
    def passage(row):
        return row["title"] + "\n" + row["quote"] + "\n" + row["context"]

    def document(self, row, db):
        from PIL import Image

        if row["image"]:
            blob = db.execute(
                "SELECT bytes FROM assets WHERE hash=?", (row["image"],)
            ).fetchone()[0]
            with Image.open(io.BytesIO(blob)) as image:
                return self.encoder.encode_image(image, role="document")
        return self.encoder.encode_texts([self.passage(row)], role="document")[0]

    def sync(self, book):
        # Commit one batch at a time. A failed inference leaves each missing row eligible for retry.
        count = 0
        with self.lock:
            while True:
                with book.connect() as db:
                    db.execute("BEGIN")
                    rows = db.execute(
                        "SELECT n.* FROM notes n LEFT JOIN vectors v ON v.note=n.id AND v.model=? WHERE v.note IS NULL LIMIT 8",
                        (MODEL_KEY,),
                    ).fetchall()
                    if not rows:
                        return count
                    encoded = [
                        (
                            MODEL_KEY,
                            self.document(r, db).astype("<f4").tobytes(),
                            r["id"],
                        )
                        for r in rows
                    ]
                with book.connect(write=True) as db:
                    for key, value, uid in encoded:
                        count += db.execute(
                            "INSERT OR IGNORE INTO vectors(model,value,note) SELECT ?,?,id FROM notes WHERE id=?",
                            (key, value, uid),
                        ).rowcount

    def rank(self, db, select, where, args, lexical, query, picture, limit):
        from PIL import Image

        with self.lock:
            if picture is not None:
                with Image.open(io.BytesIO(picture)) as im:
                    vector = self.encoder.encode_image(im, role="query")
            else:
                vector = self.encoder.encode_texts([query], role="query")[0]
            sql = (
                select.replace("n.*,", "v.value,n.*,")
                + " LEFT JOIN vectors v ON v.note=n.id AND v.model=? WHERE "
                + where
            )
            dense = []
            for row in db.execute(sql, [MODEL_KEY, *args]):
                # A concurrent insertion can arrive between indexing and the read snapshot.
                emb = (
                    self.np.frombuffer(row["value"], dtype="<f4")
                    if row["value"] is not None
                    else self.document(row, db)
                )
                item = dict(row)
                del item["value"]
                dense.append((float(self.np.dot(vector, emb)), item))
            dense.sort(key=lambda entry: (-entry[0], entry[1]["id"]))
            pool = {}
            for ranking in ([item for _, item in dense], lexical):
                for rank, item in enumerate(ranking):
                    score = pool.get(item["id"], (0, None))[0] + 1 / (60 + rank + 1)
                    pool[item["id"]] = (score, item)
            ordered = [
                i for _, i in sorted(pool.values(), key=lambda e: (-e[0], e[1]["id"]))
            ]
            if picture is None:
                # The text cross-encoder only reorders text slots; pixels keep their multimodal rank.
                slots = [i for i, item in enumerate(ordered[:16]) if not item["image"]]
                if len(slots) > 1:
                    docs = [ordered[i] for i in slots]
                    scores = self.reranker.compute_score(
                        [(query, self.passage(r)) for r in docs], normalize=False
                    )
                    for slot, (_, doc) in zip(
                        slots, sorted(zip(scores, docs), key=lambda p: -p[0])
                    ):
                        ordered[slot] = doc
            return ordered[:limit]
