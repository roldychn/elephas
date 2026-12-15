"""Optional Blackwell backend. SQLite remains the source of truth."""

import io
import os
import threading
from pathlib import Path

from .store import annotate, base_cautions

MODEL_KEY = "nvfp4:74be9a95780080480b909a4ee4a1d3a70a63d09f:elephas-v1"
DEFAULT_MIN_RERANK_LOGIT = -3.73
DEFAULT_MEDIUM_RERANK_LOGIT = -3.65
DEFAULT_HIGH_RERANK_LOGIT = -3.55
DEFAULT_BF16_MIN_RERANK_LOGIT = -3.68
DEFAULT_BF16_MEDIUM_RERANK_LOGIT = -3.60
DEFAULT_BF16_HIGH_RERANK_LOGIT = -3.50
DEFAULT_MIN_IMAGE_COSINE = 0.20
DEFAULT_HIGH_IMAGE_COSINE = 0.30


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a floating-point number") from exc


def calibrate_and_filter(
    ordered,
    *,
    cosine_by_id,
    logit_by_id,
    picture_query,
    min_rerank_logit=DEFAULT_MIN_RERANK_LOGIT,
    medium_rerank_logit=DEFAULT_MEDIUM_RERANK_LOGIT,
    high_rerank_logit=DEFAULT_HIGH_RERANK_LOGIT,
    min_image_cosine=DEFAULT_MIN_IMAGE_COSINE,
    high_image_cosine=DEFAULT_HIGH_IMAGE_COSINE,
    allow_low_confidence=False,
):
    """Attach relevance metadata and prune below-threshold noise unless overridden."""
    kept = []
    for raw_item in ordered:
        item = annotate(raw_item)
        uid = item["id"]
        cos = cosine_by_id.get(uid)
        cautions = base_cautions(item)
        if picture_query or item.get("image"):
            item["match_mode"] = "gpu_multimodal"
            if cos is not None:
                item["cosine"] = round(float(cos), 4)
            logit = logit_by_id.get(uid)
            if logit is not None:
                item["rerank_logit"] = round(float(logit), 4)
            visual_pass = cos is not None and cos >= min_image_cosine
            caption_pass = (
                not picture_query
                and logit is not None
                and logit >= min_rerank_logit
            )
            passed = visual_pass or caption_pass
            if cos is not None and cos >= high_image_cosine:
                item["relevance"] = "high"
            elif caption_pass and logit >= high_rerank_logit:
                item["relevance"] = "high"
            elif passed:
                item["relevance"] = "medium"
            else:
                item["relevance"] = "low"
        else:
            item["match_mode"] = "gpu_rerank"
            if cos is not None:
                item["cosine"] = round(float(cos), 4)
            logit = logit_by_id.get(uid)
            if logit is not None:
                item["rerank_logit"] = round(float(logit), 4)
                passed = logit >= min_rerank_logit
                if logit >= high_rerank_logit:
                    item["relevance"] = "high"
                elif logit >= medium_rerank_logit:
                    item["relevance"] = "medium"
                else:
                    item["relevance"] = "low"
            else:
                # Candidate was beyond the rerank pool; only surface when explicitly requested.
                passed = False
                item["relevance"] = "low"
        if not passed:
            if not allow_low_confidence:
                continue
            cautions.append("low_confidence_match")
        item["cautions"] = cautions
        kept.append(item)
    return kept


class Semantic:
    def __init__(self):
        import numpy as np
        import torch

        from .gpu.nemotron_reranker import BF16_REVISION as RERANK_BF16_REVISION
        from .gpu.nemotron_reranker import NVFP4_REVISION as RERANK_NVFP4_REVISION
        from .gpu.nemotron_reranker import SUPPORTED_REVISIONS as RERANK_REVISIONS
        from .gpu.nemotron_reranker import NemotronReranker
        from .gpu.nvfp4_embed import MODEL_ID, REVISION, Encoder
        from .gpu.nvfp4_ops import packer_name

        self.np = np
        embed_path = Path(os.environ.get("ELEPHAS_EMBED_DIR", "")).expanduser()
        if not embed_path.is_dir() or embed_path.name != REVISION:
            raise ValueError(
                f"Set ELEPHAS_EMBED_DIR to the official snapshot directory ending in {REVISION}"
            )
        rerank_path = Path(os.environ.get("ELEPHAS_RERANK_DIR", "")).expanduser()
        if not rerank_path.is_dir() or rerank_path.name not in RERANK_REVISIONS:
            raise ValueError(
                "Set ELEPHAS_RERANK_DIR to the official NVFP4 snapshot directory ending in "
                f"{RERANK_NVFP4_REVISION} (recommended) or BF16 {RERANK_BF16_REVISION}"
            )
        self.encoder = Encoder(embed_path)
        self.reranker = NemotronReranker(rerank_path)
        is_nvfp4 = self.reranker._quantized
        self.min_rerank_logit = _env_float(
            "ELEPHAS_RERANK_MIN_LOGIT",
            DEFAULT_MIN_RERANK_LOGIT if is_nvfp4 else DEFAULT_BF16_MIN_RERANK_LOGIT,
        )
        self.medium_rerank_logit = _env_float(
            "ELEPHAS_RERANK_MEDIUM_LOGIT",
            DEFAULT_MEDIUM_RERANK_LOGIT if is_nvfp4 else DEFAULT_BF16_MEDIUM_RERANK_LOGIT,
        )
        self.high_rerank_logit = _env_float(
            "ELEPHAS_RERANK_HIGH_LOGIT",
            DEFAULT_HIGH_RERANK_LOGIT if is_nvfp4 else DEFAULT_BF16_HIGH_RERANK_LOGIT,
        )
        self.min_image_cosine = _env_float(
            "ELEPHAS_IMAGE_MIN_COSINE", DEFAULT_MIN_IMAGE_COSINE
        )
        self.high_image_cosine = _env_float(
            "ELEPHAS_IMAGE_HIGH_COSINE", DEFAULT_HIGH_IMAGE_COSINE
        )
        self._runtime = {
            "device": torch.cuda.get_device_name(self.encoder.device),
            "encoder": MODEL_ID,
            "activation_packer": packer_name(),
            "reranker": self.reranker.model_id,
            "rerank_precision": self.reranker.precision,
            "rerank_device": self.reranker.device,
            "min_rerank_logit": self.min_rerank_logit,
            "min_image_cosine": self.min_image_cosine,
        }
        self.lock = threading.RLock()

    @property
    def runtime(self):
        return {
            **self._runtime,
            "text_graphs": {
                "embed": self.encoder.graphs.stats(),
                "rerank": self.reranker.graphs.stats(),
            },
        }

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

    def sync(self, book, batch_size=32):
        # A resume syncs before opening its read transaction. Writes made
        # here would be invisible to this reader until the next resume.
        if book.in_read_snapshot:
            return 0
        # Commit one batch at a time; batch text notes together for high Blackwell throughput.
        count = 0
        step = max(1, int(batch_size))
        with self.lock:
            while True:
                with book.connect() as db:
                    db.execute("BEGIN")
                    rows = db.execute(
                        "SELECT n.* FROM notes n LEFT JOIN vectors v ON v.note=n.id AND v.model=? WHERE v.note IS NULL LIMIT ?",
                        (MODEL_KEY, step),
                    ).fetchall()
                    if not rows:
                        return count
                    text_rows = [r for r in rows if not r["image"]]
                    img_rows = [r for r in rows if r["image"]]
                    encoded = []
                    if text_rows:
                        vecs = self.encoder.encode_texts(
                            [self.passage(r) for r in text_rows], role="document"
                        )
                        for r, vec in zip(text_rows, vecs, strict=True):
                            encoded.append((MODEL_KEY, vec.astype("<f4").tobytes(), r["id"]))
                    for r in img_rows:
                        encoded.append(
                            (MODEL_KEY, self.document(r, db).astype("<f4").tobytes(), r["id"])
                        )
                with book.connect(write=True) as db:
                    for key, value, uid in encoded:
                        count += db.execute(
                            "INSERT OR IGNORE INTO vectors(model,value,note) SELECT ?,?,id FROM notes WHERE id=?",
                            (key, value, uid),
                        ).rowcount

    def rank(
        self,
        db,
        select,
        where,
        args,
        lexical,
        query,
        picture,
        limit,
        *,
        allow_low_confidence=False,
    ):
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
            items = []
            vecs = []
            for row in db.execute(sql, [MODEL_KEY, *args]):
                # A concurrent insertion can arrive between indexing and the read snapshot.
                emb = (
                    self.np.frombuffer(row["value"], dtype="<f4")
                    if row["value"] is not None
                    else self.document(row, db)
                )
                item = dict(row)
                del item["value"]
                items.append(item)
                vecs.append(emb)
            if not items:
                return []
            sims = (self.np.vstack(vecs) @ vector).tolist()
            cosine_by_id = {
                item["id"]: float(sim) for item, sim in zip(items, sims, strict=True)
            }
            dense = sorted(
                zip(sims, items, strict=True),
                key=lambda entry: (-entry[0], entry[1]["id"]),
            )
            pool = {}
            for ranking in ([item for _, item in dense], lexical):
                for rank, item in enumerate(ranking):
                    score = pool.get(item["id"], (0, None))[0] + 1 / (60 + rank + 1)
                    pool[item["id"]] = (score, item)
            ordered = [
                i for _, i in sorted(pool.values(), key=lambda e: (-e[0], e[1]["id"]))
            ]
            rerank_pool = max(16, limit)
            candidates = ordered[:rerank_pool]
            logit_by_id = {}
            if picture is None:
                # Score all text slots (including a single candidate) so calibrated abstention applies.
                slots = [i for i, item in enumerate(candidates) if not item["image"]]
                if slots:
                    docs = [candidates[i] for i in slots]
                    scores = self.reranker.compute_score(
                        [(query, self.passage(r)) for r in docs], normalize=False
                    )
                    for doc, score in zip(docs, scores, strict=True):
                        logit_by_id[doc["id"]] = float(score)
                    for slot, (_, doc) in zip(
                        slots,
                        sorted(zip(scores, docs, strict=True), key=lambda p: -p[0]),
                        strict=True,
                    ):
                        candidates[slot] = doc
                # Also cross-check caption matches on image rows when visual cosine is below threshold.
                lexical_ids = {item["id"] for item in lexical}
                caption_checks = [
                    item
                    for item in candidates
                    if item["image"]
                    and item["id"] in lexical_ids
                    and cosine_by_id.get(item["id"], 0.0) < self.min_image_cosine
                ]
                if caption_checks:
                    cap_scores = self.reranker.compute_score(
                        [(query, self.passage(r)) for r in caption_checks],
                        normalize=False,
                    )
                    for doc, score in zip(caption_checks, cap_scores, strict=True):
                        logit_by_id[doc["id"]] = float(score)
            filtered = calibrate_and_filter(
                candidates,
                cosine_by_id=cosine_by_id,
                logit_by_id=logit_by_id,
                picture_query=picture is not None,
                min_rerank_logit=self.min_rerank_logit,
                medium_rerank_logit=self.medium_rerank_logit,
                high_rerank_logit=self.high_rerank_logit,
                min_image_cosine=self.min_image_cosine,
                high_image_cosine=self.high_image_cosine,
                allow_low_confidence=allow_low_confidence,
            )
            return filtered[:limit]

    def rank_facets(
        self,
        book,
        facets,
        *,
        scope="owner",
        as_of=None,
        per_facet_limit=6,
        allow_low_confidence=False,
    ):
        """Batch-encode all sub-facets and scan SQLite vectors once for fast multi-facet recall."""
        if not facets:
            return {}
        from .store import _QUERY_STOPWORDS, tokens

        where, args = book.filter(scope, False, as_of)
        self.sync(book)
        with self.lock, book.read_snapshot() as db:
            sql = (
                book.select_at(as_of).replace("n.*,", "v.value,n.*,")
                + " LEFT JOIN vectors v ON v.note=n.id AND v.model=? WHERE "
                + where
            )
            items = []
            vecs = []
            for row in db.execute(sql, [MODEL_KEY, *args]):
                emb = (
                    self.np.frombuffer(row["value"], dtype="<f4")
                    if row["value"] is not None
                    else self.document(row, db)
                )
                item = dict(row)
                del item["value"]
                items.append(item)
                vecs.append(emb)
            if not items:
                return {f: [] for f in facets}
            doc_matrix = self.np.vstack(vecs)
            q_matrix = self.np.vstack(self.encoder.encode_texts(facets, role="query"))
            sim_matrix = doc_matrix @ q_matrix.T  # shape: (n_docs, n_facets)

            # Collect lexical hits per facet and build candidate pools
            facet_candidates = []
            facet_cosines = []
            facet_lexical_ids = []
            rerank_pairs = []
            rerank_index = []  # (facet_idx, uid)
            pool_size = max(16, per_facet_limit)

            for f_idx, facet in enumerate(facets):
                sims = sim_matrix[:, f_idx].tolist()
                cos_by_id = {
                    item["id"]: float(sim) for item, sim in zip(items, sims, strict=True)
                }
                raw_terms = list(dict.fromkeys(tokens(facet)))
                ft = [t for t in raw_terms if t not in _QUERY_STOPWORDS]
                terms = (ft or raw_terms)[:96]
                lexical = []
                if terms:
                    lex_sql = (
                        book.select_at(as_of)
                        + book.lex_join(as_of)
                        + where
                        + " ORDER BY bm25(lex,4,3,1,0.5),n.at DESC,n.id"
                    )
                    lexical = [
                        annotate(r)
                        for r in db.execute(
                            lex_sql, [" OR ".join('"' + t + '"' for t in terms), *args]
                        )
                    ]
                dense = sorted(
                    zip(sims, items, strict=True),
                    key=lambda entry: (-entry[0], entry[1]["id"]),
                )
                pool = {}
                for ranking in ([item for _, item in dense], lexical):
                    for rnk, item in enumerate(ranking):
                        sc = pool.get(item["id"], (0, None))[0] + 1 / (60 + rnk + 1)
                        pool[item["id"]] = (sc, item)
                ordered = [
                    i
                    for _, i in sorted(pool.values(), key=lambda e: (-e[0], e[1]["id"]))
                ][:pool_size]
                lex_ids = {item["id"] for item in lexical}
                facet_candidates.append(ordered)
                facet_cosines.append(cos_by_id)
                facet_lexical_ids.append(lex_ids)
                for item in ordered:
                    if not item["image"] or (
                        item["id"] in lex_ids
                        and cos_by_id.get(item["id"], 0.0) < self.min_image_cosine
                    ):
                        rerank_pairs.append((facet, self.passage(item)))
                        rerank_index.append((f_idx, item["id"]))

            # Single batched reranker call across all facets (uses length_groups + cache!)
            logits_per_facet = [{} for _ in facets]
            if rerank_pairs:
                all_logits = self.reranker.compute_score(rerank_pairs, normalize=False)
                for (f_idx, uid), score in zip(rerank_index, all_logits, strict=True):
                    logits_per_facet[f_idx][uid] = float(score)

            results = {}
            for f_idx, facet in enumerate(facets):
                cands = list(facet_candidates[f_idx])
                lmap = logits_per_facet[f_idx]
                slots = [i for i, item in enumerate(cands) if not item["image"]]
                if slots:
                    docs = [cands[i] for i in slots]
                    for slot, doc in zip(
                        slots,
                        sorted(docs, key=lambda d: -lmap.get(d["id"], -999.0)),
                        strict=True,
                    ):
                        cands[slot] = doc
                filtered = calibrate_and_filter(
                    cands,
                    cosine_by_id=facet_cosines[f_idx],
                    logit_by_id=lmap,
                    picture_query=False,
                    min_rerank_logit=self.min_rerank_logit,
                    medium_rerank_logit=self.medium_rerank_logit,
                    high_rerank_logit=self.high_rerank_logit,
                    min_image_cosine=self.min_image_cosine,
                    high_image_cosine=self.high_image_cosine,
                    allow_low_confidence=allow_low_confidence,
                )
                results[facet] = filtered[:per_facet_limit]
            return results
