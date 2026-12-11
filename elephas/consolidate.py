"""CPU-only offline sleep-time consolidation for Elephas notebooks (0 VRAM).

Provides three deterministic, zero-external-dependency maintenance passes:
  1. Near-duplicate detection across active notes (normalized 3-gram Jaccard).
  2. Open contested-conflict inventory from the belief conflict graph.
  3. Compact (<220 token) Working Brief pre-compilation for fast L0 disclosure.

Default mode is dry_run=True. When dry_run=False, emits an auditable rollback manifest.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, int(cjk * 1.1 + (len(text) - cjk) / 3.8))


def _norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").casefold())


def _trigrams(s: str) -> set[str]:
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def consolidate(
    book,
    *,
    dry_run: bool = True,
    sim_threshold: float = 0.78,
    manifest_path: str | Path | None = None,
) -> dict:
    """Run offline consolidation over an Elephas Notebook without requiring a GPU."""
    t0 = time.perf_counter()
    active = book.search("", scope="all", history=False, limit=100)
    # Also include older pages if notebook > 100 active notes
    if len(active) == 100:
        offset = 100
        while True:
            page = book.search("", scope="all", history=False, limit=100, offset=offset)
            if not page:
                break
            active.extend(page)
            if len(page) < 100:
                break
            offset += 100

    # Pass 1: Near-duplicate clustering (only non-pinned reference notes or exact duplicate titles)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for item in active:
        buckets[item.get("role", "owner")].append(item)

    duplicate_clusters = []
    planned_merges = []
    for role, items in buckets.items():
        # Never auto-merge pinned owner decisions unless exact text duplicate
        sorted_items = sorted(items, key=lambda x: (x["at"], len(x["quote"])), reverse=True)
        canonicals: list[tuple[dict, str, set[str]]] = []
        for it in sorted_items:
            norm = _norm(it["quote"])
            if len(norm) < 12:
                continue
            grams = _trigrams(norm)
            matched = None
            for cand, c_norm, c_grams in canonicals:
                if it.get("pinned") and norm != c_norm:
                    continue
                if min(len(grams), len(c_grams)) / max(len(grams), len(c_grams), 1) < 0.5:
                    continue
                if norm == c_norm or _jaccard(grams, c_grams) >= sim_threshold:
                    matched = cand
                    break
            if matched is None:
                canonicals.append((it, norm, grams))
            else:
                planned_merges.append(
                    {
                        "duplicate_id": it["id"],
                        "canonical_id": matched["id"],
                        "role": role,
                        "duplicate_title": it["title"],
                        "canonical_title": matched["title"],
                    }
                )
                duplicate_clusters.append((matched["id"], it["id"]))

    # Pass 2: Open contested conflicts
    contested = book.list_conflicts(edge_type="contested_with")

    # Pass 3: Compact Working Briefs grouped by source/role prefix
    briefs = []
    pinned_owner = [x for x in active if x.get("role") == "owner" and x.get("pinned")]
    if pinned_owner:
        lines = [f"- {x['title']}: {x['quote'][:120]}" for x in pinned_owner[:6]]
        txt = "[Working Brief: pinned_owner]\n" + "\n".join(lines)
        briefs.append(
            {
                "topic": "pinned_owner",
                "brief_text": txt,
                "source_ids": [x["id"] for x in pinned_owner[:6]],
                "token_estimate": _estimate_tokens(txt),
            }
        )

    applied_merges = []
    if not dry_run:
        with book.connect(write=True) as db:
            now = time.time()
            for m in planned_merges:
                db.execute(
                    "UPDATE notes SET status='superseded' WHERE id=? AND status='current'",
                    (m["duplicate_id"],),
                )
                book._record_conflict_edge(
                    db,
                    m["duplicate_id"],
                    m["canonical_id"],
                    "merged_into",
                    "offline_near_duplicate_consolidation",
                    now,
                )
                applied_merges.append(m)
        if manifest_path:
            Path(manifest_path).write_text(
                json.dumps(
                    {"timestamp": time.time(), "merges": applied_merges, "briefs": briefs},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    return {
        "dry_run": dry_run,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "active_notes_scanned": len(active),
        "duplicate_candidates": len(planned_merges),
        "applied_merges": len(applied_merges),
        "contested_conflicts": len(contested),
        "working_briefs": briefs,
        "planned_merges": planned_merges[:20],
        "manifest_path": str(manifest_path) if manifest_path and not dry_run else None,
    }


def rollback_consolidation(book, manifest_path: str | Path) -> dict:
    """Restore notes superseded by a previous consolidate(dry_run=False) manifest."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    merges = data.get("merges") or []
    restored = 0
    with book.connect(write=True) as db:
        for m in merges:
            cur = db.execute(
                "UPDATE notes SET status='current' WHERE id=? AND status='superseded'",
                (m["duplicate_id"],),
            )
            restored += cur.rowcount
    return {"rolled_back": restored, "manifest_path": str(manifest_path)}
