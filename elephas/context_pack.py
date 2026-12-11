"""Long-context working-set and anti-compaction engine for local and frontier agents.

Addresses four failure modes across both small constrained-context models and 100k–1M-context agents:
1. Multi-facet query decomposition with batched GPU retrieval: splits compound questions into
   sub-facets so single-vector search does not miss constraints, while preserving OOD abstention.
2. Explicit revision diffs: surfaces what was superseded alongside each current verbatim quote so
   stale drafts inside a long transcript cannot override newer owner decisions.
3. Standing pinned constraints & strict token budget: preserves exact verbatim clauses inside an
   explicit token ceiling without lossy prose summarization.
4. Pre-compaction checkpoints & post-compaction summary auditing: detects dropped rules and
   regressions to superseded values in a host's compaction summary, using both domain-agnostic
   structural markers and (when available) the Nemotron cross-encoder reranker.
"""

import re

from .store import _QUERY_STOPWORDS, base_cautions, tokens

_FACET_SPLIT_RE = re.compile(
    r"(?:\n+|;\s*|；\s*|\(\d+\)\s*|\d+[.)、]\s*|,\s+(?:and\s+)?|\s+and\s+|\s+as well as\s+|，|、|以及|并且|还有|和(?=[^，。；]{2,}))",
    re.I,
)
_LEADIN_RE = re.compile(
    r"^(?:before we|please|list all|summarize|check|tell me|what about|can we|should we|请|帮我|列出|总结|检查)\b",
    re.I,
)
_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
# Purely structural, domain-agnostic high-signal tokens: CLI flags, times/versions/numbers,
# uppercase/alphanumeric codes (e.g. A5, HTTP, TLS, 03:00, 3.11), and hyphenated identifiers.
_STRUCTURAL_MARKER_RE = re.compile(
    r"(?:--[a-z][a-z0-9-]{1,}|\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)+\b|\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+\b|\b[A-Z][A-Z0-9_-]{1,}\b|\b[A-Za-z]+\d+[A-Za-z0-9]*\b|\b\d+\b)"
)


def estimate_tokens(text):
    """Conservative bilingual token estimator with zero external dependencies."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    non_cjk = len(text) - cjk
    return max(1, int(cjk * 1.15 + non_cjk / 3.6))


def split_facets(query, max_facets=6):
    """Extract sub-facets from a compound query while always retaining the full query."""
    clean = " ".join(query.split()).strip()
    if not clean:
        return []
    facets = [clean]
    seen = {clean.casefold()}
    for part in _FACET_SPLIT_RE.split(clean):
        cleaned = _LEADIN_RE.sub("", part.strip(" ?？。.!！:：-—")).strip(" ,，:：?？")
        if len(cleaned) < 4:
            continue
        toks = [t for t in tokens(cleaned) if t not in _QUERY_STOPWORDS]
        if len(toks) < 2 and len(_CJK_RE.findall(cleaned)) < 3:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            facets.append(cleaned)
        if len(facets) >= max_facets:
            break
    return facets


def _score_key(item):
    logit = item.get("rerank_logit")
    cos = item.get("cosine")
    rrf = item.get("_lexical_rrf", 0.0)
    return (
        1 if logit is not None else 0,
        logit if logit is not None else -999.0,
        cos if cos is not None else 0.0,
        rrf,
        item.get("at", 0.0),
    )


def _structural_markers(text):
    """Extract domain-agnostic structural literals (numbers, times, flags, codes)."""
    seen = set()
    out = []
    for m in _STRUCTURAL_MARKER_RE.finditer(text):
        tok = m.group(0)
        key = tok.casefold()
        if key not in seen:
            seen.add(key)
            out.append(tok)
    return out


def _content_terms(text):
    """Extract deduplicated non-stopword lexical tokens from a quote."""
    out = []
    seen = set()
    for t in tokens(text):
        if t in _QUERY_STOPWORDS or len(t) < 2:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _marker_present(marker, summary_lower):
    low = marker.casefold()
    if low.isdigit() or re.fullmatch(r"[a-z]\d", low):
        return bool(
            re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", summary_lower)
        )
    return low in summary_lower


def _format_entry(label, item, repair_tag=None):
    parts = [f"status={item['status']}", f"recorded_at={item['recorded_at']}"]
    if item.get("relevance"):
        parts.append(f"relevance={item['relevance']}")
    if item.get("cautions"):
        parts.append("cautions=" + ",".join(item["cautions"]))
    parts.append(f"source={item['source']}")
    prefix = f" {repair_tag}" if repair_tag else ""
    lines = [
        f"[{label}]{prefix} {item['title']} | " + " | ".join(parts),
        f"    CURRENT QUOTE: {item['quote']}",
    ]
    if item.get("superseded_quotes"):
        old = item["superseded_quotes"][-1]
        lines.append(
            f"    SUPERSEDED (do NOT use; {old['recorded_at']}): {old['quote']}"
        )
    return "\n".join(lines)


def _format_working_set(evidence, pinned_only, abstained, facets, repair_tags=None):
    repair_tags = repair_tags or {}
    if abstained and not pinned_only:
        return (
            "MEMORY STATUS: ABSTAINED (no reliable matching memory found). "
            "Tell the user this topic is not recorded; do not guess."
        )
    lines = []
    if abstained:
        lines.append(
            "MEMORY STATUS: ABSTAINED on query-specific recall (no matching memory cleared the "
            "relevance threshold). If the question asks about a topic not covered below, state it "
            "is not recorded; do NOT answer an unrelated question from standing constraints."
        )
    else:
        lines.append(
            f"VERIFIED WORKING SET ({len(evidence)} current item(s) across {len(facets)} facet(s)):"
        )
        for idx, item in enumerate(evidence, 1):
            lines.append(_format_entry(str(idx), item, repair_tags.get(item["id"])))
    if pinned_only:
        lines.append("\nSTANDING PINNED CONSTRAINTS (always active):")
        for idx, item in enumerate(pinned_only, 1):
            lines.append(_format_entry(f"P{idx}", item, repair_tags.get(item["id"])))
    return "\n".join(lines)


def build_context_pack(
    book,
    query,
    *,
    scope="owner",
    as_of=None,
    engine=None,
    token_budget=1200,
    max_items=8,
    include_pinned=True,
    include_revision_diffs=True,
    allow_low_confidence=False,
    view="full",
):
    """Assemble a token-budgeted, revision-resolved working set for long-context tasks."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide a non-empty query for context_pack")
    if not 128 <= token_budget <= 16000:
        raise ValueError("token_budget must be between 128 and 16000")
    if not 1 <= max_items <= 30:
        raise ValueError("max_items must be between 1 and 30")

    facets = split_facets(query)
    merged = {}
    matched_facets = {}
    per_facet_limit = max(4, min(max_items, 8))

    if engine is not None and hasattr(engine, "rank_facets"):
        facet_results = engine.rank_facets(
            book,
            facets,
            scope=scope,
            as_of=as_of,
            per_facet_limit=per_facet_limit,
            allow_low_confidence=allow_low_confidence,
        )
        iter_results = ((f, facet_results.get(f, [])) for f in facets)
    else:
        iter_results = (
            (
                f,
                book.search(
                    f,
                    scope=scope,
                    as_of=as_of,
                    limit=per_facet_limit,
                    engine=engine,
                    allow_low_confidence=allow_low_confidence,
                ),
            )
            for f in facets
        )

    rrf_scores = {}
    for facet_idx, (facet, hits) in enumerate(iter_results):
        facet_weight = 1.5 if facet_idx == 0 else 1.0
        for rank_idx, item in enumerate(hits):
            uid = item["id"]
            matched_facets.setdefault(uid, []).append(facet)
            rrf_scores[uid] = rrf_scores.get(uid, 0.0) + facet_weight / (10.0 + rank_idx)
            prev = merged.get(uid)
            if prev is None or _score_key(item) > _score_key(prev):
                merged[uid] = dict(item)

    for uid, item in merged.items():
        if item.get("rerank_logit") is None and item.get("cosine") is None:
            item["_lexical_rrf"] = rrf_scores.get(uid, 0.0)

    ranked = sorted(merged.values(), key=_score_key, reverse=True)

    def attach_diff(item):
        entry = dict(item)
        entry.pop("_lexical_rrf", None)
        entry["matched_facets"] = matched_facets.get(item["id"], [])
        if include_revision_diffs and (item.get("parent") or item.get("reverted_child") or item.get("conflict_status") == "reverted_active"):
            chain = book.history(item["id"])
            prior = [
                {
                    "id": r["id"],
                    "recorded_at": r["recorded_at"],
                    "quote": r["quote"],
                    "source": r["source"],
                    "status": r.get("status", "superseded"),
                }
                for r in chain
                if r["id"] != item["id"] and (r["at"] < item["at"] or r.get("status") == "reverted")
            ]
            if prior:
                entry["superseded_quotes"] = prior
        return entry

    evidence = []
    used_tokens = 48
    for item in ranked[:max_items]:
        enriched = attach_diff(item)
        cost = estimate_tokens(_format_entry("1", enriched)) + 4
        if evidence and used_tokens + cost > token_budget:
            continue
        evidence.append(enriched)
        used_tokens += cost

    pinned_only = []
    evidence_ids = {item["id"] for item in evidence}
    if include_pinned:
        for row in book.pinned_current(scope=scope, as_of=as_of, limit=max_items):
            if row["id"] in evidence_ids:
                continue
            row["match_mode"] = "pinned"
            row["relevance"] = "standing"
            row["cautions"] = base_cautions(row)
            enriched = attach_diff(row)
            cost = estimate_tokens(_format_entry("P1", enriched)) + 4
            if used_tokens + cost > token_budget:
                break
            pinned_only.append(enriched)
            used_tokens += cost

    abstained = len(evidence) == 0
    if not abstained:
        rels = {item.get("relevance") for item in evidence}
        confidence = (
            "high"
            if "high" in rels
            else ("medium" if ("medium" in rels or "lexical" in rels) else "low")
        )
    else:
        confidence = "none"

    if view == "compact":
        for item in evidence + pinned_only:
            full_q = item.get("quote", "")
            item["full_chars"] = len(full_q)
            item["evidence_handle"] = f"ev://{item['id']}"
            if len(full_q) > 160:
                item["quote"] = full_q[:157].rstrip() + "..."
    rendered = _format_working_set(evidence, pinned_only, abstained, facets)
    out = {
        "query": query,
        "facets": facets,
        "scope": scope,
        "abstained": abstained,
        "confidence": confidence,
        "token_budget": token_budget,
        "estimated_tokens": estimate_tokens(rendered),
        "evidence": evidence,
        "pinned_constraints": pinned_only,
        "superseded_conflicts_resolved": sum(
            1 for item in evidence + pinned_only if item.get("superseded_quotes")
        ),
        "working_set": rendered,
    }
    if view == "compact":
        out["disclosure_level"] = "L0_compact"
        out["drilldown_hint"] = "Call fetch_evidence([ev://...]) to inspect verbatim notes and history."
    return out


def audit_summary(
    book,
    summary_text,
    *,
    items=None,
    scope="owner",
    as_of=None,
    engine=None,
):
    """Audit a post-compaction summary against active owner decisions and revision chains.

    Uses purely domain-agnostic structural markers (numbers, times, flags, codes) plus optional
    Nemotron cross-encoder semantic support when a GPU engine is active, flagging:
    - regressed_to_superseded: summary mentions a superseded literal while dropping the current one.
    - missing_constraints: summary dropped key literals or failed semantic coverage for an active rule.
    """
    summary = (summary_text or "").strip()
    summary_lower = summary.casefold()
    if items is None:
        items = book.search("", scope=scope, as_of=as_of, limit=50)

    # Optional semantic support check via Nemotron reranker (handles bilingual paraphrases cleanly)
    sem_logits = {}
    if engine is not None and summary and items and hasattr(engine, "reranker"):
        pairs = [(item["quote"], summary) for item in items]
        scores = engine.reranker.compute_score(pairs, normalize=False)
        for item, score in zip(items, scores, strict=True):
            sem_logits[item["id"]] = float(score)
    sem_min = getattr(engine, "min_rerank_logit", -3.68) if engine is not None else None

    regressed = []
    missing = []
    preserved = []

    for item in items:
        struct = _structural_markers(item["quote"])
        terms = _content_terms(item["quote"])
        if not struct and not terms:
            continue
        struct_miss = [m for m in struct if not _marker_present(m, summary_lower)]
        struct_ratio = (len(struct) - len(struct_miss)) / len(struct) if struct else 1.0
        term_hits = sum(1 for t in terms if _marker_present(t, summary_lower))
        term_ratio = term_hits / len(terms) if terms else 1.0

        # Check superseded revisions for stale literal regression
        stale_hits = []
        superseded = item.get("superseded_quotes")
        if superseded is None and (item.get("parent") or item.get("reverted_child") or item.get("conflict_status") == "reverted_active"):
            chain = book.history(item["id"])
            superseded = [
                {
                    "id": r["id"],
                    "recorded_at": r["recorded_at"],
                    "quote": r["quote"],
                    "source": r["source"],
                    "status": r.get("status", "superseded"),
                }
                for r in chain
                if r["id"] != item["id"] and (r["at"] < item["at"] or r.get("status") == "reverted")
            ]
        cur_struct_set = {m.casefold() for m in struct}
        for old in superseded or []:
            for m in _structural_markers(old["quote"]):
                if m.casefold() not in cur_struct_set and _marker_present(m, summary_lower):
                    stale_hits.append(m)

        sem_score = sem_logits.get(item["id"])
        sem_ok = sem_score is not None and sem_min is not None and sem_score >= sem_min

        if stale_hits and ((struct and struct_ratio < 0.5) or (not struct and term_ratio < 0.5)):
            regressed.append(
                {
                    "id": item["id"],
                    "title": item["title"],
                    "recorded_at": item["recorded_at"],
                    "stale_markers_in_summary": sorted(set(stale_hits)),
                    "current_quote": item["quote"],
                    "source": item["source"],
                }
            )
        elif (struct and struct_ratio < 0.5) or (not sem_ok and term_ratio < 0.35):
            missing.append(
                {
                    "id": item["id"],
                    "title": item["title"],
                    "recorded_at": item["recorded_at"],
                    "pinned": bool(item.get("pinned", False)),
                    "missing_markers": struct_miss[:5] if struct_miss else terms[:4],
                    "current_quote": item["quote"],
                    "source": item["source"],
                }
            )
        else:
            preserved.append({"id": item["id"], "title": item["title"]})

    return {
        "checked_items": len(items),
        "semantic_verifier": bool(sem_logits),
        "regressed_to_superseded": regressed,
        "missing_constraints": missing,
        "preserved_count": len(preserved),
        "drift_detected": bool(regressed or missing),
    }


def build_resume_pack(
    book,
    task,
    *,
    topic=None,
    summary=None,
    scope="owner",
    as_of=None,
    engine=None,
    token_budget=1500,
    max_items=8,
    include_pinned=True,
    include_images=True,
    allow_low_confidence=False,
):
    """Re-hydrate an agent after context compaction or across sessions without duplicating quotes."""
    pack = build_context_pack(
        book,
        task,
        scope=scope,
        as_of=as_of,
        engine=engine,
        token_budget=token_budget,
        max_items=max_items,
        include_pinned=include_pinned,
        allow_low_confidence=allow_low_confidence,
    )
    ckpt = (
        book.latest_checkpoint(topic=topic)
        if (topic or book.list_checkpoints(limit=1))
        else None
    )

    audit = None
    repair_tags = {}
    if summary and summary.strip():
        check_items = pack["evidence"] + pack["pinned_constraints"]
        if not check_items:
            check_items = book.pinned_current(scope=scope, as_of=as_of, limit=max_items)
        audit = audit_summary(
            book,
            summary,
            items=check_items,
            scope=scope,
            as_of=as_of,
            engine=engine,
        )
        for r in audit["regressed_to_superseded"]:
            stale = ",".join(r["stale_markers_in_summary"])
            repair_tags[r["id"]] = f"[REGRESSION IN SUMMARY: stale {stale}]"
        for m in audit["missing_constraints"]:
            repair_tags[m["id"]] = "[DROPPED BY COMPACTION]"

    image_refs = []
    if include_images:
        img_hits = book.search(
            task,
            scope="images",
            as_of=as_of,
            limit=3,
            engine=engine,
            allow_low_confidence=False,
        )
        for img in img_hits:
            image_refs.append(
                {
                    "id": img["id"],
                    "title": img["title"],
                    "quote": img["quote"],
                    "recorded_at": img["recorded_at"],
                    "relevance": img.get("relevance"),
                }
            )

    sections = []
    if ckpt is not None:
        lines = [
            f"CHECKPOINT ({ckpt['topic']} · {ckpt['recorded_at']}):",
            f"  Goal: {ckpt['goal']}",
        ]
        if ckpt["next_step"]:
            lines.append(f"  Next step: {ckpt['next_step']}")
        if ckpt["rejected"]:
            lines.append(
                "  Rejected dead-ends (do NOT repeat): " + "; ".join(ckpt["rejected"])
            )
        if ckpt["open_questions"]:
            lines.append("  Open questions: " + "; ".join(ckpt["open_questions"]))
        sections.append("\n".join(lines))

    # Inline compaction drift tags directly onto the single deduplicated working set!
    working_set = _format_working_set(
        pack["evidence"],
        pack["pinned_constraints"],
        pack["abstained"],
        pack["facets"],
        repair_tags=repair_tags,
    )
    if audit is not None and audit["drift_detected"]:
        sections.append(
            f"COMPACTION AUDIT: detected {len(audit['regressed_to_superseded'])} regression(s) "
            f"and {len(audit['missing_constraints'])} dropped constraint(s) — repaired inline below."
        )
    sections.append(working_set)

    if image_refs:
        lines = [
            "MATCHING IMAGE RECEIPTS (call original_image(receipt) if visual inspection is needed):"
        ]
        for img in image_refs:
            lines.append(
                f"  - {img['id']} | {img['title']} ({img['recorded_at']}): {img['quote']}"
            )
        sections.append("\n".join(lines))

    brief = "\n\n".join(sections)
    return {
        "task": task,
        "abstained": pack["abstained"],
        "confidence": pack["confidence"],
        "checkpoint": ckpt,
        "summary_audit": audit,
        "context_pack": pack,
        "image_receipts": image_refs,
        "estimated_tokens": estimate_tokens(brief),
        "resume_brief": brief,
    }



def fold_observations(
    book,
    messages,
    *,
    scope="owner",
    keep_recent_turns=4,
    threshold_chars=800,
    session_id="session",
    extra_pinned=None,
):
    """Apply Observation Masking + Compaction-Proof Pinned Prefix over a message list (CPU-only)."""
    pins = [row["quote"] for row in book.pinned_current(scope=scope, limit=20)]
    for p in extra_pinned or []:
        if p not in pins:
            pins.append(p)

    sys_parts = [
        "Follow all Pinned Hard Constraints verbatim; they override folded or summarized history."
    ]
    if pins:
        sys_parts.append(
            "## Pinned Hard Constraints\n" + "\n".join(f"- [PIN #{i}] {p}" for i, p in enumerate(pins, 1))
        )
    folded = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    non_sys = [m for m in messages if m.get("role") != "system"]
    cutoff = max(0, len(non_sys) - max(0, int(keep_recent_turns)))
    spilled = []

    for idx, msg in enumerate(non_sys):
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))
        is_old = idx < cutoff
        is_obs = role == "tool" or bool(msg.get("is_observation"))
        if is_old and is_obs and len(content) > threshold_chars:
            res = book.spill_observation(
                content,
                tool_name=str(msg.get("tool_name") or role),
                session_id=session_id,
                threshold_chars=threshold_chars,
                metadata=msg.get("metadata") or {},
            )
            if res.get("spilled"):
                spilled.append(res["handle"])
                folded.append({"role": "user" if role == "tool" else role, "content": res["stub"]})
                continue
        folded.append({"role": "user" if role == "tool" else role, "content": content})

    before_toks = estimate_tokens("".join(str(m.get("content", "")) for m in messages))
    after_toks = estimate_tokens("".join(str(m.get("content", "")) for m in folded))
    return folded, {
        "spilled_count": len(spilled),
        "spilled_handles": spilled,
        "tokens_before_est": before_toks,
        "tokens_after_est": after_toks,
        "token_savings_pct": round((1.0 - after_toks / max(1, before_toks)) * 100.0, 1),
    }
