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
import time

from .qualifiers import analyze_qualifiers, clause_index
from .scope_checks import changed_scope
from .store import _QUERY_STOPWORDS, base_cautions, iso, tokens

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
_NUMBER = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:[.:-]\d+)*(?![A-Za-z0-9])")
_STRUCTURAL_MARKER_RE = re.compile(
    r"(?:--[a-z][a-z0-9-]{1,}|" + _NUMBER.pattern +
    r"|\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+\b|\b[A-Z][A-Z0-9_-]{1,}\b|\b[A-Za-z]+\d+[A-Za-z0-9]*\b)"
)


def estimate_tokens(text):
    """Approximate bilingual token estimator with zero external dependencies."""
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


def _marker_present(marker, summary_lower, numbers):
    low = marker.casefold()
    if _NUMBER.fullmatch(low):
        # Do not match 14 inside 14.5, -14, 03:14, a date, or a numeric range.
        return low in numbers
    if re.fullmatch(r"[a-z0-9_.:-]+", low):
        return bool(
            re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", summary_lower)
        )
    return low in summary_lower


def _format_entry(label, item, repair_tag=None, *, brief=False):
    parts = [f"status={item['status']}", f"recorded_at={item['recorded_at']}"]
    if item.get("relevance"):
        parts.append(f"relevance={item['relevance']}")
    if item.get("cautions"):
        parts.append("cautions=" + ",".join(item["cautions"]))
    if brief:
        parts = [item["source"]]
        if item.get("cautions"):
            parts.extend(item["cautions"])
    else:
        parts.append(f"source={item['source']}")
    prefix = f" {repair_tag}" if repair_tag else ""
    if item.get("pinned"):
        prefix += " [PINNED]"
    if item.get("conflict_status") == "contested":
        prefix += " [CONFLICT: ask before acting]"
    if item.get("evidence_handle"):
        prefix += " " + item["evidence_handle"]
    lines = [
        f"[{label}]{prefix} {item['title']} | " + " | ".join(parts),
        f"    CURRENT QUOTE: {item['quote']}",
    ]
    if not brief and item.get("superseded_quotes"):
        old = item["superseded_quotes"][-1]
        lines.append(
            f"    SUPERSEDED (do NOT use; {old['recorded_at']}): {old['quote']}"
        )
    return "\n".join(lines)


def _format_working_set(evidence, pinned_only, abstained, facets, repair_tags=None, *, brief=False):
    repair_tags = repair_tags or {}
    if abstained and not pinned_only:
        return (
            "MEMORY STATUS: ABSTAINED. No query evidence in this brief. Do not guess."
        )
    lines = []
    if abstained:
        lines.append(
            "MEMORY STATUS: ABSTAINED on query. Use pins only if relevant."
        )
    else:
        lines.append(
            f"WORKING SET ({len(evidence)} current item(s) across {len(facets)} facet(s)):"
        )
        for idx, item in enumerate(evidence, 1):
            lines.append(_format_entry(str(idx), item, repair_tags.get(item["id"]), brief=brief))
    if pinned_only:
        lines.append("\nSTANDING PINNED CONSTRAINTS:")
        for idx, item in enumerate(pinned_only, 1):
            lines.append(_format_entry(f"P{idx}", item, repair_tags.get(item["id"]), brief=brief))
    return "\n".join(lines)


def _validate_pack_request(query, token_budget, max_items):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide a non-empty query for context_pack")
    if not 128 <= token_budget <= 16000:
        raise ValueError("token_budget must be between 128 and 16000")
    if not 1 <= max_items <= 30:
        raise ValueError("max_items must be between 1 and 30")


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
    _validate_pack_request(query, token_budget, max_items)

    if view not in {"full", "compact"}:
        raise ValueError("view must be full or compact")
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
        if view == "full" and include_revision_diffs and (item.get("parent") or item.get("reverted_child") or item.get("conflict_status") == "reverted_active"):
            chain = book.history(item["id"], as_of=as_of)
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

    # Reserve space for standing rules first, even if they also matched
    # the query. Measure the actual rendered string, including headings.
    evidence, pinned_only, deferred = [], [], []
    pins = book.pinned_current(scope=scope, as_of=as_of, limit=max_items + 1) if include_pinned else []
    pin_ids = {row["id"] for row in pins[:max_items]}
    candidates = [merged.get(row["id"], row) for row in pins[:max_items]]
    candidates.extend(item for item in ranked if item["id"] not in pin_ids)
    diffs = []

    def fits():
        text = _format_working_set(evidence, pinned_only, not evidence, facets)
        return estimate_tokens(text) <= token_budget

    for item in candidates:
        matched = item["id"] in merged
        if matched and len(evidence) >= max_items:
            break
        entry = attach_diff(item)
        if not matched:
            entry.update(match_mode="pinned", relevance="standing", cautions=base_cautions(item))
        if view == "compact":
            entry.pop("context", None)
            entry["full_chars"] = len(entry["quote"])
            entry["evidence_handle"] = f"ev://{item['id']}"
            if entry["full_chars"] > 160:
                entry["quote"] = entry["quote"][:157].rstrip() + "..."
        dest = evidence if matched else pinned_only
        previous = entry.pop("superseded_quotes", None)
        dest.append(entry)
        if not fits():
            dest.pop()
            deferred.append({"handle": f"ev://{entry['id']}", "pinned": entry["pinned"]})
        elif previous:
            diffs.append((entry, previous))
    # All current rules have priority over discarded prose, including
    # drafts attached to a different pinned decision.
    for entry, previous in diffs:
        entry["superseded_quotes"] = previous
        if not fits():
            entry.pop("superseded_quotes")
    if len(pins) > max_items and not any(row["id"] == pins[-1]["id"] for row in evidence):
        deferred.append({"handle": f"ev://{pins[-1]['id']}", "pinned": True})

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

    rendered = _format_working_set(evidence, pinned_only, abstained, facets)
    out = {
        "deferred": deferred,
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
    if any(item.get("conflict_status") == "contested" for item in evidence + pinned_only):
        out["confidence"] = "contested"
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

    Uses structural markers, English and Chinese qualifier checks, and optional
    Nemotron cross-encoder semantic support when a GPU engine is active, flagging:
    - regressed_to_superseded: summary mentions a superseded literal while dropping the current one.
    - needs_review: near-identical clause with a changed qualifier.
    - missing_constraints: summary dropped key literals or failed semantic coverage for an active rule.
    """
    summary = (summary_text or "").strip()
    summary_lower = summary.casefold()
    numbers = set(_NUMBER.findall(summary_lower))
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
    review = []
    summary_index = clause_index(summary)

    for item in items:
        struct = _structural_markers(item["quote"])
        terms = _content_terms(item["quote"])
        qualifiers, clause_ok = analyze_qualifiers(item["quote"], summary_index)
        qualifiers = sorted(set(qualifiers).union(changed_scope(item["quote"], summary)))
        if not struct and not terms and not qualifiers:
            continue
        struct_miss = [m for m in struct if not _marker_present(m, summary_lower, numbers)]
        struct_ratio = (len(struct) - len(struct_miss)) / len(struct) if struct else 1.0
        term_hits = sum(1 for t in terms if _marker_present(t, summary_lower, numbers))
        term_ratio = term_hits / len(terms) if terms else 1.0

        # Check superseded revisions for stale literal regression
        stale_hits = []
        superseded = item.get("superseded_quotes")
        if superseded is None and (item.get("parent") or item.get("reverted_child") or item.get("conflict_status") == "reverted_active"):
            chain = book.history(item["id"], as_of=as_of)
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
                if m.casefold() not in cur_struct_set and _marker_present(m, summary_lower, numbers):
                    stale_hits.append(m)

        sem_score = sem_logits.get(item["id"])
        sem_ok = sem_score is not None and sem_min is not None and sem_score >= sem_min

        if stale_hits and ((struct and struct_miss) or (not struct and term_ratio < 0.5)):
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
        elif qualifiers:
            review.append({
                "id": item["id"], "title": item["title"], "source": item["source"],
                "current_quote": item["quote"], "changed_qualifiers": qualifiers,
            })
        elif (any(re.search(r"\d", m) or m.startswith("--") for m in struct_miss)
              or (struct and struct_ratio < 0.5)
              or (not sem_ok and not clause_ok and term_ratio < 0.35)):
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
        "needs_review": review,
        "preserved_count": len(preserved),
        "drift_detected": bool(regressed or missing or review),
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
    _validate_pack_request(task, token_budget, max_items)
    # Prepare vectors first. A time cutoff alone cannot distinguish two
    # commits on the same clock tick or a backdated correction.
    if engine is not None and hasattr(engine, "sync"):
        engine.sync(book)
    with book.read_snapshot():
        return _resume_from_snapshot(
            book, task, topic=topic, summary=summary, scope=scope, as_of=as_of,
            engine=engine, token_budget=token_budget, max_items=max_items,
            include_pinned=include_pinned, include_images=include_images,
            allow_low_confidence=allow_low_confidence,
        )


def _resume_from_snapshot(
    book, task, *, topic, summary, scope, as_of, engine, token_budget, max_items,
    include_pinned, include_images, allow_low_confidence,
):
    moment = as_of if as_of is not None else iso(time.time())
    ckpt = book.latest_checkpoint(topic=topic, as_of=moment)
    dependencies = ckpt.get("receipts") if ckpt else None
    if dependencies:
        as_of = moment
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
    from .preflight import check_dependencies

    revision_check = check_dependencies(book, ckpt, as_of=as_of)
    stale_checkpoint = revision_check is not None and not revision_check["ok"]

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
        for finding in audit["needs_review"]:
            cues = ", ".join(cue.replace("_", " ") for cue in finding["changed_qualifiers"])
            repair_tags[finding["id"]] = f"[VERIFY {cues.upper()} IN SUMMARY]"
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

    # The budget covers the entire text sent to the host. Keep complete
    # quotes, then audit labels, then checkpoint fields and image receipts.
    working_set = _format_working_set(
        pack["evidence"], pack["pinned_constraints"], pack["abstained"], pack["facets"], brief=True,
    )
    omissions = []
    if pack["deferred"]:
        omissions.append("evidence")
    if repair_tags:
        tagged = _format_working_set(
            pack["evidence"], pack["pinned_constraints"], pack["abstained"],
            pack["facets"], repair_tags=repair_tags, brief=True,
        )
        if estimate_tokens(tagged) <= token_budget:
            working_set = tagged
        else:
            omissions.append("audit labels")
    sections = [working_set]

    def add_section(text, *, before=False):
        candidate = [text, *sections] if before else [*sections, text]
        if estimate_tokens("\n\n".join(candidate)) > token_budget:
            return False
        sections[:] = candidate
        return True

    if pack["deferred"]:
        first = next((x for x in pack["deferred"] if x["pinned"]), pack["deferred"][0])
        label = "PINNED rule" if first["pinned"] else "Evidence"
        add_section(f"{label} outside budget. Inspect {first['handle']} before acting.", before=True)
    if repair_tags:
        count = len(audit["needs_review"])
        qualifier_note = f" {count} qualifier change(s) to verify." if count else ""
        add_section(
            f"COMPACTION AUDIT: {len(audit['regressed_to_superseded'])} possible regression(s), "
            f"{len(audit['missing_constraints'])} missing constraint(s).{qualifier_note} Check current quotes.",
            before=True,
        )
    if stale_checkpoint:
        # Never present a stale goal or next step as an instruction, even to
        # brief-only clients. Keep the warning visible under a tight budget.
        omissions.append("checkpoint")
        warning = "CHECKPOINT WITHHELD. Verify changed or unavailable receipts before acting."
        if not add_section(warning, before=True):
            sections[:] = [warning]
            if "evidence" not in omissions:
                omissions.append("evidence")
    elif ckpt is not None:
        lines = [f"CHECKPOINT ({ckpt['topic']} · {ckpt['recorded_at']}):", f"  Goal: {ckpt['goal']}"]
        if ckpt.get("action_digest"):
            lines.insert(1, f"  Preflight required before acting. Checkpoint ID {ckpt['id']}")
        if ckpt["next_step"]:
            lines.append(f"  Next step: {ckpt['next_step']}")
        if ckpt["rejected"]:
            lines.append("  Rejected dead-ends (do NOT repeat): " + "; ".join(ckpt["rejected"]))
        if ckpt["open_questions"]:
            lines.append("  Open questions: " + "; ".join(ckpt["open_questions"]))
        for count in range(len(lines), 1, -1):
            if add_section("\n".join(lines[:count]), before=True):
                break
        if len(lines) > count or not sections[0].startswith("CHECKPOINT"):
            omissions.append("checkpoint")
    for img in image_refs:
        if not add_section(f"IMAGE REFERENCE {img['id']} | {img['title']}: {img['quote']}"):
            omissions.append("images")
            break
    if omissions and omissions != ["evidence"]:
        add_section("Budget omitted " + ", ".join(omissions) + ". Request more context before acting.")
    brief = "\n\n".join(sections)
    return {
        "task": task,
        "omitted": omissions,
        "abstained": pack["abstained"],
        "confidence": pack["confidence"],
        "checkpoint": None if stale_checkpoint else ckpt,
        "revision_check": revision_check,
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
    pins = [row["quote"] for row in book.pinned_current(scope=scope, limit=20)
            if row["role"] == "owner" and row["conflict_status"] != "contested"]
    for p in extra_pinned or []:
        if p not in pins:
            pins.append(p)

    folded = []
    sys_parts = []
    if pins:
        sys_parts.append(
            "## Pinned Hard Constraints\n" + "\n".join(f"- [PIN #{i}] {p}" for i, p in enumerate(pins, 1))
        )
        folded.append({"role": "system", "content": "\n\n".join(sys_parts)})
    cutoff = sum(m.get("role") not in {"system", "developer"} for m in messages) - max(0, int(keep_recent_turns))
    spilled = []

    for msg in messages:
        role = msg.get("role", "user")
        if role in {"system", "developer"}:
            folded.append(dict(msg))
            continue
        content = msg.get("content", "")
        is_old = cutoff > 0
        cutoff -= 1
        is_obs = role == "tool" or bool(msg.get("is_observation"))
        if is_old and is_obs and isinstance(content, str) and len(content) > threshold_chars:
            res = book.spill_observation(
                content,
                tool_name=str(msg.get("tool_name") or role),
                session_id=session_id,
                threshold_chars=threshold_chars,
                metadata=msg.get("metadata") or {},
            )
            if res.get("spilled"):
                spilled.append(res["handle"])
                folded.append({**msg, "content": res["stub"]})
                continue
        folded.append(dict(msg))

    before_toks = estimate_tokens("".join(str(m.get("content", "")) for m in messages))
    after_toks = estimate_tokens("".join(str(m.get("content", "")) for m in folded))
    return folded, {
        "spilled_count": len(spilled),
        "spilled_handles": spilled,
        "tokens_before_est": before_toks,
        "tokens_after_est": after_toks,
        "token_savings_pct": round((1.0 - after_toks / max(1, before_toks)) * 100.0, 1),
    }
