"""Adapter to an HTTP Spark RAG retrieval API. Configured by the host operator."""

import hashlib
import ipaddress
import json
import re
import time
from http.client import HTTPException
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

_STDLIB_URLOPEN = urlopen
_OWNER_SOURCE = r"user_(?:codex|hermes|telegram|claude_code|antigravity(?:_[a-z0-9-]+)?)_[a-f0-9]{16}"
_OWNER_RECEIPT = re.compile(rf"(?P<source>{_OWNER_SOURCE})_[a-f0-9]{{16}}")
_MAX_RECEIPTS = 50  # The Spark batch API returns at most this many results.
_STALE_STATUSES = {"inactive", "stale", "superseded", "expired", "reverted", "contested"}
_QUOTE_LABEL = re.compile(r"^用户原话[：:]\s*", re.M)
_CONTEXT_LABEL = re.compile(r"^对话上下文[：:]", re.M)
_SOURCE_LABEL = re.compile(r"^来源[：:]", re.M)


def _is_local_host(host):
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        addr = ipaddress.ip_address(host)
        return addr.is_private or addr.is_loopback
    except ValueError:
        return False


def _open(request, timeout=40):
    if urlopen is not _STDLIB_URLOPEN:
        return urlopen(request, timeout=timeout)
    host = urlsplit(request.full_url).hostname or ""
    if _is_local_host(host):
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    return urlopen(request, timeout=timeout)


def _post(base, path, payload, timeout=40):
    if not base or urlsplit(base).scheme not in {"https", "http"}:
        raise ValueError("Set ELEPHAS_SPARK_URL to your Spark service URL")
    request = Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with _open(request, timeout=timeout) as response:
        return json.load(response)


def retrieve(
    base,
    query,
    scope,
    limit,
    *,
    include_historical=False,
    allow_low_confidence=False,
    candidate_multiplier=3,
    view="full",
):
    """Query a remote Spark RAG HTTP API and preserve abstention and epistemic metadata."""
    if not base or urlsplit(base).scheme not in {"https", "http"}:
        raise ValueError("Set ELEPHAS_SPARK_URL to your Spark service URL")
    path = "/api/images/search" if scope == "images" else "/api/retrieve"
    data = {"query": query, "n_results": min(limit, 50)}
    if scope != "images":
        data.update(
            scope="owner" if scope == "owner" else "all",
            rerank=True,
            candidate_multiplier=candidate_multiplier,
            include_images=False,
            include_historical=bool(include_historical),
            allow_low_confidence=bool(allow_low_confidence),
            view=view,
        )
    result = _post(base, path, data, timeout=40)
    if scope == "owner" and result.get("scope") != "owner":
        raise ValueError("The server did not confirm owner-scoped retrieval")
    if scope == "images":
        return {"scope": "images", "chunks": result.get("chunks", [])}
    out = {
        "scope": result.get("scope", scope),
        "abstained": bool(result.get("abstained", False)),
        "retrieval_confidence": result.get("retrieval_confidence"),
        "epistemic_guidance": result.get("epistemic_guidance"),
        "chunks": result.get("chunks", []),
    }
    if result.get("working_brief"):
        out["working_brief"] = result["working_brief"]
    if result.get("disclosure_level"):
        out["disclosure_level"] = result["disclosure_level"]
    return out


def fetch_evidence(base, ids, *, include_lineage=True, timeout=None):
    """L1 Progressive Disclosure: batch fetch verbatim text and lineage from Spark RAG."""
    options = {} if timeout is None else {"timeout": timeout}
    return _post(base, "/api/evidence/batch", {"ids": list(ids), "include_lineage": bool(include_lineage)}, **options)


def _spark_receipt_id(receipt):
    if not isinstance(receipt, str):
        return None
    uid = receipt.strip().removeprefix("ev://")
    return uid if len(uid) <= 128 and _OWNER_RECEIPT.fullmatch(uid) else None


def owner_handles(receipts):
    """Normalize explicit Spark dependencies. Never accept a URL or a local notebook ID."""
    if not isinstance(receipts, (list, tuple)) or len(receipts) > _MAX_RECEIPTS:
        raise ValueError(f"Provide a list of up to {_MAX_RECEIPTS} Spark owner receipts")
    ids = list(dict.fromkeys(_spark_receipt_id(value) for value in receipts))
    if None in ids:
        raise ValueError("Invalid Spark owner receipt")
    return ["ev://" + uid for uid in ids]


def _owner_quote(row, uid):
    """Extract a bound owner's quote without treating preceding synthesized wording as evidence."""
    source = _OWNER_RECEIPT.fullmatch(uid).group("source")
    if (
        row.get("source") != source or row.get("source_type") != "agent_session"
        or row.get("trust_tier") != "owner_quote"
    ):
        return None, None
    tags = row.get("tags")
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except ValueError:
            return None, None
    if not isinstance(tags, list) or not all(tag in tags for tag in ("user-authored", "evidence-bound")):
        return None, None
    text = row.get("text")
    if not isinstance(text, str) or re.search(r"\bREDACTED\b", text, re.I):
        return None, None
    # Spark generates the receipt from the source and its exact stored text.
    try:
        checksum = hashlib.sha1(f"{source}\0{text}".encode("utf-8")).hexdigest()[:16]
    except UnicodeEncodeError:
        return None, None
    if uid != f"{source}_{checksum}":
        return None, None
    starts = list(_QUOTE_LABEL.finditer(text))
    ends = list(_SOURCE_LABEL.finditer(text))
    if len(starts) != 1 or len(ends) != 1 or starts[0].end() >= ends[0].start():
        return None, None
    quote = text[starts[0].end():ends[0].start()]
    contexts = list(_CONTEXT_LABEL.finditer(quote))
    if len(contexts) > 1:
        return None, None
    if not contexts:
        return quote.strip() or None, None
    context = contexts[0]
    return quote[:context.start()].strip() or None, quote[context.end():].strip()


def _choice_status(choice, original, context):
    # The leading wording in an imported record can be synthesized. Only use
    # the two source-bound fields. An ordinary conversation has no question.
    marker = "QuestionContext:"
    if not context or not context.startswith(marker) or context.count(marker) != 1:
        return "unverified"
    if context[len(marker):].strip() != choice["question"]:
        return "question_changed"
    if original != choice["answer"]:
        return "answer_changed"
    return "preserved"


def _spark_revision_status(row, uid, now):
    status = row.get("status")
    if isinstance(status, str) and status in _STALE_STATUSES:
        return status
    if status != "active":
        return "unverified"
    starts, ends = row.get("valid_from"), row.get("valid_until")
    if not all(type(value) in (int, float) and 0 <= value < 253402300800 for value in (starts, ends)):
        return "unverified"
    if starts > now:
        return "not_yet_valid"
    if ends and ends <= now:
        return "expired"

    lineage = row.get("lineage")
    if not isinstance(lineage, dict) or lineage.get("root_id") != uid:
        return "unverified"
    nodes, edges = lineage.get("nodes"), lineage.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return "unverified"
    graph_status = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not isinstance(node.get("status"), str):
            return "unverified"
        if node["id"] in graph_status:
            return "unverified"
        graph_status[node["id"]] = node["status"]
    if graph_status and uid not in graph_status:
        return "unverified"
    if uid in graph_status and graph_status[uid] != "active":
        graph_value = graph_status[uid]
        return graph_value if graph_value in _STALE_STATUSES else "unverified"
    contested = False
    for edge in edges:
        if not isinstance(edge, dict):
            return "unverified"
        source, target, relation = (edge.get(key) for key in ("from_id", "to_id", "edge_type"))
        if not all(isinstance(value, str) for value in (source, target, relation)):
            return "unverified"
        if relation == "contested_with" and uid in (source, target):
            other = graph_status.get(target if source == uid else source)
            if other is None or other not in _STALE_STATUSES - {"contested"}:
                contested = True
        if relation == "supersedes" and target == uid and source != uid:
            if graph_status.get(source) != "reverted":
                return "superseded"
    return "contested" if contested else "current"


def _spark_summary_result(summary, original, contextual, uid):
    from .context_pack import audit_summary

    audit = audit_summary(
        None, summary, items=[{
            "id": uid, "title": "", "quote": original, "recorded_at": "",
            "source": "", "superseded_quotes": [],
        }],
    )
    if audit["needs_review"]:
        return {
            "summary_status": "needs_review",
            "changed_qualifiers": audit["needs_review"][0]["changed_qualifiers"],
        }
    if audit["missing_constraints"]:
        return {"summary_status": "missing_constraint"}
    # Require a complete verbatim quote even if the heuristic auditor found no warning.
    # A quote requiring the original option context cannot be verified by its words alone.
    quote = " ".join(original.split())
    candidates = {" ".join(summary.split())}
    candidates.update(
        " ".join(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).split())
        for line in re.split(r"\r?\n|(?<=[.?!])\s+|(?<=[。！？])", summary)
    )
    checked = not contextual and quote in candidates
    return {"summary_status": "preserved" if checked else "unverified"}


def _evidence_rows(base, query_ids, timeout):
    rows = {}
    if query_ids:
        try:
            options = {} if timeout is None else {"timeout": timeout}
            response = fetch_evidence(base, query_ids, **options)
        except (OSError, HTTPException, ValueError):
            response = {}
        entries = response.get("items") if isinstance(response, dict) else None
        missing = response.get("missing") if isinstance(response, dict) else None
        if (
            isinstance(entries, list) and isinstance(missing, list)
            and response.get("count") == len(entries) and not response.get("error")
        ):
            for row in entries:
                if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"] in query_ids:
                    uid = row["id"]
                    rows[uid] = None if uid in rows or uid in missing else row
    return rows


def correction_sources(base, receipts, *, timeout=3):
    """Fetch bound words for review only. A disputed edge never grants authority."""
    ids = [handle[5:] for handle in owner_handles(receipts)]
    rows = _evidence_rows(base, ids, timeout)
    now = time.time()
    result = {}
    for uid in ids:
        row = rows.get(uid)
        status = _spark_revision_status(row, uid, now) if row else "unavailable"
        item = {"status": status}
        # A raw contested status alone can hide invalid dates or incomplete lineage.
        if row and row.get("status") == "active" and status in ("current", "contested"):
            lineage = row["lineage"]
            states = {node["id"]: node["status"] for node in lineage["nodes"]}
            if states.get(uid, "active") != "active":
                result[uid] = {"status": "unverified"}
                continue
            quote, context = _owner_quote(row, uid)
            if quote and (context is None or context.startswith("Assistant: ")):
                item.update(quote=quote, context=context, at=row["valid_from"], source=row["source"])
                if status == "contested":
                    # A host can flag both sides of the *same* active edge.
                    # Never apply this warning to every row in the same topic.
                    neighbors = set()
                    for edge in lineage["edges"]:
                        pair = (edge["from_id"], edge["to_id"])
                        if edge["edge_type"] != "contested_with" or uid not in pair:
                            continue
                        other = pair[1] if pair[0] == uid else pair[0]
                        if states.get(other) == "active" and re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", other):
                            neighbors.add(other)
                    item["disputed_with"] = sorted(neighbors)
            else:
                item["status"] = "unverified"
        result[uid] = item
    return result


def verify_receipts(base, receipts, *, summary=None, choice=None, timeout=None):
    """Check source-bound Spark receipts and optionally audit a handoff summary locally.

    Only receipt IDs go to Spark. The returned statuses contain no stored or incoming text.
    """
    if not isinstance(receipts, (list, tuple)) or len(receipts) > _MAX_RECEIPTS:
        raise ValueError(f"Provide a list of up to {_MAX_RECEIPTS} Spark owner receipts")
    if choice is not None and (
        summary is not None or len(receipts) != 1 or not isinstance(choice, dict)
        or set(choice) != {"question", "answer"}
        or not all(isinstance(v, str) and v.strip() for v in choice.values())
    ):
        raise ValueError("Provide one receipt and an exact question/answer pair without a summary")
    if summary is not None and (not isinstance(summary, str) or not summary.strip()):
        raise ValueError("Provide a non-empty summary")
    ids = list(dict.fromkeys(_spark_receipt_id(value) for value in receipts))
    query_ids = [uid for uid in ids if uid is not None]
    rows = _evidence_rows(base, query_ids, timeout)
    now = time.time()
    results = []
    for uid in ids:
        result = {"receipt": f"ev://{uid}" if uid else None, "status": "invalid" if uid is None else "unavailable"}
        if uid is not None and rows.get(uid) is not None:
            row = rows[uid]
            result["status"] = _spark_revision_status(row, uid, now)
            if result["status"] == "current":
                original, context = _owner_quote(row, uid)
                if original is None:
                    result["status"] = "unverified"
                elif choice is not None:
                    result["choice_status"] = _choice_status(choice, original, context)
                elif summary is not None:
                    result.update(_spark_summary_result(summary, original, context is not None, uid))
        results.append(result)
    ok = bool(results) and all(
        result["status"] == "current"
        and (summary is None or result.get("summary_status") == "preserved")
        and (choice is None or result.get("choice_status") == "preserved")
        for result in results
    )
    return {"ok": ok, "checked_count": len(query_ids), "items": results}


def revert(base, reverts_id, *, restore_id="", reason="", actor="elephas"):
    """Explicitly revert a belief/state record on Spark RAG and restore its predecessor."""
    return _post(
        base,
        "/api/revert",
        {"reverts_id": reverts_id, "restore_id": restore_id, "reason": reason, "actor": actor},
    )


def spill_observation(base, content, *, tool_name="tool", session_id="", threshold_chars=1200, metadata=None):
    """Spill a bulky tool output to Spark RAG obs://<id> and receive a compact 1-3 line stub."""
    return _post(
        base,
        "/api/observations/spill",
        {
            "content": content,
            "tool_name": tool_name,
            "session_id": session_id,
            "threshold_chars": threshold_chars,
            "metadata": metadata or {},
        },
    )


def expand_observation(base, obs_id, *, query="", offset=0, limit=4000):
    """Expand a spilled observation handle from Spark RAG."""
    return _post(
        base,
        "/api/observations/expand",
        {"obs_id": obs_id, "query": query, "offset": offset, "limit": limit},
    )


def get_brief(base, entity):
    """Fetch a sleep-time pre-compiled Working Brief for an entity from Spark RAG."""
    if not base or urlsplit(base).scheme not in {"https", "http"}:
        raise ValueError("Set ELEPHAS_SPARK_URL to your Spark service URL")
    request = Request(base.rstrip("/") + "/api/briefs/" + quote(entity, safe="/"))
    with _open(request, timeout=20) as response:
        return json.load(response)


def search(
    base,
    query,
    scope,
    limit,
    *,
    include_historical=False,
    allow_low_confidence=False,
):
    """Return matching chunks from the remote Spark RAG HTTP API."""
    return retrieve(
        base,
        query,
        scope,
        limit,
        include_historical=include_historical,
        allow_low_confidence=allow_low_confidence,
    )["chunks"]
