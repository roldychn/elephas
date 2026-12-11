"""Adapter to an HTTP Spark RAG retrieval API. Configured by the host operator."""

import ipaddress
import json
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

_STDLIB_URLOPEN = urlopen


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


def fetch_evidence(base, ids, *, include_lineage=True):
    """L1 Progressive Disclosure: batch fetch verbatim text and lineage from Spark RAG."""
    return _post(base, "/api/evidence/batch", {"ids": list(ids), "include_lineage": bool(include_lineage)})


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
