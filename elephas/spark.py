"""Read-only adapter to an HTTP Spark RAG retrieval API. Configured by the host operator."""

import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def retrieve(
    base,
    query,
    scope,
    limit,
    *,
    include_historical=False,
    allow_low_confidence=False,
    candidate_multiplier=3,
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
        )
    request = Request(
        base.rstrip("/") + path,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=40) as response:
        result = json.load(response)
    if scope == "owner" and result.get("scope") != "owner":
        raise ValueError("The server did not confirm owner-scoped retrieval")
    if scope == "images":
        return {"scope": "images", "chunks": result.get("chunks", [])}
    return {
        "scope": result.get("scope", scope),
        "abstained": bool(result.get("abstained", False)),
        "retrieval_confidence": result.get("retrieval_confidence"),
        "epistemic_guidance": result.get("epistemic_guidance"),
        "chunks": result.get("chunks", []),
    }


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
