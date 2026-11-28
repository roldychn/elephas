"""Read-only adapter to the Spark RAG retrieval API. Configured by the host operator."""

import json
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def search(base, query, scope, limit):
    if not base or urlsplit(base).scheme not in {"https", "http"}:
        raise ValueError("Set FIELDNOTE_SPARK_URL to your Spark service URL")
    path = "/api/images/search" if scope == "images" else "/api/retrieve"
    data = {"query": query, "n_results": min(limit, 50)}
    if scope != "images":
        data.update(
            scope="owner" if scope == "owner" else "all",
            rerank=True,
            include_images=False,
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
    return result["chunks"]
