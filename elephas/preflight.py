"""Opt-in checks at the point of use. No tool dispatch over MCP, no stored arguments."""

import copy
import hashlib
import json
import math
import os
import re

from . import spark
from .retention import is_private

_SENSITIVE = re.compile(
    r"(?:^|[_ -])(?:pass(?:word|phrase)?|pwd|secret|token|api[_ -]?key|authorization|"
    r"cookie|credential|private[_ -]?key|pin)(?:$|[_ -])", re.I,
)
_LIMIT = 64 * 1024


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def read_object(stream):
    """A single small JSON object without ambiguous repeated keys."""
    try:
        data = stream.read(_LIMIT + 1)
        if len(data) <= _LIMIT:
            obj = json.loads(data, object_pairs_hook=_unique)
            if isinstance(obj, dict):
                return obj
    except (ValueError, RecursionError):
        pass
    raise ValueError("Provide one valid JSON object of at most 65536 characters")


def _validate(value, depth=0):
    if depth > 32:
        raise ValueError("Action exceeds the nesting limit")
    if type(value) is dict:
        for key, val in value.items():
            if not isinstance(key, str) or _SENSITIVE.search(key):
                raise ValueError("Use non-sensitive string keys only")
            _validate(val, depth + 1)
    elif type(value) is list:
        for item in value:
            _validate(item, depth + 1)
    elif type(value) is str:
        if is_private(value):
            raise ValueError("Cannot bind a non-retained value")
    elif value is not None and type(value) not in (int, bool) and not (type(value) is float and math.isfinite(value)):
        raise ValueError("Use JSON values only")


def action_digest(action):
    """Hash a complete, non-secret tool invocation. Object key order is immaterial."""
    if (
        type(action) is not dict or set(action) != {"tool", "arguments"}
        or type(action["tool"]) is not str or not action["tool"].strip()
        or type(action["arguments"]) is not dict
    ):
        raise ValueError("Supply a tool name and an arguments object")
    _validate(action)
    encoded = json.dumps(action, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if len(encoded) > _LIMIT:
        raise ValueError("Action exceeds 64 KiB")
    return hashlib.sha256(b"elephas:action:v1\0" + encoded).hexdigest()


def _remote(checkpoint, spark_url=None):
    handles = checkpoint.get("spark_receipts")
    if not handles:
        return None
    base = os.getenv("ELEPHAS_SPARK_URL") if spark_url is None else spark_url
    return spark.verify_receipts(base, handles, timeout=3)


def _local(book, checkpoint, as_of=None):
    receipts = checkpoint.get("receipts")
    return book.check_revisions(receipts, as_of=as_of) if receipts else None


def check_dependencies(book, checkpoint, *, as_of=None):
    """Check local versions and live remote versions. Historical Spark lookup is unsupported."""
    if not checkpoint:
        return None
    local = _local(book, checkpoint, as_of)
    remote = _remote(checkpoint)
    if not remote:
        return local
    if not local:
        return remote
    return {
        "ok": local["ok"] and remote["ok"],
        "checked_count": local["checked_count"] + remote["checked_count"],
        "items": local["items"] + remote["items"],
    }


def _matches(checkpoint, checkpoint_id, digest):
    if not checkpoint or checkpoint["id"] != checkpoint_id:
        return "checkpoint_changed"
    if not checkpoint.get("action_digest") or not (checkpoint["receipts"] or checkpoint.get("spark_receipts")):
        return "unbound"
    if checkpoint["action_digest"] != digest:
        return "action_changed"
    return None


def preflight(book, topic, checkpoint_id, action, *, spark_url=None):
    """Re-read the pinned plan and all its dependencies. Never pin 'whatever is latest'."""
    if not isinstance(topic, str) or not topic.strip() or not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("Supply both the original topic and checkpoint ID")
    if book.in_read_snapshot:
        raise ValueError("Preflight requires a fresh notebook snapshot")
    digest = action_digest(action)
    checkpoint = book.latest_checkpoint(topic)
    reason = _matches(checkpoint, checkpoint_id, digest)
    if reason:
        return {"ok": False, "reason": reason}
    # Do I/O before the final local snapshot. A plan or rule can change while
    # Spark is responding, even when its own answer is still current.
    remote = _remote(checkpoint, spark_url)
    with book.read_snapshot():
        latest = book.latest_checkpoint(topic)
        reason = _matches(latest, checkpoint_id, digest)
        if reason or latest != checkpoint:
            return {"ok": False, "reason": reason or "checkpoint_changed"}
        local = _local(book, latest)
    for report in (local, remote):
        if report is not None and not report["ok"]:
            return {"ok": False, "reason": "receipt_review", "revision_check": report}
    return {"ok": True, "reason": "matched"}


def guarded_call(book, topic, checkpoint_id, action, dispatch):
    """Check and pass the same private copy to a host's own trusted dispatcher."""
    snapshot = copy.deepcopy(action)
    report = preflight(book, topic, checkpoint_id, snapshot)
    if not report["ok"]:
        raise PermissionError(report["reason"])
    return dispatch(snapshot["tool"], snapshot["arguments"])
