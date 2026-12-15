"""One-shot, explicitly bound pre-tool checks for Codex and Hermes.

An empty marker identifies one plan for one host/session/tool. Its name holds
only the checkpoint ID, a working-directory digest and a unique generation.
No commands, arguments, user messages or session identifiers are recorded.
"""

import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

_HOSTS = ("codex", "hermes")
_MARKER = re.compile(r"([0-9a-f]{32})\.([0-9a-f]{64})\.[0-9a-f]{32}")


def _hash(parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def scope_path(db, host, session, tool):
    """Lightweight host lookup. No notebook imports, database creation or network I/O."""
    if host not in _HOSTS or not all(isinstance(v, str) and v.strip() for v in (session, tool)):
        raise ValueError("An explicit host, session and tool are required")
    db = Path(db).expanduser().resolve()
    return db.parent / f".{db.name}.guards" / _hash([host, session, tool])


def _cwd(host, cwd):
    if host == "hermes":
        # Hermes provides tool args but no trustworthy per-call cwd field.
        return _hash([host])
    if not isinstance(cwd, str) or not Path(cwd).is_absolute():
        raise ValueError("A Codex binding requires the absolute session working directory")
    return _hash([host, os.path.normcase(os.path.normpath(cwd))])


def _marker(scope):
    try:
        items = list(scope.iterdir())
    except FileNotFoundError:
        return None
    if len(items) != 1 or not _MARKER.fullmatch(items[0].name) or not items[0].is_file():
        raise ValueError("Incomplete binding")
    return items[0]


def _consume(marker):
    # A concurrent check cannot consume a fresh binding for the same tool.
    marker.unlink()
    marker.parent.rmdir()


def _check(db, checkpoint_id, action, spark_url=None):
    from .preflight import preflight
    from .store import Notebook

    book = Notebook(db, read_only=True)
    with book.connect() as conn:
        row = conn.execute("SELECT topic FROM checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
    if not row:
        return {"ok": False, "reason": "checkpoint_changed"}
    return preflight(book, row["topic"], checkpoint_id, action, spark_url=spark_url)


def bind(db, host, session, checkpoint_id, action, cwd=None):
    """Validate now, then require a second live check on the selected invocation."""
    from .preflight import action_digest

    if not re.fullmatch(r"[0-9a-f]{32}", checkpoint_id):
        raise ValueError("Use the original checkpoint ID")
    action_digest(action)
    scope = scope_path(db, host, session, action["tool"])
    cwd_digest = _cwd(host, cwd)
    result = _check(db, checkpoint_id, action)
    if not result["ok"]:
        return result
    scope.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        scope.mkdir(mode=0o700)
    except FileExistsError:
        return {"ok": False, "reason": "already_bound"}
    marker = scope / f"{checkpoint_id}.{cwd_digest}.{uuid.uuid4().hex}"
    try:
        marker.touch(mode=0o600, exist_ok=False)
    except OSError:
        scope.rmdir()
        raise
    return {"ok": True, "reason": "bound", "checkpoint_id": checkpoint_id}


def unbind(db, host, session, checkpoint_id, tool):
    marker = _marker(scope_path(db, host, session, tool))
    if marker is None or marker.name.split(".")[0] != checkpoint_id:
        return {"ok": False, "reason": "binding_not_found"}
    _consume(marker)
    return {"ok": True, "reason": "unbound"}


def check_call(db, host, session, tool, arguments, cwd=None, *, spark_url=None):
    """Return None for ordinary calls. Keep a mismatched binding for correction or cancellation."""
    if not session or not tool:
        return None
    try:
        marker = _marker(scope_path(db, host, session, tool))
        if marker is None:
            return None
        checkpoint_id, cwd_digest, _ = marker.name.split(".")
        if _cwd(host, cwd) != cwd_digest:
            return {"ok": False, "reason": "working_directory_changed"}
        report = _check(db, checkpoint_id, {"tool": tool, "arguments": arguments}, spark_url)
        if report["ok"]:
            _consume(marker)
        return {"ok": report["ok"], "reason": report["reason"]}
    except Exception:
        # The host must never log an exception containing the proposed call.
        return {"ok": False, "reason": "verification_unavailable"}


def hook_response(db, host, event, *, spark_url=None):
    result = check_call(
        db, host, event.get("session_id"), event.get("tool_name"),
        event.get("tool_input" if host == "codex" else "args"), event.get("cwd"), spark_url=spark_url,
    )
    if result is None or result["ok"]:
        # Never issue an allow directive. Ordinary host permissions still apply.
        return {}
    message = f"Elephas blocked this bound operation ({result['reason']}). Review the plan and original decision."
    if host == "hermes":
        return {"action": "block", "message": message}
    return {"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": message,
    }}


def add_commands(sub):
    for name, help_text in [
        ("bind", "arm a one-shot pre-tool check in a specific session"),
        ("unbind", "cancel a matching one-shot check"),
        ("guard", "read one Codex or Hermes pre-tool event from stdin"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--host", choices=_HOSTS, required=True)
        if name != "guard":
            command.add_argument("--session-id", help="defaults to CODEX_THREAD_ID or HERMES_SESSION_ID")
            command.add_argument("--checkpoint-id", required=True)
        if name == "bind":
            command.add_argument("--action-file", type=Path, required=True, help="JSON {tool, arguments}, - for stdin")
            command.add_argument("--cwd", help="Codex session directory, defaults to the current directory")
        if name == "unbind":
            command.add_argument("--tool", required=True)


def run_command(db, args, read_action):
    if args.cmd == "guard":
        event = json.load(sys.stdin)
        if not isinstance(event, dict):
            raise ValueError("Expected a host event")
        print(json.dumps(hook_response(db, args.host, event)))
        return
    key = "CODEX_THREAD_ID" if args.host == "codex" else "HERMES_SESSION_ID"
    session = args.session_id or os.getenv(key)
    if args.cmd == "bind":
        report = bind(db, args.host, session, args.checkpoint_id,
                      read_action(args.action_file), args.cwd or os.getcwd())
    else:
        report = unbind(db, args.host, session, args.checkpoint_id, args.tool)
    print(json.dumps(report))
    if not report["ok"]:
        raise SystemExit(2)
