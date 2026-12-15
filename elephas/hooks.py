"""Zero-friction lifecycle hooks for Claude Code, Codex, and local agent harnesses.

Implements three standard stdin-JSON -> stdout hooks backed by an Elephas SQLite notebook:
  - pre-compact  (Claude Code `PreCompact`): snapshots a verifiable checkpoint and emits
                 active pinned constraints so the compactor preserves hard rules.
  - post-compact (Claude Code `SessionStart` with matcher `compact`): audits any recent
                 compaction summary against verified memory and injects a budgeted
                 `hookSpecificOutput.additionalContext` brief.
  - post-tool    (Claude Code `PostToolUse`): spills bulky tool outputs verbatim into
                 Elephas as lossless `obs://<id>` handles, surfaces up to 3 high-signal
                 error/status/file lines inline, and returns a compact pointer.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .context_pack import build_resume_pack
from .preflight import check_dependencies
from .retention import is_injected_prompt, is_private

ELEPHAS_TOOL_PREFIXES = ("mcp__elephas__", "elephas_")
TRANSCRIPT_TAIL_BYTES = 512 * 1024
SYSTEM_NOISE_PREFIXES = (
    "<system-reminder>",
    "<command-message>",
    "<command-name>",
    "<local-command-",
    "<environment_context>",
    "<heartbeat>",
    "<automation",
    "# AGENTS.md",
)
SIGNAL_LINE_RE = re.compile(
    r"(?:\b(?:error|fatal|exception|traceback|failed|failure|panic|denied|timeout|assert(?:ion)?error|exit\s+code\s+[1-9]\d*|status\s+[45]\d\d)\b"
    r"|[\w./-]+\.(?:py|ts|tsx|js|go|rs|java|c|cpp|h|yaml|yml|json|toml):\d+)",
    re.IGNORECASE,
)


def parse_hook_stdin(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _infer_topic(payload: dict, explicit_topic: str | None = None) -> str:
    if explicit_topic and explicit_topic.strip():
        return explicit_topic.strip()
    cwd = str(payload.get("cwd") or "").strip()
    if cwd:
        name = Path(cwd).name.strip()
        if name:
            return name
    sid = str(payload.get("session_id") or "").strip()
    return f"session-{sid[:8]}" if sid else "session"


def _flatten_content(value, *, skip_tool_blocks: bool = False) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "").lower()
                if skip_tool_blocks and btype in {"tool_use", "tool_result", "thinking"}:
                    continue
                txt = item.get("text") or item.get("content") or item.get("stdout") or ""
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
                elif txt:
                    parts.append(_flatten_content(txt, skip_tool_blocks=skip_tool_blocks))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        for key in ("stdout", "output", "content", "text", "result"):
            val = value.get(key)
            if isinstance(val, str) and val.strip():
                stderr = value.get("stderr")
                if key == "stdout" and isinstance(stderr, str) and stderr.strip():
                    return f"{val}\n[stderr]\n{stderr}"
                return val
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _is_system_noise(text: str) -> bool:
    stripped = text.lstrip()
    return any(stripped.startswith(prefix) for prefix in SYSTEM_NOISE_PREFIXES)


def _extract_signal_lines(text: str, *, max_lines: int = 3, max_chars: int = 260) -> list[str]:
    """Extract up to 3 concise high-signal error/status/file lines from a bulky tool output."""
    highlights = []
    seen = set()
    used = 0
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line or len(line) < 6:
            continue
        if SIGNAL_LINE_RE.search(line):
            clipped = line[:110].rstrip()
            key = clipped.casefold()
            if key in seen:
                continue
            if highlights and used + len(clipped) > max_chars:
                break
            seen.add(key)
            highlights.append(clipped)
            used += len(clipped)
            if len(highlights) >= max_lines:
                break
    return highlights


def _tail_transcript_hints(transcript_path: str | None, max_lines: int = 120) -> dict:
    """Best-effort, read-only tail scan of Claude Code or Codex JSONL transcripts."""
    hints = {"last_user": "", "last_summary": ""}
    if not transcript_path:
        return hints
    p = Path(transcript_path)
    if not p.is_file():
        return hints
    try:
        with p.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - TRANSCRIPT_TAIL_BYTES))
            lines = stream.read(TRANSCRIPT_TAIL_BYTES).decode("utf-8", "replace").splitlines()[-max_lines:]
    except OSError:
        return hints

    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue

        rec_type = str(rec.get("type") or "").lower()
        if rec_type in {"response_item", "compacted", "event_msg"}:
            payload = rec.get("payload")
            if not isinstance(payload, dict):
                continue
            if rec_type == "compacted":
                rec = {"summary": payload.get("message")}
                rec_type = "compact_summary"
            elif rec_type == "event_msg" and payload.get("type") == "user_message":
                rec = {"role": "user", "content": payload.get("message")}
            elif rec_type == "response_item" and payload.get("type") == "message":
                rec = payload
            else:
                continue
        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        role = str(msg.get("role") or rec.get("role") or "").lower()
        raw_content = msg.get("content") if "content" in msg else (rec.get("summary") or rec.get("text"))
        text = _flatten_content(raw_content, skip_tool_blocks=True).strip()
        if not text or _is_system_noise(text):
            continue

        if not hints["last_summary"] and (
            rec_type in {"summary", "compact_summary", "compaction"}
            or rec.get("isCompactSummary")
        ):
            hints["last_summary"] = text[:4000]
            continue

        if not hints["last_user"] and role == "user" and not rec.get("isMeta"):
            if is_private(text):
                return {**hints, "withheld": True}
            if is_injected_prompt(text) or text.startswith("<codex_internal_context"):
                continue
            hints["last_user"] = re.sub(r"\s+", " ", text)[:400]

        if hints["last_user"] and hints["last_summary"]:
            break
    return hints


def handle_pre_compact(book, payload: dict, *, topic: str | None = None) -> dict:
    """Snapshot active state before compaction and return pinned rules to preserve."""
    resolved_topic = _infer_topic(payload, topic)
    session_id = str(payload.get("session_id") or "local")
    trigger = str(payload.get("trigger") or "auto")
    custom_instructions = str(payload.get("custom_instructions") or "").strip()
    hints = _tail_transcript_hints(payload.get("transcript_path"))

    if hints.get("withheld") or is_private(custom_instructions):
        return {"checkpoint": None, "pinned_count": 0, "stdout": ""}
    prior = book.latest_checkpoint(topic=resolved_topic)
    receipts = prior.get("receipts") if prior else None
    bound = prior and (prior.get("action_digest") or prior.get("spark_receipts"))
    report = check_dependencies(book, prior)
    stale = report is not None and not report["ok"]
    if bound and stale:
        return {"checkpoint": None, "pinned_count": 0, "stdout": "CHECKPOINT WITHHELD. Review bound receipts."}
    if stale:
        prior = None
    goal = (
        custom_instructions
        or hints["last_user"]
        or (prior["goal"] if prior else f"Preserve active engineering state for {resolved_topic}")
    )
    next_step = (
        prior["next_step"]
        if prior and prior.get("next_step")
        else "Run Elephas post-compact resume brief and verify pinned constraints before continuing."
    )
    # Keep the exact plan ID across automatic compaction. Only an explicit
    # new checkpoint may replace a bound action or change its dependencies.
    checkpoint = prior if bound else book.save_checkpoint(
        topic=resolved_topic,
        goal=goal[:500],
        next_step=next_step[:500],
        rejected=list(prior.get("rejected") or []) if prior else [],
        open_questions=list(prior.get("open_questions") or []) if prior else [],
        source=f"hook:pre-compact:{trigger}:{session_id}",
        receipts=receipts,
    )

    pinned = [row for row in book.pinned_current(scope="owner", limit=20)
              if row["conflict_status"] != "contested"]
    lines = [
        f"[Elephas PreCompact Snapshot saved: checkpoint={checkpoint['id']} topic={resolved_topic}]",
        "Preserve these verbatim standing constraints and active state across compaction:",
    ]
    if pinned:
        for item in pinned:
            lines.append(f"- [PINNED {item['id']}] {item['title']}: {item['quote']}")
    else:
        lines.append("- (No pinned constraints recorded yet; use Elephas `remember(..., pinned=true)` for hard rules.)")
    if stale:
        lines.append("CHECKPOINT WITHHELD. Verify changed or unavailable receipts before acting.")
    elif checkpoint.get("rejected"):
        lines.append("- Rejected dead-ends (do NOT retry): " + "; ".join(checkpoint["rejected"]))

    stdout_text = "\n".join(lines)
    return {
        "checkpoint": checkpoint,
        "pinned_count": len(pinned),
        "stdout": stdout_text,
    }


def handle_post_compact(
    book,
    payload: dict,
    *,
    topic: str | None = None,
    budget: int = 1400,
    scope: str = "owner",
) -> dict:
    """Re-inject verified Elephas working state after compaction via Claude Code JSON."""
    resolved_topic = _infer_topic(payload, topic)
    hints = _tail_transcript_hints(payload.get("transcript_path"))
    summary = str(payload.get("summary") or hints["last_summary"] or "").strip() or None

    prior = book.latest_checkpoint(topic=resolved_topic)
    if prior and (prior.get("spark_receipts") or (
        prior.get("receipts") and not book.check_revisions(prior["receipts"])["ok"]
    )):
        # The resume pack verifies Spark once. Avoid using any unverified
        # remote-dependent goal as the retrieval query.
        prior = None
    task_query = (
        str(payload.get("task") or "").strip()
        or hints["last_user"]
        or (prior["goal"] if prior else resolved_topic)
    )

    pack = build_resume_pack(
        book,
        task_query,
        topic=resolved_topic,
        summary=summary,
        scope=scope,
        token_budget=budget,
        include_pinned=True,
        allow_low_confidence=False,
        include_images=False,
    )

    ctx_pack = pack.get("context_pack") or {}
    summary_audit = pack.get("summary_audit") or {}
    has_signal = bool(
        pack.get("checkpoint")
        or pack.get("revision_check")
        or ctx_pack.get("evidence")
        or ctx_pack.get("pinned_constraints")
        or ctx_pack.get("deferred")
        or summary_audit.get("drift_detected")
    )
    if not has_signal:
        return {"pack": pack, "output": {}, "stdout": ""}

    brief = pack["resume_brief"].strip()
    output = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": brief,
        }
    }
    return {
        "pack": pack,
        "output": output,
        "stdout": json.dumps(output, ensure_ascii=False),
    }


def handle_post_tool(
    book,
    payload: dict,
    *,
    threshold: int = 4000,
) -> dict:
    """Spill oversized tool outputs verbatim into Elephas as lossless obs://<id> handles."""
    tool_name = str(payload.get("tool_name") or "tool").strip() or "tool"
    if tool_name.startswith(ELEPHAS_TOOL_PREFIXES):
        return {"spilled": False, "output": {}, "stdout": ""}

    raw_response = payload.get("tool_response")
    if raw_response is None:
        raw_response = payload.get("tool_output")
    text = _flatten_content(raw_response)
    if len(text) > 2 * 1024 * 1024:
        return {"spilled": False, "output": {}, "stdout": "", "reason": "exceeds_2_mib"}
    if len(text) <= threshold or is_private(text):
        return {"spilled": False, "output": {}, "stdout": ""}

    session_id = str(payload.get("session_id") or "")
    if payload.get("transcript_path") and _tail_transcript_hints(payload["transcript_path"]).get("withheld"):
        return {"spilled": False, "output": {}, "stdout": ""}
    spilled = book.spill_observation(
        text,
        tool_name=tool_name,
        session_id=session_id,
        threshold_chars=threshold,
    )
    if not spilled.get("spilled"):
        return {"spilled": False, "output": {}, "stdout": "", "reason": spilled.get("reason")}

    obs_id = spilled["handle"]
    line_count = text.count("\n") + 1
    signals = _extract_signal_lines(text)
    parts = [
        f"[Elephas Observation Archived] `{tool_name}` returned {spilled['original_chars']} chars "
        f"({line_count} lines), stored losslessly as `{obs_id}`."
    ]
    if signals:
        parts.append("Key signals: " + " | ".join(signals))
    parts.append(
        f'Call `expand_observation("{obs_id}", query="...")` anytime (including after /compact) '
        "to recover exact verbatim lines without re-running the tool."
    )
    msg = "\n".join(parts)
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": msg,
        }
    }
    return {
        "spilled": True,
        "obs_id": obs_id,
        "signals": signals,
        "record": spilled,
        "output": output,
        "stdout": json.dumps(output, ensure_ascii=False),
    }


def run_hook_cli(
    book,
    event: str,
    stdin_text: str,
    *,
    topic: str | None = None,
    budget: int = 1400,
    threshold: int = 4000,
    scope: str = "owner",
) -> str:
    payload = parse_hook_stdin(stdin_text)
    if not payload.get("cwd"):
        payload["cwd"] = os.getcwd()
    if event == "pre-compact":
        return handle_pre_compact(book, payload, topic=topic)["stdout"]
    if event == "post-compact":
        return handle_post_compact(book, payload, topic=topic, budget=budget, scope=scope)["stdout"]
    if event == "post-tool":
        return handle_post_tool(book, payload, threshold=threshold)["stdout"]
    raise ValueError(f"Unsupported hook event: {event}")
