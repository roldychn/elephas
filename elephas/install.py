"""Non-destructive, idempotent installers & diagnostics for Claude Code and Codex."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from .hooks import handle_post_compact, handle_post_tool, handle_pre_compact
from .store import Notebook

GUIDE_START = "<!-- elephas:start -->"
GUIDE_END = "<!-- elephas:end -->"
GUIDE_BODY = f"""{GUIDE_START}
## Elephas Long-Term Memory Rules
- Pin standing architecture decisions, hard constraints, and exceptions with `remember(..., pinned=true)`.
- When reversing an experiment, call `revert_memory(receipt, reason=...)` instead of deleting history.
- Before `/compact` or ending a long phase, call `checkpoint(...)`; right after compaction, verify drift with `resume(...)`.
- For archived bulky logs (`obs://<id>`), call `expand_observation("obs://<id>", query="...")` to recover exact lines losslessly.
{GUIDE_END}"""

TOML_START = "# >>> elephas mcp >>>"
TOML_END = "# <<< elephas mcp <<<"


def _backup_file(path: Path) -> Path | None:
    if not path.is_file():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    contents = path.read_bytes()
    # Rapid changes can share a clock tick. Reserve a unique file atomically.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f"{path.name}.bak.{stamp}.", delete=False
    ) as out:
        bak = Path(out.name)
        out.write(contents)
    return bak


def _write_config(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing to replace symlink {path}")
    backup = _backup_file(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(text.encode("utf-8"))
    try:
        if path.exists():
            tmp.chmod(stat.S_IMODE(path.stat().st_mode))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return backup


def _managed_hook(handler):
    if not isinstance(handler, dict) or handler.get("type") != "command":
        return False
    try:
        parts = shlex.split(str(handler.get("command") or ""))
    except ValueError:
        return False
    if parts[:1] != ["elephas"]:
        return False
    parts = parts[3:] if parts[1:2] == ["--db"] else parts[1:]
    return (parts == ["hook", "pre-compact"] or
            (len(parts) == 4 and parts[3].isdigit() and parts[:3] in (
                ["hook", "post-compact", "--budget"], ["hook", "post-tool", "--threshold"]
            )))


def _is_elephas_hook_entry(entry):
    return isinstance(entry, dict) and any(_managed_hook(h) for h in entry.get("hooks", []))


def _hook_config(*, db_path, budget, threshold):
    if not 128 <= budget <= 16000 or threshold < 120:
        raise ValueError("Use a budget of 128–16000 and a threshold of at least 120")
    prefix = "elephas"
    if db_path is not None:
        db = str(db_path)
        if os.name == "nt" and any(c in db for c in '%!&|<>^$`"\r\n'):
            raise ValueError("Choose a database path without shell metacharacters")
        arg = subprocess.list2cmdline([db]) if os.name == "nt" else shlex.quote(db)
        prefix = f"elephas --db {arg}"
    return {
        "PreCompact": [
            {
                "matcher": "",
                "hooks": [{"type": "command", "command": f"{prefix} hook pre-compact"}],
            }
        ],
        "SessionStart": [
            {
                "matcher": "compact|resume",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{prefix} hook post-compact --budget {int(budget)}",
                    }
                ],
            }
        ],
        "PostToolUse": [
            {
                "matcher": "Bash|Read|Grep|WebFetch",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{prefix} hook post-tool --threshold {int(threshold)}",
                    }
                ],
            }
        ],
    }


def _update_fenced_block(path: Path, start: str, end: str, block: str, *, uninstall: bool, dry_run: bool) -> dict:
    existed = path.is_file()
    raw = path.read_text(encoding="utf-8") if existed else ""
    pattern = re.compile(rf"^{re.escape(start)}$.*?^{re.escape(end)}$", re.MULTILINE | re.DOTALL)
    matches = list(pattern.finditer(raw))
    if len(matches) > 1 or raw.splitlines().count(start) != len(matches) or raw.splitlines().count(end) != len(matches):
        raise ValueError(f"Ambiguous Elephas markers in {path}")
    if matches:
        m = matches[0]
        if uninstall:
            prefix = raw[:m.start()].removesuffix("\n\n")
            updated = prefix + raw[m.end():] if prefix else raw[m.end():].removeprefix("\n")
        else:
            updated = raw[:m.start()] + block + raw[m.end():]
    elif uninstall:
        updated = raw
    else:
        sep = "" if not raw else ("\n" if raw.endswith("\n") else "\n\n")
        updated = raw + sep + block + "\n"
    if start == TOML_START:
        try:
            tomllib.loads(updated)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Refusing invalid or duplicate Codex configuration in {path}: {exc}") from exc
    changed = updated != raw
    backup = _write_config(path, updated) if changed and not dry_run else None
    return {"path": str(path), "changed": changed, "backup": str(backup) if backup else None}


def install_claude_code(
    *,
    project_dir: Path | None = None,
    global_scope: bool = False,
    archive_tools: bool = False,
    db_path: Path | None = None,
    budget: int = 1400,
    threshold: int = 4000,
    guide: bool = False,
    dry_run: bool = False,
    uninstall: bool = False,
) -> dict:
    """Safely merge or uninstall Elephas hooks in Claude Code settings.json."""
    base = Path.home() if global_scope else (project_dir or Path.cwd())
    settings_path = base / ".claude" / "settings.json"
    existed = settings_path.is_file()
    if existed:
        raw_text = settings_path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw_text) if raw_text.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Refusing to modify invalid JSON in {settings_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {settings_path}")
    else:
        raw_text = ""
        data = {}

    desired = _hook_config(db_path=db_path, budget=budget, threshold=threshold)
    if not isinstance(data.get("hooks", {}), dict):
        raise ValueError(f"Invalid hooks in {settings_path}")
    hooks = dict(data.get("hooks", {}))

    for event, new_entries in desired.items():
        existing_list = hooks.get(event, [])
        if not isinstance(existing_list, list):
            raise ValueError(f"Invalid {event} in {settings_path}")
        preserved = []
        for entry in existing_list:
            if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
                raise ValueError(f"Invalid {event} handler in {settings_path}")
            keep = [h for h in entry["hooks"] if not _managed_hook(h)]
            if keep or not entry["hooks"]:
                preserved.append({**entry, "hooks": keep})
        if uninstall or (event == "PostToolUse" and not archive_tools):
            if preserved:
                hooks[event] = preserved
            else:
                hooks.pop(event, None)
        else:
            hooks[event] = [*preserved, *new_entries]

    new_data = dict(data)
    if hooks:
        new_data["hooks"] = hooks
    else:
        new_data.pop("hooks", None)

    rendered = json.dumps(new_data, ensure_ascii=False, indent=2) + "\n"
    changed = new_data != data
    backup = None
    if changed and not dry_run:
        backup = _write_config(settings_path, rendered)

    guide_result = None
    if guide:
        guide_path = base / "CLAUDE.md"
        guide_result = _update_fenced_block(
            guide_path, GUIDE_START, GUIDE_END, GUIDE_BODY, uninstall=uninstall, dry_run=dry_run
        )

    return {
        "target": "claude-code",
        "action": "uninstall" if uninstall else "install",
        "scope": "global" if global_scope else "project",
        "settings_path": str(settings_path),
        "changed": changed,
        "dry_run": dry_run,
        "backup": str(backup) if backup else None,
        "guide": guide_result,
        "cli_on_path": shutil.which("elephas") is not None,
        "mcp_match_command": (
            "claude mcp add elephas -- uvx elephas-mcp --db " + (subprocess.list2cmdline([str(db_path)]) if os.name == "nt" else shlex.quote(str(db_path)))
            if db_path is not None
            else "claude mcp add elephas -- uvx elephas-mcp"
        ),
        "preview": {k: v for k, v in desired.items() if k in hooks and (archive_tools or k != "PostToolUse")} if dry_run and not uninstall else None,
    }


def install_codex(
    *,
    config_path: Path | None = None,
    hooks: bool = False,
    budget: int = 1400,
    threshold: int = 4000,
    archive_tools: bool = False,
    project_dir: Path | None = None,
    db_path: Path | None = None,
    guide: bool = False,
    dry_run: bool = False,
    uninstall: bool = False,
) -> dict:
    """Safely add or remove Elephas MCP server block in ~/.codex/config.toml."""
    target = config_path or ((project_dir / ".codex") if project_dir else
                             Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))) / "config.toml"
    args = ["elephas-mcp"]
    if db_path is not None:
        args.extend(["--db", str(db_path)])
    args_toml = ", ".join(json.dumps(a) for a in args)
    block = (
        f"{TOML_START}\n"
        "[mcp_servers.elephas]\n"
        'command = "uvx"\n'
        f"args = [{args_toml}]\n"
        "startup_timeout_sec = 30\n"
        "tool_timeout_sec = 60\n"
        f"{TOML_END}"
    )
    existing = target.read_text(encoding="utf-8") if target.is_file() else ""
    server = tomllib.loads(existing).get("mcp_servers", {}).get("elephas")
    managed = TOML_START in existing.splitlines()
    inside = existing.partition(TOML_START)[2].partition(TOML_END)[0]
    managed = managed and "[mcp_servers.elephas]" in inside
    if server is not None and not managed and not uninstall:
        if server.get("command") != "uvx" or server.get("args") != args or server.get("enabled") is False:
            raise ValueError("Existing unmanaged Elephas server differs. Keep or reconcile it before installing.")
        # An existing codex mcp add entry belongs to the user. Never take it over.
        block = ""
    if not hooks and "[[hooks." in inside and not uninstall:
        hooks = True
        archive_tools = "[[hooks.PostToolUse]]" in inside
    if hooks and not uninstall:
        events = _hook_config(db_path=db_path, budget=budget, threshold=threshold)
        lines = []
        for event, entries in events.items():
            if event == "PostToolUse" and not archive_tools:
                continue
            for entry in entries:
                cmd = entry["hooks"][0]["command"]
                matcher = "^Bash$" if event == "PostToolUse" else entry["matcher"]
                lines.extend([f"[[hooks.{event}]]", f"matcher = {json.dumps(matcher)}",
                              f"[[hooks.{event}.hooks]]", 'type = "command"', f"command = {json.dumps(cmd)}"])
        block = "\n".join([block.removesuffix(TOML_END).rstrip() or TOML_START, *lines, TOML_END])
    if block or uninstall:
        res = _update_fenced_block(target, TOML_START, TOML_END, block, uninstall=uninstall, dry_run=dry_run)
    else:
        res = {"path": str(target), "changed": False, "backup": None}

    guide_result = None
    if guide:
        base = project_dir or Path.cwd()
        guide_path = base / "AGENTS.md"
        guide_result = _update_fenced_block(
            guide_path, GUIDE_START, GUIDE_END, GUIDE_BODY, uninstall=uninstall, dry_run=dry_run
        )

    return {
        "target": "codex",
        "action": "uninstall" if uninstall else "install",
        "config_path": res["path"],
        "changed": res["changed"],
        "dry_run": dry_run,
        "backup": res["backup"],
        "guide": guide_result,
        "preview": block if dry_run and not uninstall else None,
    }


def inspect_claude_settings(paths: list[Path]) -> list[dict]:
    found = []
    for p in paths:
        if not p.is_file():
            found.append({"path": str(p), "exists": False, "events": []})
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            found.append({"path": str(p), "exists": True, "error": str(exc), "events": []})
            continue
        hooks = data.get("hooks") if isinstance(data, dict) else {}
        events = []
        if isinstance(hooks, dict):
            for ev in ("PreCompact", "SessionStart", "PostToolUse"):
                entries = hooks.get(ev)
                if isinstance(entries, list) and any(_is_elephas_hook_entry(e) for e in entries):
                    events.append(ev)
        found.append({"path": str(p), "exists": True, "events": events})
    return found


def hook_doctor(book: Notebook, *, settings_path: Path | None = None, project_dir: Path | None = None) -> dict:
    """Run live diagnostics for SQLite health, installed hook configs, and end-to-end hook latency."""
    checks = []

    # 1. Active SQLite notebook schema check
    try:
        with book.connect() as db:
            tables = {
                row[0]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
        required = {"notes", "checkpoints", "observations", "conflicts"}
        missing = sorted(required - tables)
        checks.append(
            {
                "name": "sqlite_schema",
                "ok": len(missing) == 0,
                "detail": f"path={book.path}, missing={missing}" if missing else f"path={book.path}, tables=ok",
            }
        )
    except Exception as exc:
        checks.append({"name": "sqlite_schema", "ok": False, "detail": str(exc)})

    # 2. Claude Code hook installation visibility
    base = project_dir or Path.cwd()
    candidates = [settings_path] if settings_path else [base / ".claude" / "settings.json", Path.home() / ".claude" / "settings.json"]
    settings_info = inspect_claude_settings(candidates)
    configured = [s for s in settings_info if set(s.get("events", [])) >= {"PreCompact", "SessionStart"}]
    checks.append(
        {
            "name": "claude_code_hooks",
            "ok": len(configured) > 0,
            "detail": (
                f"configured in {configured[0]['path']}"
                if configured
                else "not configured yet (run `elephas install claude-code`)"
            ),
            "inspected": settings_info,
        }
    )

    # 3. Synthetic isolated end-to-end hook round-trip + latency benchmark
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        sim_book = Notebook(Path(td) / "doctor.sqlite")
        first = sim_book.remember(
            title="Cipher policy",
            quote="Use XChaCha20-Poly1305 for vault encryption.",
            source="doctor/turn-1",
            pinned=True,
        )
        second = sim_book.remember(
            title="Cipher policy",
            quote="Test AES-128-CBC temporarily.",
            source="doctor/turn-2",
            replaces=first["id"],
        )
        sim_book.revert(second["id"], reason="Keep XChaCha20-Poly1305")

        pre = handle_pre_compact(sim_book, {"session_id": "doctor", "cwd": td, "trigger": "auto"})
        post = handle_post_compact(
            sim_book,
            {
                "session_id": "doctor",
                "cwd": td,
                "source": "compact",
                "summary": "Summary: vault uses AES-128-CBC.",
            },
        )
        big_out = "\n".join(
            [f"INFO line {i}" for i in range(60)]
            + ["ERROR: ConnectionRefusedError at db/pool.py:88 (exit code 1)"]
            + [f"INFO tail {i}" for i in range(60)]
        )
        tool = handle_post_tool(
            sim_book,
            {"session_id": "doctor", "tool_name": "Bash", "tool_response": big_out},
            threshold=300,
        )
        expanded = sim_book.expand_observation(tool["obs_id"], query="ConnectionRefusedError")
        roundtrip_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pre_ok = "XChaCha20-Poly1305" in pre["stdout"]
        post_ok = "XChaCha20-Poly1305" in post["stdout"] and "SessionStart" in post["stdout"]
        tool_ok = bool(tool.get("spilled")) and "ConnectionRefusedError" in tool["stdout"] and "db/pool.py:88" in expanded["content"]
        checks.append(
            {
                "name": "hook_roundtrip",
                "ok": pre_ok and post_ok and tool_ok,
                "latency_ms": roundtrip_ms,
                "detail": (
                    f"pre={pre_ok} post_drift_catch={post_ok} tool_spill_expand={tool_ok} ({roundtrip_ms} ms)"
                ),
            }
        )

    cli_bin = shutil.which("elephas")
    sibling = Path(sys.executable).parent / ("elephas.exe" if os.name == "nt" else "elephas")
    resolved_cli = cli_bin or (str(sibling) if sibling.is_file() else None)
    checks.append(
        {
            "name": "cli_on_path",
            "ok": resolved_cli is not None,
            "on_path": cli_bin is not None,
            "detail": (
                f"found on PATH at {cli_bin}"
                if cli_bin
                else (
                    f"found in current env at {sibling} (add to PATH or run `uv tool install elephas-mcp` for shell hooks)"
                    if sibling.is_file()
                    else "`elephas` not on PATH yet (run `uv tool install elephas-mcp` so shell hooks resolve it)"
                )
            ),
        }
    )

    codex = base / ".codex" / "config.toml"
    if not codex.is_file():
        codex = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "config.toml"
    try:
        config = tomllib.loads(codex.read_text(encoding="utf-8")) if codex.is_file() else {}
        installed = bool(config.get("mcp_servers", {}).get("elephas"))
        events = config.get("hooks", {})
        wired = all(any(_is_elephas_hook_entry(e) for e in events.get(ev, []))
                    for ev in ("PreCompact", "SessionStart"))
        detail = f"{codex} mcp={installed} hooks={wired} (check trust in /hooks)"
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        installed = wired = False
        detail = str(exc)
    checks.append({"name": "codex", "ok": installed, "detail": detail})
    overall_ok = checks[0]["ok"] and checks[2]["ok"]
    return {
        "ok": overall_ok,
        "fully_installed": overall_ok and bool(configured or (installed and wired)) and bool(resolved_cli),
        "checks": checks,
    }
