# Zero-Friction Anti-Compaction Hooks (Claude Code & Codex)

[简体中文](hooks.zh-CN.md) · [Agent integration](agents.md) · [README](../README.md)

MCP tools give your agent explicit memory (`remember`, `context_pack`, `revert_memory`, `resume`, `spill_observation`, `expand_observation`). **Lifecycle hooks** close the loop automatically so you never have to remember to run `/compact` rituals by hand.

## 60-Second Claude Code Setup

1. Install Elephas (CPU-only, `0 VRAM`, works on any laptop):

```sh
uv tool install elephas-mcp
claude mcp add elephas -- elephas-mcp
```

2. Install hooks automatically with one safe, idempotent command (backs up existing `settings.json`, preserves all existing hooks/permissions, reversible via `--uninstall`):

```sh
# Project-scoped (.claude/settings.json) — add --global for ~/.claude/settings.json
elephas install claude-code --guide

# Verify SQLite schema, hook installation, and full end-to-end drift rescue (<20 ms)
elephas hook doctor
```

Or merge [`integrations/claude-code/settings.json`](../integrations/claude-code/settings.json) manually:

```json
{
  "hooks": {
    "PreCompact": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "elephas hook pre-compact"
          }
        ]
      }
    ],
    "SessionStart": [
      {
        "matcher": "compact|resume",
        "hooks": [
          {
            "type": "command",
            "command": "elephas hook post-compact --budget 1400"
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Bash|Read|Grep|WebFetch",
        "hooks": [
          {
            "type": "command",
            "command": "elephas hook post-tool --threshold 4000"
          }
        ]
      }
    ]
  }
}
```

> Tip: For a per-project SQLite database, add `--db .elephas/notebook.sqlite` right after `elephas`, e.g. `elephas --db .elephas/notebook.sqlite hook pre-compact`.

### What happens automatically

1. **`PreCompact`** (`elephas hook pre-compact`): reads the hook stdin JSON, snapshots an Elephas `checkpoint` (preserving prior rejected dead-ends and active goal), and prints all standing `pinned` rules to stdout so Claude Code keeps them intact inside the compaction summary.
2. **`SessionStart` (`matcher: "compact"`)** (`elephas hook post-compact`): runs `build_resume_pack` against the SQLite notebook, audits any compaction summary from the transcript for silent drops or superseded-draft regressions, and injects a compact, token-budgeted `hookSpecificOutput.additionalContext` brief. If the notebook is empty, it stays completely silent (`0` noise).
3. **`PostToolUse`** (`elephas hook post-tool --threshold 4000`): ignores short outputs and Elephas's own MCP calls, spills any tool output above `4000` chars verbatim into SQLite as a lossless `obs://<id>` handle, and hands Claude a 2-line reminder so it can call `expand_observation("obs://<id>", query="...")` even after multiple compactions.

## Codex / Antigravity / Local Qwen Setup

For Codex, install in one command (`elephas install codex --guide`, reversible via `--uninstall`), run `codex mcp add`, or copy [`integrations/codex/config.toml`](../integrations/codex/config.toml). Ready-to-drop recipes for Cursor (`integrations/cursor/mcp.json`) and Hermes (`integrations/hermes/README.md`) are also included:

```sh
codex mcp add elephas -- uvx elephas-mcp
```

Then add this short convention to your project's `AGENTS.md` / `CLAUDE.md`:

```markdown
- Pin hard architecture rules and exceptions via Elephas `remember(..., pinned=true)`.
- When reversing an experiment, call `revert_memory(receipt, reason=...)` instead of deleting history.
- Before long-session compaction, call `checkpoint(...)`; right after compaction or in a fresh session, call `resume(task, summary=...)` to verify zero constraint drift.
- For large tool logs, store via `spill_observation` and retrieve verbatim lines on demand via `expand_observation`.
```

## Verify Locally Without Touching Your Real Notebook

```sh
echo '{"session_id":"demo","cwd":"/tmp/my-app","trigger":"auto"}' | elephas --db /tmp/test-hooks.sqlite hook pre-compact
echo '{"session_id":"demo","cwd":"/tmp/my-app","source":"compact"}' | elephas --db /tmp/test-hooks.sqlite hook post-compact
```
