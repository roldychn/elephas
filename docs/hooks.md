# Restore memory after a context reset

[简体中文](hooks.zh-CN.md) · [Agent tools](agents.md) · [Benchmark and limits](benchmarks/recovery.md)

Use **one** setup path per client. The tools require Python 3.11+ and SQLite FTS5. Install [uv](https://docs.astral.sh/uv/) and run `uv tool install --upgrade elephas-mcp`. Make sure the host can find `elephas` and `uvx` on PATH. Restart the client after changing its configuration.

## Codex

```sh
elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide --dry-run --json
elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide
codex mcp get elephas
elephas --db .elephas/notebook.sqlite hook doctor
```

This creates a managed block in the project's `.codex/config.toml` and a short guide in `AGENTS.md`. Review the commands in a trusted project and check `/hooks` in a host that supports [Codex hooks](https://developers.openai.com/codex/hooks). Local trust settings and client versions determine what runs. For MCP tools alone, leave out `--hooks`. Without `--project`, the target is `$CODEX_HOME/config.toml` or `~/.codex/config.toml`. The guide goes in the current working directory.

If you already used `codex mcp add`, an equivalent unmanaged entry stays yours. A different database or command requires reconciling the existing entry first. Avoid simultaneous user and project entries for the same notebook. Use `--config PATH` for a custom target.

## Claude Code

```sh
claude mcp add elephas -- uvx elephas-mcp --db "$PWD/.elephas/notebook.sqlite"
elephas install claude-code --db .elephas/notebook.sqlite --guide
elephas --db .elephas/notebook.sqlite hook doctor
```

The first command uses a POSIX shell. On Windows, substitute an absolute path. The second command manages project `.claude/settings.json` and `CLAUDE.md`. Use `--global` for the corresponding user-level settings and guide. Inspect [Claude Code hook settings](https://code.claude.com/docs/en/hooks) before trusting a shared checkout.

## Test the handoff

1. Tell the agent to remember an explicit rule with `remember(..., pinned=true)`. Change the rule using `remember(..., replaces=receipt)`.
2. Compact a test session. `PreCompact` saves a checkpoint. Its stdout is diagnostic. `SessionStart` on compact or resume returns a short brief as `additionalContext`. A transcript summary is optional. Elephas only reports literal drift when summary text is available.
3. Ask for the current rule and its source. Inspect the hook log in the host. Doctor inspects files and exercises isolated Python handlers. It cannot prove the host has approved a hook or executed it.

For Cursor, Windsurf, Cline, Hermes, Antigravity or a local model with an MCP host, register `uvx elephas-mcp` and use [explicit checkpoint and resume calls](agents.md). Client lifecycle support varies.

## Storage and removal

- The default notebook is shared across processes using the same Elephas home. Keep one private database per trust boundary. Never commit a notebook, settings backups, transcripts or absolute machine-specific paths. A configured MCP client can read this notebook and may send returned quotes to its model.
- Checkpoints may contain the latest prompt and the next step. A bounded scan examines at most the last 512 KiB and 120 lines. Explicit non-retention cues are best-effort. Disable hooks for private sessions.
- Tool output archiving requires `--archive-tools`. This can retain secrets in plaintext. The hook stores the extracted text, including whitespace, for supported outputs above 4,000 characters and up to 2 MiB. The newest 5,000 observations are retained. It adds a pointer to host context. For actual replacement of old tool outputs in your own message list use `fold_observations`. Structured tool data stays untouched there.
- Re-run the same installer with `--uninstall --guide` and the original scope. Backups use `.bak.<timestamp>`. Claude's separately registered server can be removed with `claude mcp remove elephas`. The notebook remains on disk.
