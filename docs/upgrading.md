# Upgrading to Elephas

## v0.9.0

Install the checked wheel in the environment that runs `elephas mcp`. Verify `elephas --version` and restart existing MCP clients. The [correction index](corrections.md) is created on first use. Existing notes, authorization checks and the remote Spark archive need no migration. To roll back, withdraw individual cues as needed and reinstall the previous wheel. Version 0.8 ignores the extra table.

## v0.8.0

Install with `uv tool install --upgrade 'elephas-mcp==0.8.0'`, verify `elephas --version` and restart existing MCP clients. Opening a notebook normally adds two checkpoint columns for optional Spark owner handles and an action digest. Old checkpoints keep their original IDs and have neither new binding. Save a new checkpoint to use [preflight](agents.md#match-a-specific-operation). Preflight opens existing notebooks read-only in the CLI. It cannot authorize or execute a tool.

No Spark data migration is required. When a checkpoint includes Spark receipts, configure `ELEPHAS_SPARK_URL` in the host process before resuming it. A missing or unreachable service withholds that plan. Optional [GPU replay](benchmarks/cuda-graphs.md) defaults to off.

## v0.7.0

Upgrade with `uv tool install --upgrade elephas-mcp`. Run `elephas --version` and reconnect existing MCP clients. When an older notebook opens, Elephas adds a column for optional checkpoint receipts. Existing checkpoints start with no dependencies. To protect a handoff, save a new checkpoint with explicit local rule IDs. Review any host logic that assumes a checkpoint always exists after saving one. An outdated checkpoint can now be withheld. [Version checks and Spark integration](agents.md#check-a-handoff-before-acting).

## v0.6.1

If a rapid install or uninstall stopped with `FileExistsError` on a `.bak.` file, update with `uv tool install --upgrade elephas-mcp`. Review the same command with `--dry-run` and retry it at the original scope. Existing backups remain valid. New backups have a unique suffix after the UTC timestamp. Use the path in the command output when restoring a file. No notebook migration is needed.

## v0.6.0

Update the CLI with `uv tool install --upgrade elephas-mcp`. Test `elephas rescue` in a terminal before reconnecting clients. Existing notebooks work in place. Run the installer in the same scope with `--dry-run --json` before applying it. Previously installed tool hooks keep running until removed. New installations require `--archive-tools` to retain large tool results. Configure the MCP client and hooks with the same database. See [hook setup](hooks.md).

The new Codex `--project` target is the project directory. Older builds always configured the user-level MCP server. Check the user-level configuration for a previous installation first. An existing manual MCP entry is preserved. Use `--uninstall` at the original scope to remove managed entries.

## Historical package rename

Version 0.2.0 was published under the **Fieldnote** name. Its tag and original
attachments remain unchanged historical artifacts. Version 0.2.1 is the first
release whose downloads use the Elephas branding already present on main.

| Surface | v0.2.0 | v0.2.1 |
| --- | --- | --- |
| Python distribution | `fieldnote-rag` | `elephas-mcp` |
| Python module / command | `fieldnote` | `elephas` |
| MCP launch command | `fieldnote mcp` | `elephas mcp` |
| Home override | `FIELDNOTE_HOME` | `ELEPHAS_HOME` |
| Default notebook directory | `~/.local/share/fieldnote` | `~/.local/share/elephas` |

Install v0.2.1 from its release archive and update your MCP client's executable
to `elephas`. If the client still has the old server entry, remove or disable
that entry so two servers do not advertise the same tools. For Codex, a default
new entry is `codex mcp add elephas -- elephas mcp`.

No notebook is moved, overwritten or deleted by the package update. To keep
using a prior notebook, explicitly pass its existing path:

```sh
elephas --db /absolute/path/to/existing/notebook.sqlite mcp
```

Back up the database with SQLite's backup API, or stop all writers before
copying it. Keep that backup and the old package until you have checked your
quotes, revision chains and original images through the new client. The two-
session example validates a temporary notebook, not your personal database.

## 中文

v0.2.0 的原始标签和附件保留 Fieldnote 名称；v0.2.1 才是统一为 Elephas
的发布包。安装后把 MCP 启动命令改为 `elephas mcp`，停用旧的 MCP 条目，
避免重复提供同名工具。程序不会自动搬迁或删除旧记忆库。要继续使用旧库，
显式传入 `elephas --db /旧库的绝对路径/notebook.sqlite mcp`；先做 SQLite
备份，再通过客户端核对原话、修订链和图片原件。
