# 压缩后恢复项目决定

[English](hooks.md) · [Agent 工具](agents.zh-CN.md) · [逐题评测](benchmarks/recovery.md)

每个客户端选一种接入方式即可。需要 Python 3.11 以上、SQLite FTS5 和 [uv](https://docs.astral.sh/uv/)。先运行 `uv tool install --upgrade elephas-mcp`，确认客户端能在 PATH 找到 `elephas` 和 `uvx`。修改配置后重启客户端。

## Codex

```sh
elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide --dry-run --json
elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide
codex mcp get elephas
elephas --db .elephas/notebook.sqlite hook doctor
```

这会在项目的 `.codex/config.toml` 和 `AGENTS.md` 写入可移除的配置块。先检查命令，再在可信项目里通过 `/hooks` 确认 [Codex hook](https://developers.openai.com/codex/hooks)已获准。只用 MCP 时省去 `--hooks`。不带 `--project` 时，安装器使用 `$CODEX_HOME/config.toml` 或 `~/.codex/config.toml`，指南仍放在当前目录。也可用 `--config PATH` 指定文件。

如果之前执行过 `codex mcp add`，安装器会保留等价的手工配置。命令或数据库不一致时先核对旧配置。避免在用户和项目两层重复注册。

## Claude Code

```sh
claude mcp add elephas -- uvx elephas-mcp --db "$PWD/.elephas/notebook.sqlite"
elephas install claude-code --db .elephas/notebook.sqlite --guide
elephas --db .elephas/notebook.sqlite hook doctor
```

首行适用于 POSIX shell。Windows 下请替换成绝对路径。安装器默认管理 `.claude/settings.json` 和 `CLAUDE.md`。加 `--global` 可使用用户目录。共享仓库中的 [Claude Code hook](https://code.claude.com/docs/en/hooks)应先检查再启用。

## 验证恢复

1. 让 Agent 用 `remember(..., pinned=true)` 保存一条明确的要求，再用 `remember(..., replaces=receipt)` 记录更正。
2. 压缩测试会话。`PreCompact` 保存 checkpoint，标准输出可用于诊断。`SessionStart` 在压缩后或恢复会话时通过 `additionalContext` 返回精简摘要。只有拿到摘要文本时，才会检查摘要里的旧值和遗漏。
3. 让 Agent 引用当前规则和来源。请在宿主里核对 hook 日志。Doctor 能检查文件并在临时数据库测试处理函数，无法证明宿主已经授权和执行。

Cursor、Windsurf、Cline、Hermes、Antigravity 及支持 MCP 的本地模型宿主可以注册 `uvx elephas-mcp`，再[显式调用 checkpoint 和 resume](agents.zh-CN.md)。自动化能力取决于客户端。

## 存储与卸载

- 默认数据库由使用同一 Elephas 目录的进程共享。不同信任范围使用不同的私有库。不要提交数据库、备份、对话或机器上的绝对路径。MCP 客户端能读取库内记录，也可能将原话发给模型。
- checkpoint 可能包含最近的用户请求和下一步。最多扫描最后 512 KiB 的 120 行。拒绝留存的措辞只能尽力识别，私密会话请停用 hook。
- 只有显式传入 `--archive-tools` 才安装工具输出归档 hook。它可能明文保存敏感内容。默认只接收超过 4,000 个字符、最多 2 MiB 的提取文本，保留原有空白和最近 5,000 条记录。hook 会返回一条可查回原文的引用。自己管理消息列表时，可用 `fold_observations` 替换旧工具文本，保留结构化消息。
- 在原安装命令中加入 `--uninstall --guide` 并保持相同范围。备份文件以 `.bak.<时间戳>` 结尾。Claude 单独注册的服务用 `claude mcp remove elephas` 移除。数据库会保留。
