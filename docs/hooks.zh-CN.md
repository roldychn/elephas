# 零摩擦抗压缩 Hooks 配置指南（Claude Code & Codex）

[English](hooks.md) · [Agent 接入文档](agents.zh-CN.md) · [README](../README.zh-CN.md)

MCP 工具让 Agent 具备显式记忆能力（`remember`、`context_pack`、`revert_memory`、`resume`、`spill_observation`、`expand_observation`）；配合 **生命周期 Hooks**，无需手工记着在 `/compact` 前后调用工具，整套抗压缩闭环全自动运行。

## 60 秒接入 Claude Code

1. 安装 Elephas（纯 CPU、`0 VRAM`，任意笔记本即可运行）：

```sh
uv tool install elephas-mcp
claude mcp add elephas -- elephas-mcp
```

2. 一行自动安装并自检（写前自动备份原有 `settings.json`、保留你已有的全部 Hooks 与权限、支持 `--uninstall` 无痕卸载）：

```sh
# 项目级（.claude/settings.json），加 --global 写入 ~/.claude/settings.json
elephas install claude-code --guide

# 一键自检数据库、Hook 配置与全闭环演练（~14 ms）
elephas hook doctor
```

也可以手动合并 [`integrations/claude-code/settings.json`](../integrations/claude-code/settings.json)：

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

> 提示：如需按项目隔离数据库，在 `elephas` 后加上 `--db .elephas/notebook.sqlite` 即可。

### 自动闭环原理

1. **`PreCompact`**（`elephas hook pre-compact`）：读取 Claude Code 的 stdin JSON，在压缩前自动保存 Elephas `checkpoint`（保留既有已否定死胡同 `rejected` 与当前目标），并把所有常驻 `pinned` 硬约束输出到 stdout，提醒压缩器不得丢弃。
2. **`SessionStart`（`matcher: "compact"`）**（`elephas hook post-compact`）：压缩完成后立即运行 `build_resume_pack`，拿最新核验记忆审计压缩摘要（拦截回退到旧草案或漏掉硬约束），以标准 `hookSpecificOutput.additionalContext` JSON 注入精简恢复简报。空库静默不注入任何噪音。
3. **`PostToolUse`**（`elephas hook post-tool --threshold 4000`）：短输出与 Elephas 自身 MCP 调用直接跳过；超过 `4000` 字符的命令/文件/网页输出自动无损归档为 `obs://<id>` 句柄，并在上下文留下一句轻量提示，哪怕经历多轮 `/compact` 仍可随时用 `expand_observation("obs://<id>", query="...")` 精确展开原文。

## Codex / Antigravity / 本地 Qwen 接入

Codex 支持一键安装（`elephas install codex --guide`，可用 `--uninstall` 无痕撤销）或 `codex mcp add`；同时提供 Cursor（`integrations/cursor/mcp.json`）与 Hermes（`integrations/hermes/README.md`）配置配方：

```sh
codex mcp add elephas -- uvx elephas-mcp
```

在项目 `AGENTS.md` / `CLAUDE.md` 中加入 4 条轻量约定即可跨会话自动生效：

```markdown
- 关键架构决策、硬约束与例外条件使用 Elephas `remember(..., pinned=true)` 落盘。
- 回滚实验决策时调用 `revert_memory(receipt, reason=...)`，不删历史证据链。
- 长会话压缩前调用 `checkpoint(...)`；压缩后或新会话开场调用 `resume(task, summary=...)` 做漂移审计。
- 大体量终端日志/报错通过 `spill_observation` 外置，需要细节时按 `expand_observation` 原样钻取。
```
