# 给 Agent 接入 Elephas

[English](agents.md) · [Blackwell 运行环境](blackwell.zh-CN.md)

Agent 根据对话判断哪些内容以后还用得上，Elephas 负责保存依据并供下次检索。想让不同会话或不同客户端共用记忆，就让它们访问服务所在机器上的同一个数据库。

## 本地接入

在源码根目录执行 `uv tool install --python 3.12 ".[agent]"`。如果使用已有虚拟环境，可以执行 `python -m pip install ".[agent]"`。Codex 用下面的命令注册，随后开一个新会话：

```sh
codex mcp add elephas -- elephas mcp
```

其他支持 stdio MCP、采用 JSON 配置的客户端可以这样写：

```json
{
  "mcpServers": {
    "elephas": {
      "command": "elephas",
      "args": ["mcp"]
    }
  }
}
```

如果客户端找不到命令，把 `command` 换成安装后的可执行文件绝对路径。每个项目想单独存放时，使用 `["--db", "/path/to/project.sqlite", "mcp"]`。在同一台机器上运行 `elephas --db /path/to/project.sqlite serve` 即可人工核对同一份记忆。

原生 Windows Arm64 需要先准备 OpenSSL，再安装 Agent 依赖。[Windows Arm64 安装步骤](blackwell.zh-CN.md#rtx-spark-原生-windows)

## 平时怎么用

| 对话里发生的事 | 工具 | Agent 要做的判断 |
| --- | --- | --- |
| 用户说出以后还要遵守的决定或偏好 | `remember` | 提供标题、完整用户消息、保留条件和例外的原话，以及能定位会话和轮次的来源。返回的 `id` 标识这条记录。 |
| 用户改了主意 | `remember` | 把旧记录的 ID 填进 `replaces`。手里只有主题时，先查旧记录、核对是否确实在修改同一件事。 |
| 新会话问“之前怎么定的” | `recall` | 默认 `owner_only=true`，查当前有效的用户记录。逐项核对原话、上下文和来源。有历史时间要求时传 `as_of`。 |
| 用户追问“原来是什么” | `revisions` | 用记录 ID 作为 `receipt`，按时间顺序读出每次决定和出处。 |
| 客户端收到允许保存的图片附件 | `attach_image` | 传入标题、说明、来源和原始文件的 `image_base64`。例如 Telegram 适配层需要先取得相应附件的原始字节。 |
| 用户凭记忆找一张曾经发过的图 | `find_images` → `original_image` | 前者按描述返回候选，把候选 ID 作为后者的 `receipt`，取回原图核对后再回答。CPU 检索图注，GPU 也能检索画面内容。 |

临时要求、对别人的转述和用户明确说不用存的材料，留在当前会话。证据答不上来就说明缺少哪条原话。TUI、手机或 Telegram 是否能自动写入，取决于宿主有没有把允许保存的消息和附件交给这些工具。

## 从一次改口看到实际参数

比如用户先说“这期印刷版用 A4。”，Agent 调用 `remember` 后拿到了一个 ID。用户后来补充“印刷版改成 A5，PDF 还是 A4。”，第二次调用使用以下参数，其中 `replaces` 要换成第一次返回的真实 ID。

```json
{
  "title": "印刷版开本",
  "message": "印刷版改成 A5，PDF 还是 A4。",
  "quote": "印刷版改成 A5，PDF 还是 A4。",
  "source": "编辑会 / 第 3 条用户消息",
  "replaces": "<上次返回的记录 ID>"
}
```

开新会话后，Agent 用 `{"query": "印刷版开本", "owner_only": true}` 调用 `recall`，就能从当前记录回答“印刷版是 A5，PDF 仍是 A4”，并给出出处。在源码目录执行下面的命令，可以跑通同一场景的英文示例，观察两个 MCP 会话传回的原话和修订历史。

```sh
uv run --locked --extra agent python examples/agent_memory.py
```

## Agent 在工作站，模型和记忆在 Spark

在 Spark 的 GPU 环境安装 Elephas 的 `agent` 和 `models` 两组依赖。把下面的脚本保存为 Spark 上的 `~/.local/bin/elephas-agent`，替换成实际安装和模型目录，再执行 `chmod +x ~/.local/bin/elephas-agent`。标准输出用于 MCP 协议。[模型路径与 GPU 验收](blackwell.zh-CN.md)

```sh
#!/bin/sh
set -eu
export ELEPHAS_EMBED_DIR="/path/to/embed/74be9a95780080480b909a4ee4a1d3a70a63d09f"
export ELEPHAS_RERANK_DIR="/path/to/reranker/0f4b9b908e6ea0ae6669e9158672f899ef9fb307"
exec /path/to/venv/bin/elephas --db "$HOME/elephas.sqlite" mcp --gpu
```

在工作站的 Codex 配置中加入以下条目，把 `my-spark` 换成自己的 SSH 主机别名。启动超时留出了冷加载两套权重的时间。

```toml
[mcp_servers.elephas]
command = "ssh"
args = ["-T", "-o", "BatchMode=yes", "my-spark", ".local/bin/elephas-agent"]
startup_timeout_sec = 120
tool_timeout_sec = 180
```

如果 Agent 也在 Spark，直接使用本机的启动脚本即可。每个独立运行的 GPU MCP 进程都会加载一份模型；指向同一数据库文件的客户端共用其中的记录。

## 核对 Codex 对话原文

为某一个 MCP 进程设置 `ELEPHAS_TRANSCRIPT` 指向具体的 Codex rollout JSONL，就能启用第七个工具 `remember_from_turn`。它核对指定原话是否唯一出自用户消息，对选项框回答还会核对原问题。指定 `attachment` 序号可以从允许保存的那条消息里取出对应原图。也可以直接调用命令行：

```sh
elephas from-turn /path/to/rollout.jsonl --title "印刷版开本" --quote "印刷版改成 A5，PDF 还是 A4。"
```

记录使用对话中的时间戳，来源默认是文件名和行号。可以用 `--source` 换成适合分享的标签。导入范围由调用方显式指定的会话文件决定。

## 认知元数据与校准拒答（v0.3.0）

`recall` 与 `find_images` 返回的每条记录在保留原有字段的基础上，新增以下可供本地模型和前沿 Agent 直接判读的元数据：

- `recorded_at`：对应 `at` 的 ISO 8601 UTC 时间戳，避免模型误读 Unix 秒数。
- `status`：`"current"` 或 `"superseded"`（在 `include_history=true` 或 `as_of` 查看历史时明确标记已被替代的旧版本）。
- `match_mode`：`"gpu_rerank"`、`"gpu_multimodal"`、`"fts5"` 或 `"fingerprint"`。
- `relevance`：`"high"`、`"medium"`、`"low"` 或 `"lexical"`（CPU FTS5 模式）。
- `rerank_logit` / `cosine`：GPU 模式下的 Nemotron 原始打分。
- `cautions`：显式风险提示列表，如 `["superseded_revision"]`、`["reference_not_owner_decision"]`、`["low_confidence_match"]`。

在 GPU 模式下，Elephas 默认对全部文本候选（包括单条笔记库）运行 `Nemotron-3.5-Rerank-1B-NVFP4` 交叉编码重排（同时向下兼容 BF16 版用于 CPU 混合卸载），默认过滤低于 `ELEPHAS_RERANK_MIN_LOGIT`（NVFP4 默认 `-3.73`，BF16 默认 `-3.68`）的文本和低于 `ELEPHAS_IMAGE_MIN_COSINE`（`0.20`）的图像。若无候选过门限，工具返回空列表 `[]` 实现干净拒答；只有在明确想放宽排查时才传 `allow_low_confidence=true`（CLI 为 `--allow-low-confidence`）。

`remember` 现同时拦截用户“别记/不要存”口令与 `<heartbeat>`、`<automation...>`、`<system-reminder>`、`<environment_context>` 等系统自动化包装文本。

## 本地模型工作站 + DGX Spark 独立记忆面

当工作站显卡主要留给本地 LLM（vLLM / SGLang / llama.cpp）时，把 Elephas 放在 DGX Spark 上并通过 SSH MCP 或本地端口转发（`ssh -N -L 7341:127.0.0.1:7341 user@spark-host`）接入，即可在零占用推理卡显存的前提下，把跨会话长上下文压缩为当前轮真正需要的少量精准决定。可使用 `examples/check_agent_amplification.py` 复现三路长上下文对比。

若已部署 HTTP Spark RAG 服务，`elephas recall "<query>" --spark --scope owner --json` 支持 `--history` 和 `--allow-low-confidence`，并保留服务端返回的 `abstained`、`retrieval_confidence` 与 `epistemic_guidance` 字段。

## 面向 Claude Code、Codex、Antigravity 与本地模型的抗压缩工作流

Elephas v0.3.0 新增了一套专门减少 **Compacting 干扰** 与 **长上下文膨胀** 的工具链：

| MCP 工具 / CLI | 作用 |
| --- | --- |
| `remember(..., pinned=true)` / `elephas remember --pin` | 标记常驻硬约束；即使后续提问没点名关键词，`context_pack` 与 `resume` 也会在预算内带出。修订新版本自动继承 `pinned`。 |
| `context_pack(query, token_budget=1200)` / `elephas pack` | 把复合多约束提问拆分为子意图召回、附带 `CURRENT` 与 `SUPERSEDED` 对照、按 `token_budget` 装包并在 OOD 时干净拒答（`abstained=true`）。 |
| `checkpoint(topic, goal, next_step, rejected)` / `elephas checkpoint` | 在 `/compact` 或跨会话交接前保存目标、下一步与已否定死胡同（`rejected`）。 |
| `resume(task, topic, summary=...)` / `elephas resume` | 压缩后一键复原：整合最新 `checkpoint`、`context_pack`、匹配图片凭据，并对传入的 `summary` 做 `summary_audit` 自动抓出丢失规则与旧草案回退。 |

### Claude Code / Codex / Antigravity / 本地模型统一接入

如需自动化的 `PreCompact`、`SessionStart[compact]` 与 `PostToolUse`（`obs://` 大输出无损外置）Hooks，请直接参考[零摩擦抗压缩 Hooks 配置指南](hooks.zh-CN.md)并复制 `integrations/claude-code/settings.json`。

使用 `claude mcp add elephas -- uvx elephas-mcp`、`codex mcp add elephas -- uvx elephas-mcp`（或本机安装后的 `elephas mcp`） 或在 Antigravity / Cursor 的 MCP JSON 中指向同一份 SQLite（纯 CPU 零显存，或通过 SSH 指向 DGX Spark `--gpu`），即可跨 Agent 共享同一份零失真记忆面。对于 8k–16k 窗口的受限本地小模型，可将 `context_pack` / `resume` 的 `token_budget` 设为 `512`–`900`。
