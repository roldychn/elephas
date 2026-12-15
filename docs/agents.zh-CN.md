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

## 执行前复核交接

两个会话使用同一份本地笔记本。下例中的 `$RULE_ID` 取自该库的 `remember` 返回值。

```sh
elephas --db project.sqlite checkpoint --topic logs --goal "核对归档方案" --receipt "$RULE_ID"
elephas --db project.sqlite resume logs --topic logs --json
elephas --db project.sqlite verify "$RULE_ID"
```

每条依赖用一次 `--receipt`，最多 50 条。MCP 对应 `checkpoint(..., receipts=[...])` 和 `check_revisions(receipts=[...])`。无关笔记更新不影响任务。若依赖被取代、撤回、存在争议或不可用，`resume` 会隐藏旧计划，返回 `checkpoint: null` 与 `revision_check.ok: false`。根据 `revision_check.items` 复查现行原文，再保存新计划。未指定依赖时 `revision_check` 为空。

`verify` 输出 JSON，退出码 0 表示版本核验通过，2 表示需要复核。遇到任何非零退出码先停止操作。检查仅代表当时的记录状态。真正执行前，宿主仍要核对最新用户指令、目标和参数。

已有兼容的 Spark RAG 服务时，将 `ELEPHAS_SPARK_URL` 指向可信服务，用 `elephas recall "查询内容" --spark --scope owner --json` 定位用户原话。执行 `elephas verify --spark "$OWNER_RECEIPT" --summary-file -` 可从标准输入读取交接摘要。去掉文件参数只查版本。只有记录 ID 和查询版本关系的选项发往服务端，摘要留在本机，结果不回显原文。原话缺失、依赖上下文或出现冲突时仍需人工核对。Spark 收据与本地 SQLite 收据分开使用，无需迁移存量记忆。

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

为某一个 MCP 进程设置 `ELEPHAS_TRANSCRIPT` 指向具体的 Codex rollout JSONL，就能启用额外的工具 `remember_from_turn`。它核对指定原话是否唯一出自用户消息，对选项框回答还会核对原问题。指定 `attachment` 序号可以从允许保存的那条消息里取出对应原图。也可以直接调用命令行：

```sh
elephas from-turn /path/to/rollout.jsonl --title "印刷版开本" --quote "印刷版改成 A5，PDF 还是 A4。"
```

记录使用对话中的时间戳，来源默认是文件名和行号。可以用 `--source` 换成适合分享的标签。导入范围由调用方显式指定的会话文件决定。

## 如何判断检索结果是否可信

`recall` 与 `find_images` 返回的每条记录都包含以下字段，方便 Agent 判断结果是否适用。

- `recorded_at`：对应 `at` 的 ISO 8601 UTC 时间戳，避免模型误读 Unix 秒数。
- `status`：`"current"` 或 `"superseded"`（在 `include_history=true` 或 `as_of` 查看历史时明确标记已被替代的旧版本）。
- `match_mode`：`"gpu_rerank"`、`"gpu_multimodal"`、`"fts5"` 或 `"fingerprint"`。
- `relevance`：`"high"`、`"medium"`、`"low"` 或 `"lexical"`（CPU FTS5 模式）。
- `rerank_logit` / `cosine`：GPU 模式下的 Nemotron 原始打分。
- `cautions`：显式风险提示列表，如 `["superseded_revision"]`、`["reference_not_owner_decision"]`、`["low_confidence_match"]`。

GPU 模式默认用 `Nemotron-3.5-Rerank-1B-NVFP4` 作为 reranker，即使只有一条候选也会打分。需要 CPU offload 时可以用 BF16 版。Elephas 会过滤低于 `ELEPHAS_RERANK_MIN_LOGIT`（NVFP4 默认 `-3.73`，BF16 默认 `-3.68`）的文本和低于 `ELEPHAS_IMAGE_MIN_COSINE`（`0.20`）的图像。如果没有候选达到阈值，工具返回空列表 `[]`。只有排查问题时才建议传 `allow_low_confidence=true`（CLI 为 `--allow-low-confidence`）。

`remember` 现同时拦截用户“别记”“不要存”等要求与 `<heartbeat>`、`<automation...>`、`<system-reminder>`、`<environment_context>` 等系统自动化包装文本。

## 把检索放到 DGX Spark 上

如果工作站 GPU 正在跑本地 LLM，可以把 Elephas 放到 DGX Spark，通过 SSH 启动 MCP server。这样检索模型就不占用工作站的显存。需要查看网页时，用 `ssh -N -L 7341:127.0.0.1:7341 user@spark-host` 转发端口。可使用 `examples/check_agent_amplification.py` 复现三路长上下文对比。

若已部署 HTTP Spark RAG 服务，`elephas recall "<query>" --spark --scope owner --json` 支持 `--history` 和 `--allow-low-confidence`，并保留服务端返回的 `abstained`、`retrieval_confidence` 与 `epistemic_guidance` 字段。

## 对话压缩后如何恢复任务

调用 `resume` 时传入摘要，检查 `summary_audit.needs_review`。如果前后措辞接近，Elephas 可以提示核对动作语义分组变化（例如 `archive`/`保留` 变成 `delete`/`删除`、`send` 变成 `skip`，或同一对象上换成未映射的新动词）、否定词、数量上下限、时间单位、频率和例外条件的变化；同组近义动词改写（如 `delete` → `remove`、`保留` → `保存`）则保持静默。每条提示都附有 `changed_qualifiers`、原话和来源。大幅改写、跨语言转述或主语变化可能漏报，而同一对象上换成未映射的近义动词也可能触发保守复核提示。只取简报用 `brief_only=true`，超出预算的记录可在完整结果的 `context_pack.deferred` 中查看。

| MCP 工具 / CLI | 作用 |
| --- | --- |
| `remember(..., pinned=true)` / `elephas remember --pin` | 置顶重要规则。即使提问没带关键词，`context_pack` 和 `resume` 也会优先为原话预留 token。修订新版本自动继承 `pinned`。 |
| `context_pack(query, token_budget=1200)` / `elephas pack` | 把复杂问题拆开检索，按 token 预算返回当前规则和可容纳的历史版本。没有匹配证据时返回 `abstained=true`。 |
| `checkpoint(topic, goal, next_step, rejected)` / `elephas checkpoint` | 在 `/compact` 或跨会话交接前保存目标、下一步与已排除的方案（`rejected`）。 |
| `resume(task, topic, summary=...)` / `elephas resume` | 合并最新的 `checkpoint`、相关原话和图片引用。传入 `summary` 时，还会核对摘要有没有漏掉规则或沿用旧值。 |

### Claude Code / Codex / Antigravity / 本地模型统一接入

按[配置指南](hooks.zh-CN.md)安装 Codex 或 Claude Code 的 hook。工具输出可能包含隐私内容，只有启用 `--archive-tools` 才会安装自动归档 hook。其他 MCP 客户端可显式调用上述工具。

小窗口可先用 `resume(task="...", token_budget=512, brief_only=true)`，只取精简文本。完整结果里的 `deferred` 会列出放不下的证据，`fetch_evidence` 可取回原话。字面匹配可能漏掉跨语言表达、否定和单位变化。遇到 `contested_belief` 时先核对双方来源，避免将冲突当作定论。
