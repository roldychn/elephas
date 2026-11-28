# 给 Agent 接入 Fieldnote

[English](agents.md) · [Blackwell 运行环境](blackwell.zh-CN.md)

Agent 根据对话判断哪些内容以后还用得上，Fieldnote 负责保存依据并供下次检索。想让不同会话或不同客户端共用记忆，就让它们访问服务所在机器上的同一个数据库。

## 本地接入

在源码根目录执行 `uv tool install --python 3.12 ".[agent]"`。如果使用已有虚拟环境，可以执行 `python -m pip install ".[agent]"`。Codex 用下面的命令注册，随后开一个新会话：

```sh
codex mcp add fieldnote -- fieldnote mcp
```

其他支持 stdio MCP、采用 JSON 配置的客户端可以这样写：

```json
{
  "mcpServers": {
    "fieldnote": {
      "command": "fieldnote",
      "args": ["mcp"]
    }
  }
}
```

如果客户端找不到命令，把 `command` 换成安装后的可执行文件绝对路径。每个项目想单独存放时，使用 `["--db", "/path/to/project.sqlite", "mcp"]`。在同一台机器上运行 `fieldnote --db /path/to/project.sqlite serve` 即可人工核对同一份记忆。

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

在 Spark 的 GPU 环境安装 Fieldnote 的 `agent` 和 `models` 两组依赖。把下面的脚本保存为 Spark 上的 `~/.local/bin/fieldnote-agent`，替换成实际安装和模型目录，再执行 `chmod +x ~/.local/bin/fieldnote-agent`。标准输出用于 MCP 协议。[模型路径与 GPU 验收](blackwell.zh-CN.md)

```sh
#!/bin/sh
set -eu
export FIELDNOTE_EMBED_DIR="/path/to/embed/74be9a95780080480b909a4ee4a1d3a70a63d09f"
export FIELDNOTE_RERANK_DIR="/path/to/reranker/3beced21c39e9b7749480654af0a73fa9b343d4d"
exec /path/to/venv/bin/fieldnote --db "$HOME/fieldnote.sqlite" mcp --gpu
```

在工作站的 Codex 配置中加入以下条目，把 `my-spark` 换成自己的 SSH 主机别名。启动超时留出了冷加载两套权重的时间。

```toml
[mcp_servers.fieldnote]
command = "ssh"
args = ["-T", "-o", "BatchMode=yes", "my-spark", ".local/bin/fieldnote-agent"]
startup_timeout_sec = 120
tool_timeout_sec = 180
```

如果 Agent 也在 Spark，直接使用本机的启动脚本即可。每个独立运行的 GPU MCP 进程都会加载一份模型；指向同一数据库文件的客户端共用其中的记录。

## 核对 Codex 对话原文

为某一个 MCP 进程设置 `FIELDNOTE_TRANSCRIPT` 指向具体的 Codex rollout JSONL，就能启用第七个工具 `remember_from_turn`。它核对指定原话是否唯一出自用户消息，对选项框回答还会核对原问题。指定 `attachment` 序号可以从允许保存的那条消息里取出对应原图。也可以直接调用命令行：

```sh
fieldnote from-turn /path/to/rollout.jsonl --title "印刷版开本" --quote "印刷版改成 A5，PDF 还是 A4。"
```

记录使用对话中的时间戳，来源默认是文件名和行号。可以用 `--source` 换成适合分享的标签。导入范围由调用方显式指定的会话文件决定。
