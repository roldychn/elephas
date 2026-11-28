# Elephas

*阿西莫夫《基地》里的记忆仪（Elephas）存下录音，重放时分毫不差——一个文明能带走的记忆。Elephas 把这台装置交给你的 Agent。*

[English](README.md) · [接入 Agent](docs/agents.zh-CN.md) · [Blackwell 部署](docs/blackwell.zh-CN.md)

Elephas 是给 **Agent** 用的本地图文 RAG。你在一次对话里定了规矩、改了主意，或发过一张照片，换个会话，Agent 也能找回来。它通过 MCP 工具查询你的原话、出处和后续修订，也能取回图片原件。记忆可以放在工作站或 DGX Spark 上。

当前安装包和示例见 [Elephas v0.2.1 Release](https://github.com/roldychn/elephas/releases/tag/v0.2.1)。从旧名称版本升级请先读[升级说明](docs/upgrading.md)。

## 真机实测（0.2.0）

0.2.0 在真机上计过时，不刷跑分。六项检查，每项首位命中预期条目；两份原件在所有五轮完成测试中字节级一致。

loopback HTTP 耗时：三项图片结果为五轮预热中位数，文本结果为首次未缓存查询。这是历史 v0.2.0 实测，不是 v0.2.1 的新跑分。

| 检查项 | DGX Spark GB10 | RTX PRO 6000 |
| --- | ---: | ---: |
| 首次未缓存文本提问（两条修订参与重排） | 75.4 ms | 114.6 ms |
| 按画面描述找肖像（文搜图） | 11.2 ms | 11.1 ms |
| 以图找图（肖像） | 68.1 ms | 39.5 ms |
| 以图找图（截图） | 240.3 ms | 80.6 ms |

- 图片像素和文字共用一个官方 **Nemotron-3.5-Embed-1B-NVFP4**，文本候选由官方 **Nemotron-3.5-Rerank-1B-BF16** 重排。
- 工作站一行是另一推理任务占用大部分显卡、PyTorch 显存限 2.5 GiB、BF16 重排放 CPU 时测得；Spark 一行的两个模型都在 GPU 上。
- Triton 与 PyTorch 两套 NVFP4 打包内核在所有测试形状上产出逐字节一致的 E2M1 与 FP8 block scale（每台 GPU 10/10）。
- **NVFP4 把占用压低。** 同一个官方 1B 编码器 checkpoint，NVFP4 在盘上只有 1.2 GB，BF16 版是 3.0 GB。两个模型都在 GPU 时，整个检索栈在 Spark 上 torch 峰值 allocated 4.22 GiB、reserved 4.25 GiB。配好 GPU 环境后运行 `python examples/vram_probe.py` 可复现。
- 服务启动要加载两个模型权重（Spark 约 31 秒，原始读数里有每次报告），表中耗时不含启动。测试库是个人规模，不是语料库跑分。
- 完整口径、失败轮次说明与逐轮读数见 [验收记录](docs/validation.md) · [blackwell-results.json](docs/blackwell-results.json)

## 让 Agent 记住决定

比如，你先说 **“这期印刷版用 A4。”** 后来又说 **“印刷版改成 A5，PDF 还是 A4。”** 过几天开个新会话，问 **“印刷版最后定了多大？”**

接入 Elephas 的 Agent 可以用 `remember` 保存第一次决定，再把第二句话关联为修订。新会话里，它用 `recall` 找到有效的那条原话，就有依据回答 **“印刷版是 A5，PDF 仍是 A4。”** 如果你追问“原来定的是什么”，它还可以用 `revisions` 翻出先前的 A4 记录。

### 接入 Codex

在源码根目录执行以下命令。用 CPU 就能跑通这套文字记忆流程。

使用原生 Windows Arm64 时，先准备 [OpenSSL 构建依赖](docs/blackwell.zh-CN.md#rtx-spark-原生-windows)。

```sh
uv tool install --python 3.12 ".[agent]"
codex mcp add elephas -- elephas mcp
```

开一个新的 Codex 会话。可以把下面这段放进 Agent 的指令，让它在日常对话里自己判断何时读写：

> 我说出以后还会用到的决定或偏好时，把原话、适用条件和来源一起记入 Elephas。改主意时关联旧记录。我问“之前怎么定的”时，先查记忆、核对原话再回答。我说不用存的内容留在当前会话。

想先看看工具实际返回什么，可以运行 `uv run --locked --extra agent python examples/agent_memory.py`。示例用两个独立的 MCP 会话访问同一个临时库，演示改口后怎样找回最新决定和出处。其他支持 stdio MCP 的客户端也能接入。[工具参数、客户端配置和远程 Spark 接法](docs/agents.zh-CN.md)

## 让 Agent 在 Blackwell 上找图

你在对话里发来照片时，客户端可以把允许保存的附件原始字节交给 `attach_image`。下次说 **“帮我找一下那张穿橙色飞行服的肖像”**，Agent 可以调用 `find_images` 按画面检索，再用 `original_image` 取回候选原图，核对后发给你。

GPU 模式下，图片像素和文字共用上面那个 Nemotron 编码器，CPU 模式按图片说明搜索。把 GPU 运行环境和权重放在运行 MCP 服务的机器上，让客户端启动 `elephas mcp --gpu`。Agent 在工作站、模型和记忆库在无显示器的 Spark 上时，也可以通过 SSH 接入。

[DGX Spark 与 Linux RTX 工作站](docs/blackwell.zh-CN.md#dgx-spark-与-linux-rtx-工作站) · [Windows Arm64 的 RTX Spark](docs/blackwell.zh-CN.md#rtx-spark-原生-windows) · [其他 Blackwell 与真机结果](docs/blackwell.zh-CN.md)

## 查看 Agent 记了什么

运行 `elephas serve`，在浏览器打开 `http://127.0.0.1:7341`，就能核对原话、追溯修订或下载原图。如果 Agent 指定了 `--db`，在同一台机器上给浏览器服务传入相同的库路径。

![在浏览器中核对命中的飞行员肖像、出处和原图](docs/blackwell-notebook.webp)

想体验独立的示例库，可以运行 `elephas demo`，配置好 GPU 后也可以运行 `elephas demo --gpu`。点 **Images**，搜索 `orange flight suit`，在 **Flight portrait** 下方点 **Download original** 即可保存原图。[观看操作演示](docs/walkthrough.webp)

## 数据和来源

文字、图片和修订都存在 SQLite 中，默认路径是 `~/.local/share/elephas/notebook.sqlite`。用 `ELEPHAS_HOME` 可以改目录。备份时使用 SQLite backup API，或先停写再复制。运行 `elephas forget-chain RECEIPT` 会删除整条修订链及失去引用的原图。

普通 MCP 写入由客户端提供发言人、来源和完整用户消息。Elephas 会核对引句确实出现在消息里。对于明确绑定的 Codex 会话，`remember_from_turn` 还能核对用户角色，并找回选项回答对应的原问题。检索结果供 Agent 核对。当前版本面向个人记忆库，在筛选出的向量中进行检索。[验收记录](docs/validation.md)
