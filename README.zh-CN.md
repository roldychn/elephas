# Fieldnote

[English](README.md) · [代理接入](docs/agents.md) · [Blackwell GPU 部署](docs/blackwell.md)

Fieldnote 是可以核对原话的本地记忆本。每条决定都能打开出处，改主意后能找回旧版本。照片保存原始文件，文字、修订关系和图片都在同一个 SQLite 数据库里。

![Fieldnote 示例，左侧列出记忆，右侧显示照片和出处](docs/notebook.png)

[观看 7 秒操作演示](docs/walkthrough.webp)

## 跑起来

在仓库根目录运行，使用 Python 3.11 或更高版本。

```sh
uv run fieldnote demo
```

打开 **http://127.0.0.1:7341**。搜索 **print**，点开 **Cover print format**，可以看到从 A4 改为 A5 的两次决定。打开 **Flight portrait** 下载照片，再用 **Search by image** 选中原图找回它。示例使用单独的数据库，首次体验只需 CPU。

使用 pip 时，在虚拟环境里执行 `python -m pip install .`，然后运行 `fieldnote demo`。

## 日常用法

```sh
fieldnote serve
fieldnote remember --title "封面开本" --source "编辑会" --quote "封面用 A5。"
fieldnote recall "封面" --scope owner
```

- 在浏览器中选择 **Revise memory** 修订决定。命令行的 `history` 能看整条修订链，`recall --as-of` 能按指定时点查当时有效的版本。
- 写入时传 `--source-file`，程序会在提供的原文中核对引句。使用 `from-turn` 可从指定 Codex 会话核对用户消息和原问题。代理可以通过 MCP 在对话中调用这些能力。[接入说明](docs/agents.md)
- 上传、拖入图片或用 `--image` 关联原图。CPU 模式按说明文字查图片，并支持按外观找相似图片。Blackwell GPU 模式可以直接用自然语言搜索画面，图文共用 NVIDIA 官方 Nemotron NVFP4 嵌入模型，文本重排使用官方 1B BF16。[模型与部署](docs/blackwell.md)
- 数据默认在 `~/.local/share/fieldnote`。可以用 `FIELDNOTE_HOME` 或全局参数 `--db` 指定位置。浏览器仅监听本机。备份请用 SQLite backup API，或先停止写入。运行 `forget-chain` 会删除指定记忆的整条修订链及失去引用的原图。

原话检索返回的是候选，需要结合来源、上下文和日期判断。当前 GPU 版面向个人笔记库，按筛选范围扫描向量。[复测记录及边界](docs/validation.md)
