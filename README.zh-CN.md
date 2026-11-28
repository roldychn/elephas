# Fieldnote

[English](README.md) · [代理接入](docs/agents.md) · [Blackwell GPU 部署](docs/blackwell.zh-CN.md)

Fieldnote 是为 **NVIDIA DGX Spark、RTX Spark 和其他 Blackwell GPU** 编写的本地图文记忆本。可以写下会议决定，也可以存一张没有说明的照片。以后凭一句“穿橙色航天服的人”找回原图，或者打开某次决定，核对原话、出处和修订历史。

**按设备安装**　[DGX Spark 与 Linux RTX 工作站](docs/blackwell.zh-CN.md#dgx-spark-与-linux-rtx-工作站) · [Windows Arm64 的 RTX Spark](docs/blackwell.zh-CN.md#rtx-spark-原生-windows) · [其他 Blackwell 设备](docs/blackwell.zh-CN.md)

图文共用官方 **Nemotron-3.5-Embed-1B-NVFP4**，文本重排使用官方 **Nemotron-3.5-Rerank-1B-BF16**。GB10 和 RTX PRO 6000 Blackwell 已有 Linux 真机检索结果。RTX Spark 有独立的 Windows 原生安装步骤，N1X 真机检索待验收。[查看实测](docs/validation.md)

![Fieldnote 示例，左侧列出记忆，右侧显示照片和出处](docs/blackwell-notebook.webp)

[观看 7 秒操作演示](docs/walkthrough.webp)

## 用 GPU 找图

按对应设备的指南配置好后，在同一环境执行以下命令。

```sh
fieldnote doctor --check
fieldnote demo --gpu
```

演示启动后，在浏览器中打开 `http://127.0.0.1:7341`。点 **Images**，搜索 `orange flight suit`。在 **Flight portrait** 这张照片下方，点 **Download original** 即可保存原图。

## 用 CPU 体验笔记本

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
- 上传、拖入图片或用 `--image` 关联原图。CPU 模式按说明文字查图片，并支持按外观找相似图片。Blackwell GPU 模式可以直接用自然语言搜索画面，图文共用 NVIDIA 官方 Nemotron NVFP4 嵌入模型，文本重排使用官方 1B BF16。[模型与部署](docs/blackwell.zh-CN.md)
- 数据默认在 `~/.local/share/fieldnote`。可以用 `FIELDNOTE_HOME` 或全局参数 `--db` 指定位置。笔记服务仅监听本机地址。备份请用 SQLite backup API，或先停止写入。运行 `forget-chain` 会删除指定记忆的整条修订链及失去引用的原图。

原话检索返回的是候选，需要结合来源、上下文和日期判断。当前 GPU 版面向个人笔记库，按筛选范围扫描向量。[复测记录及边界](docs/validation.md)
