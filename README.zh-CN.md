# Elephas

**对话压缩后，Agent 还记得你最后改了什么吗？**

[在线试用](https://roldychn.github.io/elephas/?lang=zh) · [English](README.md) · [安装和卸载](docs/hooks.zh-CN.md) · [Blackwell 双 NVFP4](docs/blackwell.zh-CN.md) · [逐题结果](docs/benchmarks/recovery.md) · [提交失败案例](https://github.com/roldychn/elephas/issues/new?template=memory-case.yml)

你把凌晨 **01:00** 的备份改到了 **03:15 UTC**，还要求**保留 14 份**。几个小时后，Agent 接着工作，摘要里却只剩下“每天 01:00 备份”。它该听谁的？

Elephas 在本地 SQLite 里保存原话、来源和每次更正。压缩结束后，Codex、Claude Code 或其他 MCP 客户端可以拿到一份简短的任务摘要，里面附有当前规则和原话。基础检索只用 CPU，无需下载模型。需要语义检索和图像搜索时，可选 Blackwell 后端。

**NVIDIA Blackwell / DGX Spark：** 直接通过 `torch.nn.functional.scaled_mm` 同时运行官方 `Nemotron-3.5-Embed-1B-NVFP4` 与 `Nemotron-3.5-Rerank-1B-NVFP4`（NVFP4 + MXFP8，融合 Triton PTX 与逐比特一致 PyTorch 回退，零 vLLM 与 `trust_remote_code`，实测合并分配 **2.62 GiB** 显存）— [Blackwell 配置](docs/blackwell.zh-CN.md) · [GPU 内核源码](elephas/gpu) · [LoCoMo 与 LongMemEval 评测](docs/benchmarks/README.md)。

当用户纠正了某项诊断，Elephas 可以从旧误判学习检索线索。下次遇到相似症状时，用 `review_claims` 核对原话、前提和例外，保留真实告警。试运行[跨会话纠错示例](examples/review_claims.py)，或查看[接入说明](docs/corrections.md)。

## 亲手试一次

装好 [uv](https://docs.astral.sh/uv/) 后，在任意目录运行下面一行。演示使用临时数据库，不调用模型。

```sh
uvx elephas-mcp rescue
```

![从 01:00 的错误摘要中恢复 03:15 UTC 和保留 14 份的规则](docs/try/screen-zh.png)

把摘要改对，再跑一次，应该不再报告差异。

```sh
uvx elephas-mcp rescue --summary "Schedule backups at 03:15 UTC. Keep 14 daily copies."
```

也可以[直接在浏览器里试](https://roldychn.github.io/elephas/?lang=zh)。需要离线使用时，在[演示文件](docs/try/index.html) 页面点「Download raw file」，用浏览器离线打开这一个文件，切换九种组合。回放来自 [Python 实现](elephas/rescue.py) 的真实输出。

**换成你自己的规则。** 同样是 30，把天改成小时，会发生什么？

```sh
uvx elephas-mcp rescue --rule "保留日志30天。" --summary "保留日志30小时。"
```

结果会提示 `VERIFY UNIT`，并附上原话。这项[中英文检查](docs/benchmarks/recovery.md#same-number-different-instruction)适用于措辞接近的句子，大幅改写可能漏报。命令行参数可能保存在终端历史里，请使用虚构内容。

### 如果摘要只剩下对象和时间

```sh
uvx elephas-mcp@0.8.0 rescue --rule "归档30天前的日志。" --summary "日志：30天"
```

结果会出现 `VERIFY ACTION MISSING`。现在也能识别部分环境、设备和前置条件变化。[查看中英文对照用例及局限](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md#same-number-different-instruction)。

**两个窗口同时工作时**，用 `checkpoint` 绑定原决定和预定操作。另一窗口更正决定后，`resume` 会隐藏旧计划。操作前再用原计划 ID 调用 `preflight`，还能查出计划被替换或份数从 1 变为 10 等参数改动。[在 CPU 上试一遍](https://github.com/roldychn/elephas/blob/main/docs/agents.zh-CN.md#核对一项具体操作)。

**DGX Spark 上的重复尺寸文本请求**可选用 CUDA Graph。在一台 GB10 上，单条文本向量化的中位耗时从 8.16 毫秒降到 4.83 毫秒。六组测试中首次建图的那次调用耗时 51 到 72 毫秒，默认关闭。[查看 900 组配对数据和复现步骤](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/cuda-graphs.md)。

## 接入你的 Agent

选用下表中的一种方式。使用安装器前先执行 `uv tool install --upgrade elephas-mcp`。在安装命令末尾加 `--dry-run --json` 可预览改动。安装后重启客户端并检查hook 权限。

| 客户端 | 接入方式 |
| --- | --- |
| Codex | `elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide` |
| Claude Code | 先执行 `claude mcp add elephas -- uvx elephas-mcp`，再执行 `elephas install claude-code --guide` |
| Cursor、Cline、Windsurf、Hermes、Antigravity 和支持 MCP 的本地模型宿主 | 注册命令 `uvx` 和参数 `["elephas-mcp"]`，按需调用记忆工具。[接入示例](docs/agents.zh-CN.md) |

**验证是否生效**　让 Agent 用 `remember(pinned=true)` 保存一条真实规则及来源。改主意时用 `replaces` 指向旧记录。在新会话里让它说出目前的规则，并给出原话。只有保存过的证据才能找回。

**决定哪些信息可以留下**　共用一个数据库的客户端都能读取其中的内容。建议按项目分库，排除在 Git 之外，并留意宿主会把哪些内容发送给模型。hook 可能记录最近的请求，工具日志归档需要手动启用。[配置、隐私和卸载](docs/hooks.zh-CN.md)。

## 实测能帮上多少忙？

我们让本地 Qwen 对约 **10.4 万 token 的合成工程对话**连续做三轮摘要，再回答固定的 20 道题。测试预先将 24 条决定存入 SQLite。两个版本拿到的是同一份模型摘要。

| Qwen 可用的上下文 | 按脚本判定通过 | 平均输入 token |
| --- | ---: | ---: |
| 只有摘要 | 13/20 | 533 |
| 单次搜索前 4 条 | 16/20 | 217 |
| 摘要 + Elephas v0.5.1 | 18/20 | 1,462 |
| **摘要 + Elephas v0.6.0** | **19/20** | **1,129** |
| 全部历史 | 20/20 | 104,110 |

新版相对旧版少用了 **22.8%** 的输入 token。两个版本在有明确答案的问题上都是 13/14。多通过的那一题，两版其实都拒绝了错误前提，只有新版的措辞符合评分脚本。中文提问漏掉了一条英文决定，p95 延迟也从 1.45 秒升到了 1.68 秒。这是单模型、单轮对照。

**什么时候值得用 GPU？**　同一组题中，DGX Spark 找回了 CPU 漏掉的英文决定。工作站上的 Qwen 读完这些原话后，20 道题全部通过，平均输入 964 token。共享负载下，Spark 检索中位耗时 645 毫秒，CPU 为 5.5 毫秒。[对照两边实际取回的原文](docs/benchmarks/recovery.md#what-the-memory-coprocessor-changed)。

我们还测试了长日志和 checkpoint 占满上下文的情况。新版在 **36/36** 个测试中都保住了置顶原话，估算用量也都在 token 预算内。旧版为 **0/36**。[查看逐题答案、耗时和离线评分脚本](docs/benchmarks/recovery.md)，或查阅[历史公开数据集抽样](docs/benchmarks/README.md)。

## 按使用场景选择

- **小窗口**　`resume(brief_only=true)` 只返回精简文本。`context_pack(view="compact")` 返回预览和 `ev://` 引用，再用 `fetch_evidence` 查看完整证据。token 用量按最终文本估算。
- **长任务**　交接前用 `checkpoint` 记录状态，压缩后把摘要传给 `resume` 核对旧值和遗漏。撤销试验用 `revert_memory`。两条记录相互冲突时先向原作者核实。
- **长日志**　用 `spill_observation` 存放文本，`expand_observation` 分页取回。启用工具归档 hook 后，Agent 会收到一条可查回原文的引用。自行管理消息列表时，可用 `fold_observations` 折叠旧输出。
- **图片与语义搜索**　`attach_image`、`find_images` 和 `original_image` 支持保存、检索和取回原图。CPU 使用描述和指纹。可选 [Blackwell 双 NVFP4](docs/blackwell.zh-CN.md)，v0.5.1 在 DGX Spark 实测分配 2.62 GiB。

## 一起找出它会漏掉的情况

如果摘要保留了每个数字，却改了否定词、单位或例外条件，会发生什么？欢迎[用虚构内容提交一个最小案例](https://github.com/roldychn/elephas/issues/new?template=memory-case.yml)。请勿上传真实对话、日志或数据库。[参与贡献](CONTRIBUTING.md)。

[接入指南](docs/agents.zh-CN.md) · [升级](docs/upgrading.md) · [其他本地 Agent 项目](https://github.com/roldychn) · [Apache 2.0](LICENSE) · [素材来源](elephas/assets/CREDITS.txt)。NVIDIA 权重单独分发。
