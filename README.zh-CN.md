# Elephas

*阿西莫夫《基地》里的记忆仪（Elephas）存下录音，重放时分毫不差——一个文明能带走的记忆。Elephas 把这台装置交给你的 Agent。*

[![PyPI](https://img.shields.io/pypi/v/elephas-mcp?color=10b981&label=PyPI)](https://pypi.org/project/elephas-mcp/)
[![MCP Registry](https://img.shields.io/badge/MCP%20Registry-io.github.roldychn%2Felephas-06b6d4)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.roldychn%2Felephas/versions/latest)
[![CI](https://github.com/roldychn/elephas/actions/workflows/ci.yml/badge.svg)](https://github.com/roldychn/elephas/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Compute](https://img.shields.io/badge/Compute-0--VRAM%20CPU%20%7C%20Blackwell%20NVFP4-38bdf8)](docs/blackwell.zh-CN.md)

[English](README.md) · [零摩擦 Hooks 与一键安装](docs/hooks.zh-CN.md) · [公开学术基准报告](docs/benchmarks/README.md) · [Agent 接入文档](docs/agents.zh-CN.md) · [Blackwell 部署](docs/blackwell.zh-CN.md)

**别再让 `/compact` 悄悄删掉你的工程红线，也别再为 100k+ 全量上下文白交延迟与 Token 税。**

Elephas 是一个开源、可校准、抗压缩失真的本地 SQLite 图文记忆层，基于标准 **MCP 协议**（`uvx elephas-mcp`）通用适配 **Cursor、Codex、Claude Code、Windsurf、Cline、Hermes 及本地大模型（Qwen / Ollama / vLLM）**，并附带可选的一行自动防失忆 Hooks。**纯 CPU 0 显存笔记本开箱即用**（SQLite FTS5 + BM25-RRF），并可无缝扩展到 **2.6 GiB NVIDIA Blackwell 原生双 NVFP4（DGX Spark GB10）**。

![Elephas 抗压缩救场实时分屏演示](https://raw.githubusercontent.com/roldychn/elephas/main/docs/demo-compaction-rescue.webp)

---

## 30 秒上手（0 GiB 显存，无需克隆仓库）

```sh
# 1. 通过 PyPI 免装一行接入 MCP（Claude Code / Codex 通用）
claude mcp add elephas -- uvx elephas-mcp
codex mcp add elephas -- uvx elephas-mcp

# 2. 一键安装全自动抗压缩 Hooks（自动备份原配置、幂等去重、支持 --uninstall 无痕卸载）
uv tool install elephas-mcp
elephas install claude-code --guide   # 或：elephas install codex --guide

# 3. 一键自检数据库、Hook 挂载与端到端漂移拦截演练（~14 ms）
elephas hook doctor
```

想先在浏览器里体验原文凭据、修订链和原图找回？运行 `elephas demo` 打开 `http://127.0.0.1:7341` 即可。

### 按场景选最短路径
- **任意 MCP 编程 Agent（Cursor / Codex / Claude Code / Windsurf / Cline / Hermes）** → [零摩擦生命周期 Hooks](docs/hooks.zh-CN.md)（`PreCompact` 自动存快照、`SessionStart[compact]` 自动审计并内联修复漂移、`PostToolUse` 大日志自动无损外置为 `obs://` 并提炼报错前瞻，另附 [`integrations/`](integrations/) 全套模板）。
- **8k–16k 本地小模型 & 0 显存电脑** → Tier-0 纯 SQLite FTS5 + 多子面 BM25-RRF（`0 GiB 显存`、检索 `~7 ms`），在官方 109k `LongMemEval-S` 上比 8k 滑动窗口准确率提升 **`4.0×`**（`19.0% → 76.0%`），Token 反而再省 **`64%`**。
- **DGX Spark GB10 / RTX Blackwell 用户** → Tier-2 运行**双 NVFP4**（`Nemotron-3.5-Embed-1B-NVFP4` + `Nemotron-3.5-Rerank-1B-NVFP4`，实测仅 **`~2.6 GiB`** 显存、免 `trust_remote_code`），在 `LoCoMo` 上比纯 CPU 再涨 **`+7.5 个百分点`**（比普通 RAG 高 **`+15.0 个百分点`**），支持 `12/12` OOD 干净拒答（`31.2 ms`）与像素级搜图，且把工作站 100% 显存留给本地 LLM（[Blackwell 部署](docs/blackwell.zh-CN.md)）。

---

## 真机实测（全脚本可复现 · 跨模型家族盲审消除自判偏差）

![Elephas 抗压缩、LongMemEval-S 与 LoCoMo 综合实测](https://raw.githubusercontent.com/roldychn/elephas/main/docs/compaction-cliff.svg)

### 1. 公开学术基准：官方 `LongMemEval-S`（109k）与 `LoCoMo`（ACL 2024）

实机运行于 RTX PRO 6000（`qwen38-flash-next`，`--disable-thinking`）+ DGX Spark GB10。为消除同模型自判偏差，我们随机分层抽取 **120 条非精确匹配回答**（LoCoMo 60 + LongMemEval-S 60），隐藏方案与原判结果后交由独立异族前沿模型（**Gemini**）盲评：**一致率 `119/120 (99.2%)`，Cohen's κ = `0.9831`，对 Elephas 零偏向分歧**。完整分类表与诚实失败归因见 [docs/benchmarks/README.md](docs/benchmarks/README.md)。

| 公开基准与方案 | 总准确率 | 关键分项表现 | 平均 Prompt Tokens | 中位推理延迟 | 检索耗时 |
| --- | ---: | --- | ---: | ---: | ---: |
| **LongMemEval-S**（`n=100`，~48 真实会话，平均 **108.9k**）— `windowed_8k` | 19.0% (19/100) | 知识更新 24% · 跨会话 10% | 6,235 | 718 ms | — |
| LongMemEval-S — `naive_top3_rag`（平铺 FTS5） | 71.0% (71/100) | 知识更新 80% · 时序 60% | 1,085 | 424 ms | 2.4 ms |
| LongMemEval-S — `elephas_gb10_nvfp4`（3 轮块 + 严门限 `-3.68`） | 71.0% (71/100) | **时序 76%** · 单会话 **100%**（偏好 38%\*） | **1,561 (-98.6%)** | **459 ms (快 15.6×)** | —\* |
| **LongMemEval-S — `elephas_cpu`（Tier-0 纯 CPU 0 显存）** | **76.0% (76/100)** | **知识更新 88%**（反超全量 109k！）· 时序 72% | **2,227 (-98.0%)** | **560 ms (快 12.8×)** | **6.9 ms** |
| LongMemEval-S — `full_haystack`（109k 全量上限） | 81.0% (81/100) | 知识更新 80% · 时序 80% · 跨会话 60% | 108,857 | 7,173 ms | — |
| **LoCoMo ACL 2024**（`n=200`，含对抗拒答 5 类）— `windowed_8k` | 41.0% (82/200) | 单跳 45% · 时序 28% · 对抗拒答 95% | 6,993 | 539 ms | — |
| LoCoMo — `naive_top3_rag`（平铺 FTS5） | 48.0% (96/200) | 单跳 65% · 多跳 15% · 对抗拒答 88% | 455 | 236 ms | 8.2 ms |
| **LoCoMo — `elephas_cpu`（Tier-0 纯 CPU 0 显存）** | **55.5% (111/200)** | 单跳 73% · 多跳 25% · **对抗拒答 95%** | **1,054 (-95.1%)** | **296 ms (快 2.4×)** | **18.4 ms** |
| **LoCoMo — `elephas_gb10_nvfp4`（Tier-2 GB10 双 NVFP4 · 2.6 GiB）** | **63.0% (126/200)** | **单跳 78% · 时序 70%（追平全量！）· 多跳 43%** | **1,056 (-95.1%)** | **294 ms (快 2.5×)** | 411 ms |
| LoCoMo — `full_haystack`（22k 全量上限） | 69.0% (138/200) | 单跳 90% · 时序 70% · 多跳 53% | 21,723 | 724 ms | — |

\*LoCoMo（CPU 与 GB10 采用完全一致的 2 轮分块）上，Tier-2 GB10 比纯 CPU 净增 `+7.5 个百分点`（`55.5% → 63.0%`）；LongMemEval-S 上 GB10 采用较粗的 3 轮分块与严格 `-3.68` OOD 裁剪，进一步压低 Token（`1,561`）并提升时序推理（`76%`），但裁掉了部分模糊偏好线索（`3/8` vs `6/8`），详细归因见 [docs/benchmarks/README.md](docs/benchmarks/README.md)。

### 2. 104k 三轮连续真实压缩断崖 & 自主观测折叠

纯 CPU 复现：`python examples/check_agent_amplification.py --base-url <url> --model <id> --cpu`（完整原始记录与 GB10 校准拒答表见 [docs/validation.md](docs/validation.md)）。

| 方案（20 道中英高难题，24 条决定，3 轮真实模型 `/compact`） | 总分 | 多约束综合 | 策略审计 | 召回条数 (域内/OOD) | 平均 Tokens | 冷启动首轮 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_context_16k`（16k 受限窗口） | 8/20 | 1/6 | 1/4 | — | 15,892 | 1,195 ms |
| `real_compaction_3cycle`（仅 3 轮真实 `/compact`） | 13/20 · 15/20 | 1/6 · 3/6 | 2/4 · 3/4 | — | 551 | 317 ms |
| `naive_single_rag` — Tier-0 纯 CPU FTS5（top-4） | 16/20 | 4/6 | 2/4 | 3.86 / 1.50 | 217 | 306 ms |
| **`compaction_plus_elephas` — Tier-0 纯 CPU（0 显存）** | **20/20** | **6/6** | **4/4** | 6.64 / 1.50 | 1,477 | **708 ms (快 9.5×)** |
| **`compaction_plus_elephas` — Tier-2 DGX Spark GB10（v0.3.0 BF16 重排；现双 NVFP4 仅 ~2.6 GiB）** | **20/20** | **6/6** | **4/4** | **2.71 / 0.17** | **1,192 (缩 87×)** | **1,070 ms (快 6.3×)** |
| `full_long_context`（全量 ~104k 硬塞） | 20/20 | 6/6 | 4/4 | — | 104,110 | 6,740 ms |

- **本地 Qwen 自主观测折叠**：仅提供 `obs://` 存根 + `expand_observation` 工具，模型自主选准目标句柄并拿下 **8/8 (100%)**（朴素 4 轮压缩仅 **6/8**，Prompt Token 下降 **75.7%**）。
- **DGX Spark GB10 校准拒答**：域外文本 **12/12**、图文 **4/4** 干净拒答 `[]`（0 误报 vs 未校准 12/12 误报，双 NVFP4（`2.62 GiB`）预热查询中位 `31.2 ms`）。

---

## 为什么选 Elephas？

| 方案 | 纯本地零云端 | 拦截 `/compact` 漂移 | 显式 `revert` 回滚血缘 | 无损大日志折叠（`obs://`） | 校准 OOD 拒答 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 仅靠 `CLAUDE.md` / `AGENTS.md` | 是 | 手动维护 | 无 | 无 | — |
| 普通向量 / FTS5 RAG | 可选 | 无 | 无（易覆盖/重复） | 无 | 无（域外硬塞噪音） |
| 云端记忆 API | 否（需密钥/外置库） | 部分（有损摘要） | 无 | 无 | 少见 |
| **Elephas (`uvx elephas-mcp`)** | **是（单 SQLite、0 显存）** | **是（自动审计+内联修复）** | **是（`A→B→revert(B)→C`）** | **是（1–3 行存根+毫秒还原）** | **是（GB10 12/12 · LoCoMo 95%）** |

---

## 核心能力一览（全部内置于 `elephas-mcp`）

| 能力模块 | MCP 工具 / CLI | 解决的真实痛点 |
| --- | --- | --- |
| **追加修订链 + 显式回滚边** | `remember(replaces=...)`、`revert_memory` | 阻止过期草案借压缩复活；完整支持 `A → B → revert(B) → C` 多分支血缘 |
| **写入期零 LLM 符号冲突检测** | `remember(check_conflicts=true)` | 自动标记端口/IP/数据库/框架分歧与极性反转（`contested_with` 边） |
| **不可压缩 `pinned` + 漂移审计** | `context_pack`、`checkpoint`、`resume` | 在严格 `token_budget` 内抓出压缩摘要里的遗漏与回退并内联修复 |
| **无损观测折叠（`obs://`）** | `spill_observation`、`expand_observation` | 超长终端日志自动外置为 1–3 行存根 + 报错前瞻，随时毫秒无损还原 |
| **渐进式披露 L0/L1** | `context_pack(view="compact")`、`fetch_evidence` | 检索负载立减 **62.7%**（`ev://` 紧凑句柄 + 按需批量钻取原文） |
| **零摩擦 Hooks 与一键安装器** | `elephas install`、`elephas hook doctor` | 彻底解决 Agent 忘了主动调记忆工具的问题（`PreCompact`/`SessionStart`/`PostToolUse`） |
| **字节级原图召回** | `attach_image`、`find_images`、`original_image` | 按需返回字节完全一致的原图（CPU 靠图注+感知哈希，Blackwell 支持 NVFP4 像素检索） |

---

## 文档与自测

- **使用文档**：[零摩擦 Hooks 指南](docs/hooks.zh-CN.md) · [Agent MCP 接入](docs/agents.zh-CN.md) · [Blackwell 与 Windows Arm64 部署](docs/blackwell.zh-CN.md) · [升级说明](docs/upgrading.md)
- **评测与审计**：[公开学术基准与盲审报告](docs/benchmarks/README.md) · [历史验收记录 (v0.1–v0.3)](docs/validation.md)
- **源码自检**：
  ```sh
  uv run --locked python -m unittest discover -s tests -v
  uv run --locked python examples/agent_memory.py
  ```

## Blackwell 本地 Agent 技术栈

- **记忆与抗压缩增强**：[elephas](https://github.com/roldychn/elephas) — 可校准多模态 RAG、修订/`revert` 血缘、`obs://` 折叠与生命周期 Hooks
- **本地模型推理与评测**：[qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — DGX Spark 与 RTX PRO 6000 上的 FP4 能力、长上下文、视觉与吞吐实测
- **多节点可观测性**：[terminal-monitor](https://github.com/roldychn/terminal-monitor) — 本机/远端 GPU、vLLM 与 Codex/Hermes 终端监控
- **本地 Agent 实战**：[nightjar](https://github.com/roldychn/nightjar) · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life)

Elephas 代码使用 [Apache License 2.0](LICENSE)。示例照片和字体见[单独署名与许可](elephas/assets/CREDITS.txt)。NVIDIA 模型权重按其各自许可单独下载。
