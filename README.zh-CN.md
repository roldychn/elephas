# Elephas

*阿西莫夫《基地》里的记忆仪（Elephas）存下录音，重放时分毫不差——一个文明能带走的记忆。Elephas 把这台装置交给你的 Agent。*

[English](README.md) · [零摩擦 Hooks](docs/hooks.zh-CN.md) · [接入 Agent](docs/agents.zh-CN.md) · [Blackwell 部署](docs/blackwell.zh-CN.md) · [验收记录](docs/validation.md)

Elephas 是一个**可校准、抗压缩失真（Anti-Compaction）的本地图文记忆面（RAG over MCP）**，面向完整算力光谱放大 Agent 能力——从 **0 显存纯 CPU 笔记本与小模型**，到 **100k–1M 上下文的前沿与本地 Agent**（Claude Code、Codex、Antigravity、本地 Qwen/vLLM、Hermes）。

### 核心命题：压缩断崖（Compaction Cliff） vs. 上下文税（Context Tax）

当前 Agent 记忆实践普遍卡在三个有缺陷的默认方案之间：

1. **把 100k–1M tokens 全塞进上下文**：旗舰卡上准确度不错，但每轮要背负线性增长的 prefill 与 KV 显存税（实测 104k 冷启动就要 `6.7 s`，低带宽设备上 `30+ s`），把 8k–16k 小模型直接挡在门外，而且一开新会话或切换 Agent（如 Claude Code → Codex → 本地模型）记忆就断层。
2. **依赖散文式 `/compact` 压缩摘要**：看似省 token，却存在隐蔽的**压缩断崖**——实测仅经历 **3 轮连续真实模型压缩**，24 条工程决定的通过率就从 `20/20` 跌到 **`13/20`**（多约束综合仅 `1/6`），悄悄丢掉加密算法、限流、印刷修订与 Webhook 规矩，而且 Agent 根本不知道压缩丢了什么。
3. **直接套未校准语义 RAG**：遇到域外问题 **100% 硬塞无关旧记录**（GPU 模式下 `12/12` 误报），纯词法单查在多约束综合与策略审计上也会漏召回。

**Elephas 把“散文压缩”和“原文外部记忆”做成互补**：宿主可以放心压缩对话叙事，把不可失真的事实（用户原话、追加修订链、常驻 `pinned` 红线、已否定死胡同、字节级原图）留在可校准记忆面里；压缩完成后调用一次 `resume()` 核查摘要漂移，自动抓出旧草案回退与丢失约束，在严格 `token_budget` 内只注入必要增量。

![Elephas 抗压缩断崖与 LongMemEval 公开基准实测](docs/compaction-cliff.svg)

安装包、Hooks 模板与可复现评测见 [Elephas Releases](https://github.com/roldychn/elephas/releases)（PyPI 发布后支持 `uvx elephas-mcp` 一行免装启动）。

### v0.4.1 新增能力（零摩擦 Hooks、`uvx elephas-mcp` 入口与 LongMemEval CPU RRF）
- **Claude Code / Codex 零摩擦生命周期 Hooks（`elephas hook {pre-compact,post-compact,post-tool}`）**：直接复制 [`integrations/claude-code/settings.json`](integrations/claude-code/settings.json)，即可自动在 `/compact` 前保存检查点与红线提示、压缩后自动审计并注入增量简报、工具大输出超阈值自动无损外置为 `obs://` 句柄（[60 秒配置指南](docs/hooks.zh-CN.md)）。
- **纯 CPU 多子面 BM25-RRF 排序修复（`context_pack`）**：修复了纯 CPU 模式下多子面装包按时间而非 BM25 相关性排序的问题，使 Tier-0 纯 CPU（`0 VRAM`）在公开学术基准 **LongMemEval** 上从 **61.7% 跃升至 78.3%**（反超全量 20 轮塞入 **+20.0 个百分点**，Token 缩减 **16.1×**）。
- **免参 MCP 入口与官方 MCP Registry 清单（`server.json`）**：新增 `elephas-mcp` 直接 stdio 入口（支持 `uvx elephas-mcp`），配置 PyPI Trusted Publishing（OIDC）与通过官方校验的 `io.github.roldychn/elephas` 注册清单。

### v0.4.0 核心能力（纯 CPU 0 显存 + Blackwell GPU 同步支持）
- **显式 `revert` 回滚边与多分支血缘（`revert_memory`）**：支持 `A -> B -> revert(B) -> C` 非破坏性回滚与再演进，保留全部历史原文，并在 `audit_summary()` 中拦截回退到已回滚方案的漂移。
- **零 LLM 写入期符号冲突检测**：写入时自动检测端口/IP/数据库/框架分歧与极性反转，低成本记录 `contested_with` 冲突边。
- **无损观测折叠（`spill_observation` / `expand_observation` / `fold_observations`）**：将冗长工具输出折叠为 1–3 行 `obs://` 存根并保留不可压缩 `pinned` 约束（工作站本地 Qwen 自主调用工具展开句柄实测 **8/8**，朴素 4 轮压缩仅 **6/8**，单轮 Prompt Token 下降 **75.7%**）。
- **渐进式披露 L0/L1（`view="compact"` + `fetch_evidence`）与纯 CPU 离线整理（`elephas/consolidate.py`）**：紧凑 `ev://` 句柄与工作简报减少 **62.7%** 检索负载（112k 噪声上下文场景省 **97.7%** Token、提速 **3.22×**）。升级指南见[升级说明](docs/upgrading.md)。

## 真机实测（v0.3.0，2026-12-11）

### 1. 104k 长上下文与 3 轮连续压缩实测（纯 CPU 0 显存 vs. DGX Spark GB10）

任意无显卡电脑可用 `python examples/check_agent_amplification.py --cpu ...` 复现，Blackwell 双节点可用 `--elephas-url` 复现。由本地模型自身对 3 周期约 104k tokens 合成历史（24 条决定、4 组 3 步修订链与同事/厂商干扰记录）连续做 **3 轮真实压缩**，再评测 **20 道中英高难题**（`NVIDIA Qwen3.8-Flash-Next-FP4-Local`，RTX PRO 6000，`--disable-thinking`）。

| 方案（20 道中英高难题，24 条决定） | 总分 | 域内 | 多约束综合 | 策略审计 | 召回条数 (域内/OOD) | 平均 Prompt Tokens | 冷启动首轮 | 检索中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_context_16k`（16k 受限小窗口） | 8/20 | 2/14 | 1/6 | 1/4 | — | 15,892 | 1,195 ms | — |
| `real_compaction_3cycle`（3 轮真实压缩摘要，GPU 轮 / CPU 轮） | 13/20 · 15/20 | 7/14 · 9/14 | 1/6 · 3/6 | 2/4 · 3/4 | — | 551 | 317 ms | — |
| `full_long_context`（全量 ~104k 塞进提示词） | 20/20 | 14/14 | 6/6 | 4/4 | — | 104,110 | 6,740 ms | — |
| `naive_single_rag` — **Tier 0 纯 CPU FTS5**（单查 top-4） | **16/20** | 10/14 | 4/6 | **2/4** | 3.86 / 1.50 | 217 | 306 ms | 0.8 ms |
| **`compaction_plus_elephas` — Tier 0 纯 CPU FTS5（0 显存）** | **20/20** | **14/14** | **6/6** | **4/4** | 6.64 / 1.50 | 1,477 | **708 ms（快 9.5×）** | **3.1 ms** |
| `naive_single_rag` — **Tier 2 GB10 GPU**（无过滤 top-4） | 20/20 | 14/14 | 6/6 | 4/4 | 4.00 / **4.00** | 249 | 405 ms | 107.5 ms |
| **`compaction_plus_elephas` — Tier 2 DGX Spark GB10（~4.2 GiB）** | **20/20** | **14/14** | **6/6** | **4/4** | **2.71 / 0.17** | **1,192（缩减 87×）** | **1,070 ms（快 6.3×）** | 397.9 ms\* |

\*包含经 SSH loopback 的多子面 Nemotron 批量检索与对整段 1,509 字符压缩摘要的 Nemotron 交叉编码语义审计。

**每一层的真实贡献（不夸大、直接给权衡）：**
- **纯 CPU 档（`0 GiB 显存`，检索仅 `3.1 ms`）**就足以填平压缩断崖（`15/20 → 20/20`）、远超 16k 滑动窗口（`8/20 → 20/20`），并凭多子面装包 + `pinned` 常驻规则 + 漂移审计击败传统单查 FTS5 RAG（`16/20 → 20/20`，策略审计 `2/4 → 4/4`）。
- **升级到 DGX Spark GB10（~4.2 GiB）**后，域内召回条数再缩减 **60%**（`6.64 → 2.71`）、OOD 噪音比纯 CPU 再降 **9 倍**（`1.50 → 0.17`）、比未校准 GPU RAG 降 **24 倍**（`4.00 → 0.17`），并获得跨语种语义审计与像素级搜图，同时把工作站 100% 显存留给本地 LLM。
- **如实说明边界**：在 96 GB 旗舰工作站模型上，104k 全量上下文同样可达 `20/20`（代价是 87× token 与 6.3×–9.5× 更慢的冷启动）；24 条笔记的小规模下未校准 GPU top-4 也能靠强模型自身兜住 `20/20`，但每轮 OOD 都会塞入 4 条无关噪音。

### 2. 公开学术基准实测：LongMemEval（`n=60`，20 会话真实干扰池，纯 CPU 0 显存）

任意无显卡电脑一键复现：`python examples/check_longmemeval.py --base-url http://127.0.0.1:18080/v1 --model <model> --limit 60 --sessions-per-question 20 --seed 42`

从官方 [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) 全部 6 类题型分层抽取 60 题，每题混入真实其他会话干扰至 20 轮对话（平均 **35,690 prompt tokens**），在 RTX PRO 6000 `qwen38-flash-next`（`--disable-thinking`）上实测，原始数据见 [`docs/longmemeval-results.json`](docs/longmemeval-results.json)：

| LongMemEval 方案（`n=60`，每题 20 个真实会话） | 总准确率 | 时序推理 (15) | 跨会话综合 (10) | 知识更新 (15) | 单会话用户 (10) | 偏好 (5) | 平均 Tokens | 中位推理延迟 | 检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_haystack`（全量 20 会话硬塞上下文） | 35/60 (**58.3%**) | 7/15 (46.7%) | 4/10 (40.0%) | **13/15 (86.7%)** | 6/10 (60.0%) | 2/5 (40.0%) | 35,690 | 2,460 ms | — |
| `naive_top3_rag`（平铺 Top-3 词法检索） | 36/60 (**60.0%**) | 9/15 (60.0%) | 1/10 (10.0%) | 12/15 (80.0%) | 8/10 (80.0%) | 2/5 (40.0%) | **1,083** | **348 ms** | 1.5 ms |
| **`elephas_cpu`（Tier-0 纯 CPU `context_pack` + RRF）** | **47/60 (78.3%)** | **13/15 (86.7%)** | **5/10 (50.0%)** | **13/15 (86.7%)** | **9/10 (90.0%)** | **3/5 (60.0%)** | **2,216 (-93.8%)** | **512 ms (快 4.8×)** | **3.6 ms** |

- **为什么 3.5 万 Token 全量硬塞反而低 20 个百分点（`58.3% → 78.3%`）**：即便在 262k 长窗口模型上，多会话无关闲聊也会显著稀释时序推理注意力（`46.7% → 86.7%`，**+40 个百分点**）；Elephas 纯 CPU 多子面 RRF 在 **3.6 ms** 内只取出按时间排好序的关键证据，Token 砍掉 **93.8%**、推理提速 **4.8×**。
- **为什么朴素 Top-3 RAG 在跨会话综合崩溃（`1/10` vs `5/10`）**：单路 Top-3 会漏掉分散在不同会话的次要线索，多子面装包零显存即可把跨会话综合拉升 **5 倍**。

### 3. DGX Spark GB10 校准拒答与尾部降噪实测

复现命令：`python examples/check_abstention.py`：

| 指标（`NVIDIA GB10`，Triton NVFP4 + GPU BF16 重排） | 未校准 GPU（`v0.2.1` 行为） | 校准 GPU（`v0.3.0` 默认） |
| --- | ---: | ---: |
| 域内文本 Top-1（中英双语 + 修订） | 9/9 | **9/9** |
| 域内平均返回条数（越低越干净） | 7.0 条 | **1.0 条** |
| 域外 OOD 文本干净拒答（`[]`） | 0/12（12/12 误报） | **12/12（0/12 误报）** |
| 单条稀疏库 OOD 拒答 | 跳过重排直接返回 | **干净拒答** |
| 多模态图搜 Top-1 / OOD 干净拒答（中英） | 4/4 / 0/4 | **4/4 / 4/4** |
| 查询中位延迟（GB10，预热后） | — | **36.8 ms** |

### 4. 三级算力梯队：从纯 CPU 笔记本到 DGX Spark

| 部署档位 | 硬件要求 | 可用能力 |
| --- | --- | --- |
| **Tier 0 — 纯 CPU** | 任意笔记本/台式机/Arm64（`0 GiB 显存`、`<50 MB 内存`） | 完整 SQLite FTS5 `remember` / `recall` / `context_pack` / `checkpoint` / `resume` / `audit_summary` / `revisions`（中位 `3.1 ms`）及图注+感知哈希找图 |
| **Tier 1 — 共享显存** | ~2.5 GiB 空余显存（`ELEPHAS_RERANK_DEVICE=cpu`） | NVFP4 GPU 编码 + 画面像素搜图 + CPU BF16 校准重排，与本地 LLM 共卡共存 |
| **Tier 2 — 独立 Blackwell 记忆面** | ~4.2 GiB 统一内存/显存（DGX Spark GB10 / RTX Spark / 工作站显卡） | **Nemotron-3.5-Embed-1B-NVFP4**（磁盘 1.2 GB）+ **Nemotron-3.5-Rerank-1B-BF16** 同驻 GPU（`check_blackwell.py` 6/6 首位命中、2/2 原图字节一致） |

完整原始数据与历史 v0.2.0 记录见 [docs/validation.md](docs/validation.md) · [docs/v0.3.0-results.json](docs/v0.3.0-results.json) · [docs/blackwell-results.json](docs/blackwell-results.json)。

## 通用抗压缩工作流（Claude Code / Codex / Antigravity / 本地 Qwen）

一套标准 stdio MCP 服务，四端通用：

1. **钉住不可丢失的原话与修订（`remember`、`pinned=true`、`replaces=<id>`）**：追加修订链保存用户原话与例外条件。
2. **压缩前保存状态胶囊（`checkpoint`）**：记录目标、下一步与**已否定的死胡同（`rejected`）**。
3. **多子面装包（`context_pack`）**：复合多约束问题拆分子意图召回、附带 `CURRENT` vs `SUPERSEDED` 对照、按 `token_budget` 带入常驻 `pinned` 红线，OOD 干净拒答。
4. **压缩后一键纠偏复原（`resume` + `audit_summary`）**：核查宿主压缩摘要里的旧草案回退与丢失约束，内联标注修复并列出匹配 `original_image` 原图凭据。

```sh
# PyPI 安装（本地源码目录可把 elephas-mcp 换为 ".[agent]"）
uv tool install elephas-mcp
codex mcp add elephas -- elephas-mcp
claude mcp add elephas -- elephas-mcp
```

如需 Claude Code 自动 `PreCompact` / `SessionStart[compact]` / `PostToolUse`（`obs://` 大输出外置）Hooks，直接复制 [`integrations/claude-code/settings.json`](integrations/claude-code/settings.json)，详见[零摩擦 Hooks 配置指南](docs/hooks.zh-CN.md)；远程 SSH DGX Spark 接法见 [docs/agents.zh-CN.md](docs/agents.zh-CN.md)。

---

## Blackwell 本地 Agent 技术栈

Elephas 是面向本地与前沿 Agent 的模块化技术栈中的**可校准记忆与抗压缩增强层**（[主页总览](https://github.com/roldychn)）：

- **记忆与抗压缩增强（CPU / DGX Spark）**：[elephas](https://github.com/roldychn/elephas) — 基于 MCP 的可校准 NVFP4 多模态 RAG、修订链、`context_pack` 与压缩漂移修复
- **本地模型推理与能力评测**：[qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — DGX Spark 与 RTX PRO 6000 上的 FP4 能力、长上下文、视觉与吞吐配对实测
- **多节点可观测性**：[terminal-monitor](https://github.com/roldychn/terminal-monitor) — 本机/远端 GPU、vLLM 与 Codex/Hermes 终端监控
- **本地 Agent 实战**：[nightjar](https://github.com/roldychn/nightjar)（受限本地模型家庭网络看护） · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life)（DGX Spark 持续运行具身实验）

Elephas 代码使用 [Apache License 2.0](LICENSE)。示例照片和字体见[单独署名与许可](elephas/assets/CREDITS.txt)。NVIDIA 模型权重按其各自许可单独下载。
