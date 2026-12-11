<!-- mcp-name: io.github.roldychn/elephas -->
# Elephas

*In Asimov's* Foundation*, an Elephas is the device that stores recordings and replays them untouched — memory a civilization can carry. Elephas hands that device to your agent.*

[简体中文](README.zh-CN.md) · [Hooks (Claude Code / Codex)](docs/hooks.md) · [Agent integration](docs/agents.md) · [Blackwell setup](docs/blackwell.md) · [Validation](docs/validation.md)

Elephas is a **calibrated, anti-compaction local multimodal memory plane (RAG over MCP)** built for the full compute spectrum — from **0-VRAM CPU laptops and constrained small models** to **100k–1M-context agents** (Claude Code, Codex, Antigravity, local Qwen/vLLM, Hermes).

### The thesis: Compaction Cliff vs. Context Tax

Agent workflows today are squeezed between three flawed defaults:

1. **Stuff 100k–1M tokens into context**: accurate on flagship hardware, but imposes a steep linear prefill and KV-cache tax (`6.7 s` cold prefill at 104k tokens here; `30+ s` on smaller bandwidth devices), locks out 8k–16k local models, and vanishes as soon as you start a fresh session or switch harnesses (e.g. Claude Code → Codex → local model).
2. **Rely on prose `/compact` summaries**: cheap per turn, but suffers a silent **Compaction Cliff** — after just **3 consecutive real compactions**, our 24-decision engineering benchmark dropped from `20/20` to **`13/20`** (`1/6` compound synthesis), silently erasing encryption ciphers, rate limits, print revisions, and webhook rules.
3. **Bolt on uncalibrated semantic RAG**: injects irrelevant notes on **100% of out-of-domain queries** (`12/12` GPU false positives) and drops facets on compound multi-constraint queries when running without multi-facet packing or standing rules.

**Elephas treats prose compaction and verbatim external memory as complements**: let the host compact conversational narrative freely, while pinning immutable truths (verbatim quotes, revision chains, standing `pinned` rules, rejected dead-ends, and byte-identical originals) in a calibrated memory plane. Right after compaction, one `resume()` call audits the summary against source memory, catches regressions and silent drops, and packs only the verified delta inside a strict `token_budget`.

![Elephas Anti-Compaction & Public LongMemEval Results](docs/compaction-cliff.svg)

Download the [Elephas releases](https://github.com/roldychn/elephas/releases) (or run `uvx elephas-mcp` once published on PyPI) for packages, hooks, benchmarks, and examples.

### New in v0.4.1 (Zero-Friction Hooks, `uvx elephas-mcp`, & LongMemEval CPU RRF)
- **Zero-friction Claude Code & Codex Hooks (`elephas hook {pre-compact,post-compact,post-tool}`)**: drop in [`integrations/claude-code/settings.json`](integrations/claude-code/settings.json) to automatically snapshot checkpoints before `/compact`, re-inject audited post-compaction briefs via `SessionStart[compact]`, and spill oversized tool outputs to lossless `obs://` handles on `PostToolUse` ([60-second setup](docs/hooks.md)).
- **CPU-only BM25 Reciprocal Rank Fusion (`context_pack`)**: preserves lexical BM25 rank across multi-facet CPU retrieval rather than falling back to recency, lifting Elephas Tier-0 (`0 VRAM`) from **61.7% → 78.3%** on public **LongMemEval** (`+20.0 pp` over full 20-session context stuffing at **16.1× fewer tokens**).
- **One-command MCP entry point & Official MCP Registry manifest (`server.json`)**: `elephas-mcp` runs stdio MCP directly (`uvx elephas-mcp`) with PyPI Trusted Publishing OIDC and validated `io.github.roldychn/elephas` registry metadata.

### Core v0.4.0 primitives (0-VRAM CPU + Blackwell GPU)
- **Explicit `revert` edges & multi-branch lineage (`revert_memory`)**: roll back experimental decisions (`A -> B -> revert(B) -> C`) without deleting history, restoring `A` as `reverted_active` and catching regressions to reverted branches in `audit_summary()`.
- **Zero-LLM write-time symbolic conflict detection**: flags port/IP/database/framework divergence and polarity flips at write time via `contested_with` edges.
- **Lossless Observation Masking (`spill_observation` / `expand_observation` / `fold_observations`)**: folds bulky tool outputs into 1–3 line `obs://` stubs while keeping `pinned` hard constraints compaction-proof (live local Qwen autonomously chose the exact handles and scored **8/8** vs **6/8** for naive 4-cycle compaction, cutting prompt tokens by **75.7%**).
- **Progressive Disclosure L0/L1 (`view="compact"` + `fetch_evidence`) & CPU-only offline consolidation (`elephas/consolidate.py`)**: compact `ev://` handles and working briefs cut retrieval payloads by **62.7%** (and **97.7%** vs raw 112k-char distractor haystacks). Upgrading from an earlier package? Read the [upgrade notes](docs/upgrading.md).

## Measured on shipping hardware (v0.3.0, December 11, 2026)

### 1. 104k long-context & 3-cycle anti-compaction benchmark (CPU-only vs. DGX Spark GB10)

Reproduce on **any laptop (0 VRAM)** with `python examples/check_agent_amplification.py --cpu ...`, or on a **two-node Blackwell setup** with `--elephas-url`. A synthetic 3-cycle engineering history (~104k tokens, 24 active decisions including 4 three-step revision chains and colleague/vendor chatter) is compacted **3 times consecutively by the local model itself**, then graded on **20 hard bilingual tasks** (`NVIDIA Qwen3.8-Flash-Next-FP4-Local`, RTX PRO 6000, `--disable-thinking`).

| Regime (20 hard bilingual tasks, 24 decisions) | Overall | In-Domain | Compound Synth | Policy Audit | Avg Ret (In / OOD) | Avg Prompt Tokens | Cold First Turn | Retrieval Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_context_16k` (small-model / truncated window) | 8/20 | 2/14 | 1/6 | 1/4 | — | 15,892 | 1,195 ms | — |
| `real_compaction_3cycle` (3 real LLM compactions alone, GPU run / CPU run) | 13/20 · 15/20 | 7/14 · 9/14 | 1/6 · 3/6 | 2/4 · 3/4 | — | 551 | 317 ms | — |
| `full_long_context` (full ~104k history in prompt) | 20/20 | 14/14 | 6/6 | 4/4 | — | 104,110 | 6,740 ms | — |
| `naive_single_rag` — **Tier 0 CPU FTS5** (single-query top-4) | **16/20** | 10/14 | 4/6 | **2/4** | 3.86 / 1.50 | 217 | 306 ms | 0.8 ms |
| **`compaction_plus_elephas` — Tier 0 CPU FTS5 (0 GiB VRAM)** | **20/20** | **14/14** | **6/6** | **4/4** | 6.64 / 1.50 | 1,477 | **708 ms (9.5× faster)** | **3.1 ms** |
| `naive_single_rag` — **Tier 2 GB10 GPU** (unfiltered top-4) | 20/20 | 14/14 | 6/6 | 4/4 | 4.00 / **4.00** | 249 | 405 ms | 107.5 ms |
| **`compaction_plus_elephas` — Tier 2 DGX Spark GB10 (~4.2 GiB)** | **20/20** | **14/14** | **6/6** | **4/4** | **2.71 / 0.17** | **1,192 (87× smaller)** | **1,070 ms (6.3× faster)** | 397.9 ms\* |

\*Includes batched multi-facet Nemotron NVFP4+BF16 recall plus Nemotron cross-encoder semantic verification of the full 1,509-character compaction summary over SSH loopback.

**What each layer contributes (no hype, measured trade-offs):**
- **CPU-only `Elephas v0.3.0` (`0 GiB VRAM`, `3.1 ms` retrieval)** already rescues the Compaction Cliff (`15/20 → 20/20`), beats 16k sliding windows (`8/20 → 20/20`), and beats single-query FTS5 RAG (`16/20 → 20/20`, policy audit `2/4 → 4/4`) via multi-facet packing, standing `pinned` rules, and summary drift auditing.
- **Upgrading to DGX Spark GB10 (`~4.2 GiB`)** cuts in-domain retrieved notes by **60%** (`6.64 → 2.71`), cuts OOD retrieval bleed **9×** vs CPU (`1.50 → 0.17`) and **24×** vs unfiltered GPU RAG (`4.00 → 0.17`), adds cross-lingual semantic audit + pixel-level image recall, and leaves 100% of workstation VRAM for the local LLM.
- **Honest note on `full_long_context` and `naive_single_rag`**: on a 96 GB flagship model, 104k raw context also scored `20/20` (at 87× more tokens and 6.3×–9.5× slower cold start), and unfiltered GPU top-4 RAG scored `20/20` on this 24-note corpus while dumping 4 irrelevant notes on every OOD turn.

### 2. Public Academic Benchmark: LongMemEval (`n=60`, 20-session haystacks, 0-VRAM CPU)

Reproduce on **any CPU machine (0 GiB VRAM)** against any OpenAI-compatible endpoint:
`python examples/check_longmemeval.py --base-url http://127.0.0.1:18080/v1 --model <model> --limit 60 --sessions-per-question 20 --seed 42`

60 stratified questions across all 6 categories of official [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) (`longmemeval_oracle.json` + deterministically pooled real distractor sessions to 20 sessions per question, averaging **35,690 prompt tokens**; evaluated live on `qwen38-flash-next`, `--disable-thinking`, raw JSON in [`docs/longmemeval-results.json`](docs/longmemeval-results.json)):

| LongMemEval Regime (`n=60`, 20 real sessions/Q) | Overall | Temporal (15) | Multi-Sess (10) | Knowledge Upd (15) | Single User (10) | Pref (5) | Avg Tokens | Median LLM | Retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_haystack` (all 20 sessions stuffed in prompt) | 35/60 (**58.3%**) | 7/15 (46.7%) | 4/10 (40.0%) | **13/15 (86.7%)** | 6/10 (60.0%) | 2/5 (40.0%) | 35,690 | 2,460 ms | — |
| `naive_top3_rag` (flat top-3 lexical turns) | 36/60 (**60.0%**) | 9/15 (60.0%) | 1/10 (10.0%) | 12/15 (80.0%) | 8/10 (80.0%) | 2/5 (40.0%) | **1,083** | **348 ms** | 1.5 ms |
| **`elephas_cpu` (Tier-0 0-VRAM `context_pack` + RRF)** | **47/60 (78.3%)** | **13/15 (86.7%)** | **5/10 (50.0%)** | **13/15 (86.7%)** | **9/10 (90.0%)** | **3/5 (60.0%)** | **2,216 (-93.8%)** | **512 ms (4.8× faster)** | **3.6 ms** |

- **Why full 35k-token stuffing loses by 20 percentage points (`58.3% → 78.3%`)**: even on a 262k-context model, real multi-session conversational noise causes attention dilution on temporal ordering (`46.7% → 86.7%`, **+40 pp**) and cross-session synthesis. Elephas's multi-facet BM25-RRF `context_pack` extracts only the relevant chronologically ordered evidence in **3.6 ms on CPU**, cutting tokens **16.1×** and cutting LLM latency **4.8×**.
- **Why flat top-3 RAG collapses on multi-session synthesis (`1/10` vs `5/10`)**: single-query top-3 retrieval misses secondary facets spread across sessions; multi-facet packing raises `multi-session` **5×** without adding a single byte of VRAM.

### 3. Calibrated OOD abstention & trailing-noise pruning on DGX Spark GB10

Reproduce with `python examples/check_abstention.py`:

| Metric (`NVIDIA GB10`, Triton NVFP4 + GPU BF16 rerank) | Uncalibrated GPU (`v0.2.1` style) | Calibrated GPU (`v0.3.0` default) |
| --- | ---: | ---: |
| In-domain text Top-1 accuracy (EN + ZH, revisions) | 9/9 | **9/9** |
| Avg notes returned per in-domain query (lower = cleaner) | 7.0 | **1.0** |
| Out-of-domain (OOD) text clean abstentions (`[]`) | 0/12 (12/12 false positives) | **12/12 (0/12 false positives)** |
| Single-note sparse notebook OOD abstention | skipped reranker | **cleanly abstained** |
| Multimodal image recall Top-1 / OOD abstention (EN + ZH) | 4/4 / 0/4 | **4/4 / 4/4** |
| Median query latency (GB10, warm) | — | **36.8 ms** |

### 4. Three compute tiers — from CPU laptops to DGX Spark

| Deployment tier | Hardware requirement | What works |
| --- | --- | --- |
| **Tier 0 — CPU-only** | Any laptop / desktop / Arm64 (`0 GiB VRAM`, `<50 MB RAM`) | Full SQLite FTS5 `remember`, `recall`, `context_pack`, `checkpoint`, `resume`, `audit_summary`, `revisions`, caption + perceptual-hash image search (`3.1 ms` median pack+audit) |
| **Tier 1 — Shared GPU** | ~2.5 GiB free VRAM (`ELEPHAS_RERANK_DEVICE=cpu`) | NVFP4 GPU embeddings + pixel search + CPU BF16 calibrated reranking alongside another local LLM |
| **Tier 2 — Dedicated Blackwell plane** | ~4.2 GiB unified/VRAM (DGX Spark GB10 / RTX Spark / workstation GPU) | Both **Nemotron-3.5-Embed-1B-NVFP4** (1.2 GB on disk) and **Nemotron-3.5-Rerank-1B-BF16** on GPU (`check_blackwell.py` 6/6 top-1, 2/2 exact originals, `62.3 ms` first text query, `10.8 / 65.1 / 240.0 ms` warm image medians) |

Full raw measurements and historical v0.2.0 tables: [docs/validation.md](docs/validation.md) · [docs/v0.3.0-results.json](docs/v0.3.0-results.json) · [docs/blackwell-results.json](docs/blackwell-results.json).

## Anti-compaction workflow for every MCP agent

Elephas exposes one standard stdio MCP server usable by **Claude Code**, **Codex**, **Antigravity**, and **local Qwen / Hermes / OpenAI-compatible agents**:

1. **Pin durable truths & revisions (`remember`, `pinned=true`, `replaces=<id>`)**: store verbatim owner quotes, conditions, and corrections as append-only revision chains.
2. **Save a capsule before compaction (`checkpoint`)**: persist the active goal, exact next step, and explicitly **rejected dead-ends** so a compacted session never repeats failed paths.
3. **Assemble a bounded working set (`context_pack`)**: decomposes compound multi-constraint queries into sub-facets, attaches `CURRENT` vs `SUPERSEDED` diffs, appends standing `pinned` rules within `token_budget`, and abstains cleanly on OOD.
4. **Repair post-compaction drift (`resume` + `audit_summary`)**: pass the host's compaction summary (`summary=...`) to detect regressions to superseded literals and dropped constraints, while surfacing matching `original_image` receipts without bloating context with pixels.

### Install & connect (CPU works out of the box)

For native Windows Arm64, prepare the [OpenSSL build dependency](docs/blackwell.md#rtx-spark-on-windows-11-arm64) first.

```sh
# From PyPI (or replace `elephas-mcp` with `.[agent]` from a local checkout)
uv tool install elephas-mcp

# Codex (or zero-install: `codex mcp add elephas -- uvx elephas-mcp`)
codex mcp add elephas -- elephas-mcp

# Claude Code (or zero-install: `claude mcp add elephas -- uvx elephas-mcp`)
claude mcp add elephas -- elephas-mcp
```

Want automatic `PreCompact`, `SessionStart[compact]`, and `PostToolUse` (`obs://` spill) hooks in Claude Code? Drop in [`integrations/claude-code/settings.json`](integrations/claude-code/settings.json) — see [Zero-Friction Hooks Guide](docs/hooks.md). For Antigravity, Cursor, JSON MCP hosts, and remote SSH DGX Spark setup, see [docs/agents.md](docs/agents.md).

Run `uv run --locked --extra agent python examples/agent_memory.py` to exercise two real MCP sessions against one temporary SQLite database.

## Give your agent image recall on Blackwell

Attach permitted photos with `attach_image`, search by scene or caption with `find_images` (unrelated descriptions cleanly return `[]` in GPU mode), and fetch byte-identical files with `original_image`.

[DGX Spark and Linux RTX](docs/blackwell.md#dgx-spark-and-linux-workstations) · [RTX Spark on Windows Arm64](docs/blackwell.md#rtx-spark-on-windows-11-arm64) · [Other Blackwell devices](docs/blackwell.md#choose-your-machine)

## Inspect what the agent saved

Run `elephas serve` and open `http://127.0.0.1:7341` (or `elephas demo` / `elephas demo --gpu` for a separate sample notebook).

![Elephas’s browser view showing the matching flight portrait, its source and the original download](docs/blackwell-notebook.webp)

[Watch the walkthrough](docs/walkthrough.webp)

## Storage, safety, and Spark HTTP adapter

Text, images, revisions, and checkpoints live in SQLite (`~/.local/share/elephas/notebook.sqlite`, override with `ELEPHAS_HOME`); v0.2.x notebooks auto-migrate in place on open. `remember` blocks both explicit opt-outs and injected system/automation wrappers (`<heartbeat>`, `<automation...>`, `<system-reminder>`, `<environment_context>`).

For an existing HTTP Spark RAG service, set `ELEPHAS_SPARK_URL` and run `elephas recall "which format did I choose?" --spark --scope owner --json` (supports `--history` and `--allow-low-confidence`, preserving `abstained`, `retrieval_confidence`, and `epistemic_guidance`).

## Verify a checkout

```sh
uv run --locked --extra agent python -m unittest discover -s tests -v
uv run --locked --extra agent python examples/agent_memory.py
```

Reproduce the v0.3.0 measurements:

```sh
# CPU-only anti-compaction benchmark (0 VRAM, works with any OpenAI-compatible endpoint)
python examples/check_agent_amplification.py --base-url http://127.0.0.1:8000/v1 --model <model-id> --cpu

# Blackwell GPU checks (DGX Spark / RTX Blackwell)
ELEPHAS_TEST_NVFP4=1 python -m unittest discover -s tests -v
python examples/check_abstention.py
python examples/check_blackwell.py --rounds 5
```

---

## Part of the Blackwell Local Agent Stack

Elephas is the **calibrated memory & anti-compaction plane** in a modular stack for amplifying local and frontier agents ([portfolio overview](https://github.com/roldychn)):

- **Memory & Anti-Compaction (CPU / DGX Spark)**: [elephas](https://github.com/roldychn/elephas) — calibrated NVFP4 multimodal RAG, revision chains, `context_pack`, and compaction-drift repair over MCP
- **Local Model Serving & Eval**: [qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — paired capability, long-context, vision & speed benchmarks on DGX Spark and RTX PRO 6000
- **Observability**: [terminal-monitor](https://github.com/roldychn/terminal-monitor) — read-only terminal telemetry for local/remote GPUs, vLLM, and Codex/Hermes usage
- **Local Agents in Action**: [nightjar](https://github.com/roldychn/nightjar) (bounded local-model home-network watchman) · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life) (continuous embodied experiment on DGX Spark)

Elephas code uses the [Apache License 2.0](LICENSE). The photograph and fonts have [separate credits and licenses](elephas/assets/CREDITS.txt). NVIDIA distributes its model weights separately.
