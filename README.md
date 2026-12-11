<!-- mcp-name: io.github.roldychn/elephas -->
# Elephas

*In Asimov's* Foundation*, an Elephas is the device that stores recordings and replays them untouched — memory a civilization can carry. Elephas hands that device to your agent.*

[![PyPI](https://img.shields.io/pypi/v/elephas-mcp?color=10b981&label=PyPI)](https://pypi.org/project/elephas-mcp/)
[![MCP Registry](https://img.shields.io/badge/MCP%20Registry-io.github.roldychn%2Felephas-06b6d4)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.roldychn%2Felephas/versions/latest)
[![CI](https://github.com/roldychn/elephas/actions/workflows/ci.yml/badge.svg)](https://github.com/roldychn/elephas/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/roldychn/elephas/blob/main/LICENSE)
[![Compute](https://img.shields.io/badge/Compute-0--VRAM%20CPU%20%7C%20Blackwell%20NVFP4-38bdf8)](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md)

[简体中文](https://github.com/roldychn/elephas/blob/main/README.zh-CN.md) · [Hooks & 1-Line Install](https://github.com/roldychn/elephas/blob/main/docs/hooks.md) · [Public Benchmarks](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md) · [Agent Guide](https://github.com/roldychn/elephas/blob/main/docs/agents.md) · [Blackwell Setup](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md)

**Stop `/compact` from silently erasing your project rules — and stop paying a 100k-token prefill tax.**

Elephas is an open-source, calibrated, anti-compaction local SQLite + multimodal memory server over standard **MCP** (`uvx elephas-mcp`) for **Cursor, Codex, Claude Code, Windsurf, Cline, Hermes, and local LLMs (Qwen / Ollama / vLLM)** — with optional one-line lifecycle hooks. Runs **0-VRAM on any laptop** (pure SQLite FTS5 + BM25-RRF) and scales to **2.6 GiB NVIDIA Blackwell Dual-NVFP4 (DGX Spark GB10)**.

![Live Elephas Anti-Compaction Rescue Demo](https://raw.githubusercontent.com/roldychn/elephas/main/docs/demo-compaction-rescue.webp)

---

## 30-Second Quickstart (0 GiB VRAM, No Repo Clone Needed)

```sh
# 1. Universal MCP server (zero install via uvx — works in Cursor, Windsurf, Cline, Codex, Claude Code)
claude mcp add elephas -- uvx elephas-mcp
codex mcp add elephas -- uvx elephas-mcp

# 2. Install automatic anti-compaction hooks (safe backup, idempotent, --uninstall reversible)
uv tool install elephas-mcp
elephas install claude-code --guide   # or: elephas install codex --guide

# 3. Verify SQLite schema, hook wiring, and end-to-end drift rescue (~14 ms)
elephas hook doctor
```

Want to inspect saved quotes, revision chains, and byte-identical images in a local browser first? Run `elephas demo` and open `http://127.0.0.1:7341`.

### Pick your track
- **Any MCP coding agent (Cursor / Codex / Claude Code / Windsurf / Cline / Hermes)** → [Zero-Friction Lifecycle Hooks](https://github.com/roldychn/elephas/blob/main/docs/hooks.md) (`PreCompact` auto-checkpoint, `SessionStart[compact]` auto-audit & inline drift repair, `PostToolUse` automatic `obs://` lossless spill with error-line highlights, plus [`integrations/`](https://github.com/roldychn/elephas/tree/main/integrations/)).
- **8k–16k local small models & 0-VRAM laptops** → Tier-0 pure SQLite FTS5 + multi-facet BM25-RRF (`0 GiB VRAM`, `~7 ms` retrieval) lifts official 109k LongMemEval-S accuracy **`4.0×`** over an 8k window (`19.0% → 76.0%`) while using **`64%` fewer tokens**.
- **DGX Spark GB10 / RTX Blackwell users** → Tier-2 runs **Dual-NVFP4** (`Nemotron-3.5-Embed-1B-NVFP4` + `Nemotron-3.5-Rerank-1B-NVFP4`, **`~2.6 GiB`**, zero `trust_remote_code`) for **`+7.5 pp`** semantic gain over CPU on LoCoMo (`+15.0 pp` over naive RAG), `12/12` OOD clean abstention (`31.2 ms`), and pixel-level image recall while leaving 100% of workstation VRAM for your local LLM ([Blackwell setup](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md)).

---

## Real Hardware Benchmarks (Reproducible, Blind Cross-Family Audited)

![Elephas Anti-Compaction, LongMemEval-S, and LoCoMo Results](https://raw.githubusercontent.com/roldychn/elephas/main/docs/compaction-cliff.svg)

### 1. Public Academic Benchmarks: Official `LongMemEval-S` (109k) & `LoCoMo` (ACL 2024)

Evaluated live on `qwen38-flash-next` (`--disable-thinking`) + DGX Spark GB10. To eliminate self-judge bias, **120 stratified non-exact LLM-judged answers** (60 LoCoMo + 60 LongMemEval-S, stripped of regime & judge labels) were blindly audited by a separate frontier model family (**Gemini**): **`119/120` agree (`99.2%`, Cohen's κ = `0.9831`, `0` pro-Elephas disagreements)**. Full per-category tables & honest failure attribution: [docs/benchmarks/README.md](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md).

| Benchmark & Regime | Overall Acc | Key Sub-Metrics | Avg Prompt Tokens | Median LLM | Retrieval |
| --- | ---: | --- | ---: | ---: | ---: |
| **LongMemEval-S** (`n=100`, ~48 real sessions, **108.9k** avg) — `windowed_8k` | 19.0% (19/100) | Knowledge-Upd 24% · Multi-Sess 10% | 6,235 | 718 ms | — |
| LongMemEval-S — `naive_top3_rag` (flat FTS5) | 71.0% (71/100) | Knowledge-Upd 80% · Temporal 60% | 1,085 | 424 ms | 2.4 ms |
| LongMemEval-S — `elephas_gb10_nvfp4` (3-pair chunks, strict `-3.68`) | 71.0% (71/100) | **Temporal 76%** · Single-Sess **100%** (Pref 38%\*) | **1,561 (-98.6%)** | **459 ms (15.6×)** | —\* |
| **LongMemEval-S — `elephas_cpu` (Tier-0, 0 GiB VRAM, BM25-RRF)** | **76.0% (76/100)** | **Knowledge-Upd 88%** (beats 109k Full!) · Temporal 72% | **2,227 (-98.0%)** | **560 ms (12.8×)** | **6.9 ms** |
| LongMemEval-S — `full_haystack` (109k ceiling) | 81.0% (81/100) | Knowledge-Upd 80% · Temporal 80% · Multi-Sess 60% | 108,857 | 7,173 ms | — |
| **LoCoMo ACL 2024** (`n=200`, 5 cats incl. Adversarial OOD) — `windowed_8k` | 41.0% (82/200) | Single-Hop 45% · Temporal 28% · OOD 95% | 6,993 | 539 ms | — |
| LoCoMo — `naive_top3_rag` (flat FTS5) | 48.0% (96/200) | Single-Hop 65% · Multi-Hop 15% · OOD 88% | 455 | 236 ms | 8.2 ms |
| **LoCoMo — `elephas_cpu` (Tier-0, 0 GiB VRAM)** | **55.5% (111/200)** | Single-Hop 73% · Multi-Hop 25% · **OOD 95%** | **1,054 (-95.1%)** | **296 ms (2.4×)** | **18.4 ms** |
| **LoCoMo — `elephas_gb10_nvfp4` (Tier-2 GB10 Dual-NVFP4, 2.6 GiB)** | **63.0% (126/200)** | **Single-Hop 78% · Temporal 70% (ties Full!) · Multi-Hop 43%** | **1,056 (-95.1%)** | **294 ms (2.5×)** | 411 ms |
| LoCoMo — `full_haystack` (22k ceiling) | 69.0% (138/200) | Single-Hop 90% · Temporal 70% · Multi-Hop 53% | 21,723 | 724 ms | — |

\*On LoCoMo (identical 2-turn chunking), Tier-2 GB10 improves `+7.5 pp` over CPU (`55.5% → 63.0%`). On LongMemEval-S, coarser 3-pair chunking + strict `-3.68` OOD pruning cut tokens further (`1,561`) and boosted `temporal` (`76%`), while pruning vague `preference` cues (`3/8` vs `6/8`) — full ablation in [docs/benchmarks/README.md](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md).

### 2. 104k 3-Cycle Real Compaction Cliff & Autonomous Observation Folding

Reproduce on 0 VRAM: `python examples/check_agent_amplification.py --base-url <url> --model <id> --cpu` (full breakdown & calibrated GB10 OOD tables in [docs/validation.md](https://github.com/roldychn/elephas/blob/main/docs/validation.md)).

| Regime (20 hard bilingual tasks, 24 decisions, 3 real LLM compactions) | Overall | Compound Synth | Policy Audit | Avg Ret (In/OOD) | Avg Tokens | Cold First Turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_context_16k` (truncated small window) | 8/20 | 1/6 | 1/4 | — | 15,892 | 1,195 ms |
| `real_compaction_3cycle` (3 real LLM `/compact` alone) | 13/20 · 15/20 | 1/6 · 3/6 | 2/4 · 3/4 | — | 551 | 317 ms |
| `naive_single_rag` — Tier-0 CPU FTS5 (top-4) | 16/20 | 4/6 | 2/4 | 3.86 / 1.50 | 217 | 306 ms |
| **`compaction_plus_elephas` — Tier-0 CPU (0 GiB VRAM)** | **20/20** | **6/6** | **4/4** | 6.64 / 1.50 | 1,477 | **708 ms (9.5×)** |
| **`compaction_plus_elephas` — Tier-2 DGX Spark GB10 (v0.3.0 BF16 rerank; Dual-NVFP4 is ~2.6 GiB)** | **20/20** | **6/6** | **4/4** | **2.71 / 0.17** | **1,192 (87×↓)** | **1,070 ms (6.3×)** |
| `full_long_context` (raw ~104k stuffed) | 20/20 | 6/6 | 4/4 | — | 104,110 | 6,740 ms |

- **Autonomous Observation Folding**: local Qwen given only folded `obs://` stubs + `expand_observation` autonomously expanded the exact target handles and scored **8/8 (100%)** vs **6/8** for naive 4-cycle compaction (`-75.7%` tokens).
- **Calibrated OOD Abstention (DGX Spark GB10)**: **12/12** text OOD & **4/4** multimodal image OOD clean abstentions (`[]`, `0` false positives vs `12/12` false positives uncalibrated; `31.2 ms` warm median).

---

## Why Elephas?

| Approach | Local / Zero Cloud | Survives `/compact` Drift | Explicit `revert` Lineage | Lossless Tool-Log Folding (`obs://`) | Calibrated OOD Abstention |
| --- | :---: | :---: | :---: | :---: | :---: |
| `CLAUDE.md` / `AGENTS.md` alone | Yes | Manual | No | No | N/A |
| Plain vector / FTS5 RAG | Optional | No | No (overwrites/duplicates) | No | No (returns noise on OOD) |
| Cloud Memory APIs | No (API keys / external DB) | Partial (lossy summaries) | No | No | Rarely |
| **Elephas (`uvx elephas-mcp`)** | **Yes (1 SQLite file, 0 VRAM)** | **Yes (auto-audit + inline repair)** | **Yes (`A→B→revert(B)→C`)** | **Yes (1–3 line stub + ms expand)** | **Yes (`12/12` GB10, `95%` LoCoMo)** |

---

## Core Capabilities (All Included in `elephas-mcp`)

| Primitive | MCP Tool / CLI | What it prevents |
| --- | --- | --- |
| **Append-only Revisions + `revert`** | `remember(replaces=...)`, `revert_memory` | Stale drafts resurrecting after compaction; supports full `A → B → revert(B) → C` multi-branch lineage |
| **Write-Time Symbolic Conflict Check** | `remember(check_conflicts=true)` | Zero-LLM detection of port/IP/DB/framework flips (`contested_with` edges) |
| **Compaction-Proof `pinned` + Audit** | `context_pack`, `checkpoint`, `resume` | Drops & regressions in prose `/compact` summaries caught & repaired inline inside `token_budget` |
| **Lossless Observation Masking** | `spill_observation`, `expand_observation` | Bulky tool logs folded to 1–3 line `obs://` stubs + inline error highlights; exact lines recoverable anytime |
| **Progressive Disclosure L0/L1** | `context_pack(view="compact")`, `fetch_evidence` | Cuts retrieval payloads by **62.7%** (`ev://` handles + batch verbatim drill-down) |
| **Zero-Friction Hooks + Installer** | `elephas install`, `elephas hook doctor` | Agents forgetting to call memory tools manually (`PreCompact` / `SessionStart` / `PostToolUse`) |
| **Multimodal Original Recall** | `attach_image`, `find_images`, `original_image` | Returns byte-identical original images on demand (caption + pHash on CPU; pixel NVFP4 on Blackwell) |

---

## Documentation & Verification

- **Guides**: [Hooks & 1-Line Install](https://github.com/roldychn/elephas/blob/main/docs/hooks.md) · [Agent MCP Guide](https://github.com/roldychn/elephas/blob/main/docs/agents.md) · [Blackwell & Windows Arm64 Setup](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md) · [Upgrading](https://github.com/roldychn/elephas/blob/main/docs/upgrading.md)
- **Benchmarks & Audits**: [Public Benchmarks (LongMemEval-S + LoCoMo + Blind Audit)](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md) · [Historical Validation (v0.1–v0.3)](https://github.com/roldychn/elephas/blob/main/docs/validation.md)
- **Verify a checkout**:
  ```sh
  uv run --locked python -m unittest discover -s tests -v
  uv run --locked python examples/agent_memory.py
  ```

## Part of the Blackwell Local Agent Stack

- **Memory & Anti-Compaction**: [elephas](https://github.com/roldychn/elephas) — calibrated multimodal RAG, revision/`revert` lineage, `obs://` folding, and lifecycle hooks over MCP
- **Local Model Serving & Eval**: [qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — paired capability, long-context, vision & speed benchmarks on DGX Spark and RTX PRO 6000
- **Observability**: [terminal-monitor](https://github.com/roldychn/terminal-monitor) — read-only terminal telemetry for local/remote GPUs, vLLM, and Codex/Hermes
- **Local Agents in Action**: [nightjar](https://github.com/roldychn/nightjar) · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life)

Elephas code is [Apache License 2.0](https://github.com/roldychn/elephas/blob/main/LICENSE). Sample photograph and fonts have [separate credits](https://github.com/roldychn/elephas/blob/main/elephas/assets/CREDITS.txt). NVIDIA distributes its model weights separately.
