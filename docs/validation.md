# Validation

## Checks you can reproduce

From this checkout:

```sh
uv run python -m unittest discover -s tests -v
uv run --locked --extra agent python examples/agent_memory.py
```

The CPU suite exercises correction races, replayed events, historical and owner-scoped recall, revision pagination, quote provenance, selective attachment consent and original-byte recovery.

On a configured Blackwell device, also run:

```sh
python examples/check_blackwell.py
```

The GPU example starts a temporary server, uploads a flight portrait, a screenshot and two print decisions, then checks two scene descriptions, two image queries and two text queries over HTTP. Both images have neutral captions. It downloads and compares both originals byte for byte. The two text candidates exercise the reranker. Use `python examples/check_blackwell.py --rounds 5` to reproduce the table.

## Agent client verification

A Codex CLI 0.172.0 app-server client discovered and called all six standard MCP tools. The checks ran once with a workstation CPU server and once with the same client launching a DGX Spark GB10 GPU server over SSH. Each run used two separate Codex client processes and one temporary or dedicated test notebook.

The first client recorded an A4 print decision, linked the correction to A5 with a PDF exception, and saved two public images. A separate opt-out write was rejected. The second client retrieved the current quote and source, traced both revisions and recovered the 791,555-byte flight portrait exactly. The CPU image lookup used captions. On the Spark, both captions were neutral attachment labels and the visual query ranked the portrait first. Calls were issued explicitly through the client tool API. The choice of when to call a tool in ordinary conversation depends on the host agent and its instructions.

## Calibrated abstention & long-context amplification results for 0.3.0

Measured on **December 11, 2026** on real shipping hardware. Raw machine outputs are archived in [v0.3.0-results.json](v0.3.0-results.json). Historical 0.2.0 and 0.1.0 readings below remain unmodified.

### DGX Spark GB10 — retrieval, parity, and abstention (`v0.3.0`)

- **NVFP4 kernel parity (`ELEPHAS_TEST_NVFP4=1`)**: `test_reference_codes_and_scales` passed on NVIDIA GB10 (`torch 2.11.0+cu130`, `transformers 5.6.2`, `triton 3.6.0`). All 16 runnable tests passed on the GPU environment (1 MCP-client test skipped where the `agent` extra was not installed; all 16 CPU + MCP tests passed on the workstation checkout).
- **Classic 6-case Blackwell retrieval (`examples/check_blackwell.py --rounds 5`)**: `6/6` top-1 hits, `2/2` byte-identical originals. First uncached paper question: **62.3 ms** (`startup_s: 32.23`). Warm medians: `scene_1` **10.8 ms**, `image_1` **65.1 ms**, `scene_2` **33.3 ms**, `image_2` **240.0 ms**, `paper` **35.9 ms**, `binding` **12.0 ms**.
- **Calibrated abstention & noise pruning (`examples/check_abstention.py`)**:

| Check (NVIDIA GB10, Triton NVFP4 + GPU BF16 rerank, `min_rerank_logit=-3.68`, `min_image_cosine=0.20`) | Uncalibrated (`allow_low_confidence=True`) | Calibrated (`v0.3.0` default) |
| --- | ---: | ---: |
| In-domain text Top-1 (EN + ZH, revisions) | 9/9 | **9/9** |
| Avg notes returned per in-domain query | 7.0 | **1.0** |
| OOD text clean abstentions (`[]`) | 0/12 (12/12 false positives) | **12/12 (0/12 false positives)** |
| Override escape hatch tagged `low_confidence_match` | — | **12/12** |
| Single-note notebook (in-domain hit / OOD abstain) | — | **True / True** |
| Multimodal image Top-1 (EN + ZH) | 4/4 | **4/4** |
| Multimodal image OOD clean abstentions | 0/4 | **4/4** |
| Median query latency (21 text queries, warm) | — | **36.8 ms** |

### 104k long-context & 3-cycle anti-compaction benchmark: CPU-only vs. DGX Spark GB10 (`examples/check_agent_amplification.py`)

Synthetic 3-cycle engineering history (`420,864` chars, ~104k prompt tokens, 24 active owner decisions including 4 three-step revision chains and 4 colleague/vendor chatter entries) evaluated on 20 hard bilingual QA cases (3-step revisions, 4-constraint compound synthesis, policy-violation audits, and near-miss OOD distractors). Local inference ran `NVIDIA Qwen3.8-Flash-Next-FP4-Local` (`--disable-thinking`, `max_tokens=640`) via vLLM on an RTX PRO 6000 Blackwell Workstation Edition (96 GB). The local model performed 3 consecutive real compactions across the 3 cycles (`compaction_total_llm_ms: 10,958 ms` GPU run / `10,687 ms` CPU run, final summary ~1,510 chars).

| Mode & tier (20 hard bilingual tasks) | Overall | In-Domain | 3-Step Rev | Compound Synth | Policy Audit | OOD Abstain | Avg Ret (In/OOD) | Avg Prompt Tokens | Cold First Turn | Median Latency | Retrieval Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_context_16k` | 8/20 | 2/14 | 0/4 | 1/6 | 1/4 | 6/6 | — | 15,892 | 1,195.1 ms | 1,275.3 ms | 0.0 ms |
| `real_compaction_3cycle` (GPU run) | 13/20 | 7/14 | 4/4 | 1/6 | 2/4 | 6/6 | — | 551 | 317.1 ms | 654.7 ms | 0.0 ms |
| `real_compaction_3cycle` (CPU run) | 15/20 | 9/14 | 3/4 | 3/6 | 3/4 | 6/6 | — | 551 | 318.9 ms | 565.5 ms | 0.0 ms |
| `full_long_context` | 20/20 | 14/14 | 4/4 | 6/6 | 4/4 | 6/6 | — | 104,110 | 6,739.6 ms | 1,279.0 ms | 0.0 ms |
| `naive_single_rag` — Tier 0 CPU FTS5 | 16/20 | 10/14 | 4/4 | 4/6 | 2/4 | 6/6 | 3.86 / 1.50 | 217 | 305.9 ms | 401.4 ms | 0.8 ms |
| **`compaction_plus_elephas` — Tier 0 CPU FTS5 (0 VRAM)** | **20/20** | **14/14** | **4/4** | **6/6** | **4/4** | **6/6** | 6.64 / 1.50 | 1,477 | **708.1 ms** | **849.8 ms** | **3.1 ms** |
| `naive_single_rag` — Tier 2 GB10 GPU (`limit=4`, unfiltered) | 20/20 | 14/14 | 4/4 | 6/6 | 4/4 | 6/6 | 4.00 / 4.00 | 249 | 405.3 ms | 607.8 ms | 107.5 ms |
| **`compaction_plus_elephas` — Tier 2 DGX Spark GB10** | **20/20** | **14/14** | **4/4** | **6/6** | **4/4** | **6/6** | **2.71 / 0.17** | **1,192** | **1,070.3 ms** | **1,136.6 ms** | 397.9 ms |

**Key findings & honest caveats:**
- **Tier 0 CPU-only (`0 GiB VRAM`)**: `Elephas v0.3.0 resume()` rescued the 3-cycle compaction cliff (`15/20 → 20/20`), beat 16k windowed context (`8/20 → 20/20`), and beat single-query FTS5 RAG (`16/20 → 20/20`, policy audit `2/4 → 4/4`) in **3.1 ms** retrieval latency (`708.1 ms` cold start, `9.5×` faster than 104k raw context).
- **Tier 2 DGX Spark GB10 (`~4.2 GiB`)**: rescued the 3-cycle compaction cliff (`13/20 → 20/20`, compound synthesis `1/6 → 6/6`), cut in-domain retrieved notes **60%** vs CPU (`6.64 → 2.71`), cut OOD bleed **9×** vs CPU (`1.50 → 0.17`) and **24×** vs unfiltered GPU RAG (`4.00 → 0.17`), and ran full Nemotron semantic verification of the 1,509-char compaction summary inside `397.9 ms` median round-trip over SSH loopback.
- On this 96 GB workstation model, `full_long_context` also scored `20/20` (at 87× more prompt tokens and 6.3×–9.5× slower cold prefill; turns 2–20 benefited from vLLM prefix caching), and unfiltered GPU `naive_single_rag` scored `20/20` on this 24-note library while injecting 4.0 irrelevant notes on every OOD turn.
- All 21 unit tests (19 runnable GPU tests on GB10 including `ELEPHAS_TEST_NVFP4=1` parity, plus 20 CPU+MCP tests on the workstation checkout) passed.

### Two-node 54k single-fact offloading check (`v0.3.0`)

Synthetic 500-turn project transcript (`222,806` chars, ~54k prompt tokens) containing 8 owner decisions (4 revised later) and 3 third-party reference notes, evaluated on 16 bilingual QA cases (8 in-domain + 8 OOD, including 4 near-miss distractors). Local inference ran `NVIDIA Qwen3.8-Flash-Next-FP4-Local` via vLLM on an RTX PRO 6000 Blackwell Workstation Edition (96 GB); Elephas v0.3.0 ran on NVIDIA DGX Spark GB10 over an SSH loopback tunnel.

| Mode & setting | Pass (16 QA) | Avg Retrieved (In / OOD) | Avg Prompt Tokens | First Turn (Cold) | Median Latency | p95 Latency | Median Spark Retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long-context only, direct (`--disable-thinking`) | 16/16 | 0 / 0 | 54,357 | 3,714.8 ms | 604.2 ms | 777.8 ms | 0.0 ms |
| Uncalibrated GPU RAG, direct | 16/16 | 8.0 / 8.0 | 381 | 349.2 ms | 359.4 ms | 420.0 ms | 79.8 ms |
| **Calibrated GPU RAG (`v0.3.0`), direct** | **16/16** | **1.0 / 0.12** | **153.7** | **459.4 ms** | **322.6 ms** | **459.4 ms** | **56.9 ms** |
| Long-context only, thinking (`max_tokens=1024`) | 16/16 | 0 / 0 | 54,393 | 4,303.5 ms | 1,416.8 ms | 2,776.4 ms | 0.0 ms |
| Uncalibrated GPU RAG, thinking | 16/16 | 8.0 / 8.0 | 417 | 716.0 ms | 720.1 ms | 1,124.5 ms | 88.4 ms |
| **Calibrated GPU RAG (`v0.3.0`), thinking** | **16/16** | **1.0 / 0.12** | **189.7** | **710.8 ms** | **964.6 ms** | **2,941.0 ms** | **82.4 ms** |

**Scope & honest caveats:**
- On this 16-question synthetic corpus with sufficient output budget, the 96 GB workstation model scored 16/16 in all three regimes. The measured gain on this hardware is dramatic **long-context offloading** (287×–354× fewer prompt tokens, 6.1×–8.1× faster cold first turn, 1.9× faster warm direct median, and 100% of workstation VRAM preserved for the LLM) plus **noise elimination** (`8.0` → `1.0` in-domain notes, `8.0` → `0.12` OOD notes).
- In the long-context baseline, turns 2–16 reused vLLM's automatic prefix cache for the identical 54k transcript; turn 1 reflects cold prefill.
- With thinking enabled on calibrated OOD abstentions, the model occasionally spent additional reasoning tokens verifying the empty-memory state (driving thinking `p95` to `2,941.0 ms`), whereas direct mode stayed at `459.4 ms` p95.
- One near-miss OOD question (`"body font size ... Atlas handbook"`) surfaced the `"Atlas handbook print edition"` note (just above `-3.68`); the model still abstained accurately because the retrieved quote did not specify a font size.

## Blackwell hardware results for 0.2.0

The six distinct queries returned the expected item first and both files matched their originals in all five completed runs below. Times are milliseconds on the loopback HTTP API. The three image columns show the median of five timed repetitions after one warm-up. The last column is the first uncached paper-size question with both decisions eligible for reranking. Repeated text queries can reuse reranker scores. The first scene request also builds the index. [Individual readings and runtime reports](blackwell-results.json)

| Machine and release | Activation packer / text reranker placement | Describe portrait | Match portrait by image | Match screenshot by image | First paper question |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 · 0.1.0 | Triton / GPU | 10.0 | 67.2 | 235.9 | 55.4 |
| GB10 · 0.2.0 | Triton / GPU | 11.2 | 68.1 | 240.3 | 75.4 |
| GB10 · 0.2.0 | PyTorch / GPU | 32.0 | 194.5 | 701.9 | 85.1 |
| RTX PRO 6000 · 0.2.0 | Triton / CPU | 11.1 | 39.5 | 80.6 | 114.6 |
| RTX PRO 6000 · 0.2.0 | PyTorch / CPU | 27.1 | 84.7 | 141.7 | 121.7 |

- **DGX Spark GB10.** Both models ran on the GPU. The original and new Linux defaults produced the same six first-place results. The portable PyTorch packer also passed, with higher image-query latency in this small workload.
- **RTX PRO 6000 Blackwell Workstation Edition.** A separate inference job occupied most of the card. Elephas’s test process had a 2500 MiB PyTorch allocation cap. Version 0.1.0 failed to load both models in that budget. Version 0.2.0 completed all six cases with GPU encoding, host BF16 reranking and eight CPU threads. Minimum VRAM for other workloads remains unmeasured. A Chromium client also searched by scene and downloaded the exact original.
- **Kernel parity.** On both Linux GPUs the two packers produced identical valid E2M1 bytes and FP8 block scales on six shape/scale combinations, including rounding ties, zero blocks and padded rows. The full suite passed 10/10 on each device. To reproduce, run `ELEPHAS_TEST_NVFP4=1 python -m unittest discover -s tests -v` in a configured Linux GPU environment.
- **Dual-NVFP4 upgrade & memory footprint (GB10, 2026-12-11, v0.5.1).** Upgrading the default text reranker from `Nemotron-3.5-Rerank-1B-BF16` to `nvidia/Nemotron-3.5-Rerank-1B-NVFP4` (`0f4b9b908e6ea0ae6669e9158672f899ef9fb307`, 218 NVFP4 + 64 MXFP8 projections via Blackwell `scaled_mm`, zero `trust_remote_code`) reduced combined GPU memory measured by `python examples/vram_probe.py` from `4.22 GiB` down to **`2.62 GiB` allocated / `2.65 GiB` reserved** with the Triton packer (**`-38%` VRAM**) and **`2.69 GiB` allocated / `2.75 GiB` reserved** with the portable PyTorch packer. Both NVFP4 (`pack_activation` vs `pack_torch`) and MXFP8 (`pack_mxfp8_activation` vs `pack_mxfp8_torch`) passed bit-exact (`rtol=0, atol=0`) parity tests (`ELEPHAS_TEST_NVFP4=1 python -m unittest tests/test_blackwell.py -v`). On `examples/check_blackwell.py --rounds 5`, all 6/6 unique top-1 checks and 2/2 exact original-byte checks passed with warm text-rerank medians dropping from `75.4 ms` (BF16) to **`14.3–33.2 ms`** (NVFP4+MXFP8). On `examples/check_abstention.py` with the calibrated NVFP4 gate (`-3.73`), Dual-NVFP4 achieved **`9/9` in-domain top-1 (`1.0` avg hits)**, **`12/12` OOD text clean abstentions**, **`4/4` image top-1**, **`4/4` image OOD clean abstentions**, and **`31.2 ms` median query latency**.
- **Memory footprint (GB10, 2026-11-28).** With both models on the GPU and the Triton packer, `python examples/vram_probe.py` measured a 4.22 GiB peak allocation and 4.25 GiB reserved in the torch allocator across two text encodes, one image encode and one rerank. Device-level usage rose 5.1 GiB at load and 6.1 GiB after the workload on a machine with other GPU tenants, covering the CUDA context and allocator slack. The encoder checkpoint is 1.2 GB on disk at NVFP4 against 3.0 GB for the same official 1B checkpoint at BF16. The 2.5 GiB capped RTX PRO 6000 row above shows the CPU-reranker placement holding the GPU allocation under a quarter of that.
- **RTX Spark N1X.** A binary-only resolver found all 43 dependencies for native Windows Arm64 CPython 3.12, including NVIDIA CUDA 13.4 wheels and safetensors 0.8.0. The Windows packer ran end to end on the two Linux GPUs. A physical N1X, its Windows driver and its actual retrieval latency remain unverified.
- **Other Blackwell devices.** The hardware guide identifies candidates by compute capability. Device-specific results require an actual kernel check and the HTTP retrieval run.

## What was exercised for 0.1.0

| Boundary | Observed result |
| --- | --- |
| GB10 pixel search, public fixture | Both scene descriptions retrieved the expected image first. Both image queries returned the matching original. |
| Selected conversation import | A real native option reply was paired with its actual question, timestamp and owner quote. |
| Independent GPU notebook | Seven phrasings of two real decisions retrieved the correct source first in all seven cases. This small check used four actual owner receipts plus the public demo and an attachment. |
| Existing Spark service | The portable read-only client and the existing CLI returned identical ordered IDs for seven owner-scoped questions. |
| Browser | Chromium on Linux exercised owner search, revision history, original-byte download, adding and correcting a memory. The mobile check used a 390-pixel viewport. |
| Agent boundary | An MCP SDK client initialized a real stdio server, wrote and recalled a quote, checked a non-retention request, and round-tripped an image. |

The private conversations and attachment used in the integration checks are excluded from the distribution. These figures do not establish accuracy on other users' libraries or throughput at scale. The small-notebook check and the existing service use different corpora. Physical mobile devices, non-Blackwell GPU backends and hosted GitHub Actions runs have not been verified in this release.
