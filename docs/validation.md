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
