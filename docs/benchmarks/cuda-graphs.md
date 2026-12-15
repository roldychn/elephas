# CUDA Graph replay on DGX Spark

On one NVIDIA GB10, a single text embedding took **8.16 ms** at the median in eager mode and **4.83 ms** after capture. Reranking eight passages of mixed lengths took **12.00 ms** and **9.26 ms**. These are synchronized, in-process Elephas text calls with changing inputs. A notebook lookup also does retrieval, storage and sometimes network I/O.

## Reproduce the comparison

Use an isolated Linux environment on a compatible Blackwell GPU. The commands below match the tested PyTorch build. Check the [embedding](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) and [reranking](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) model cards before downloading. If you already have the pinned snapshots, set the two directory variables directly. The benchmark loads both models locally.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'elephas-mcp[models]==0.8.0'
export ELEPHAS_EMBED_DIR="$(hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f)"
export ELEPHAS_RERANK_DIR="$(hf download nvidia/Nemotron-3.5-Rerank-1B-NVFP4 --revision 0f4b9b908e6ea0ae6669e9158672f899ef9fb307)"
python -m elephas.gpu.bench_graphs --runs 50 > run1.json
```

Repeat the last command in two new Python processes with separate filenames to match the sample size. From the source release, use `python scripts/summarize_graphs.py run1.json run2.json run3.json` for your own measurements or omit the filenames to recompute the table below. [Benchmark code](../../elephas/gpu/bench_graphs.py) · [Replay code](../../elephas/gpu/text_graphs.py) · [Three raw runs](cuda-graphs-gb10.json)

## Results

DGX Spark GB10, SM 12.1, PyTorch 2.11.0+cu130, Transformers 5.6.2, Triton activation packing. Each row pools 150 paired calls from three processes. Times are in milliseconds. p95 uses nearest rank. Percentages use unrounded medians.

| Call | Batch × tokens | Padding | Eager p50 | Replay p50 | Eager p95 | Replay p95 | Lower median |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Embed | 1 × 28 | No | 8.16 | 4.83 | 8.65 | 5.49 | 40.8% |
| Embed | 8 × 28 | No | 9.56 | 7.09 | 11.06 | 7.87 | 25.8% |
| Embed | 8 × 28 | Yes | 10.29 | 7.45 | 11.16 | 8.23 | 27.6% |
| Rerank | 1 × 36 | No | 7.70 | 5.29 | 8.38 | 5.93 | 31.3% |
| Rerank | 8 × 36 | No | 11.15 | 8.69 | 12.15 | 9.49 | 22.1% |
| Rerank | 8 × 36 | Yes | 12.00 | 9.26 | 13.52 | 10.26 | 22.8% |

All **900 paired outputs** were exactly equal under `numpy.array_equal`. This checks the tested inputs on this machine. It does not establish general numerical equivalence on other GPU or software combinations.

- We alternated which mode ran first for each pair. Both modes used identical inputs in each pair. The next pair changed the text, and mixed batches changed the padding pattern even after sorting. The benchmark calls `encode_texts` and `logits` directly. It disables the score cache and checks the replay counter.
- Each interval includes formatting, tokenization, transfers, the forward pass, pooling, normalization or final scoring, and host readback. Model loading, kernel warmup, capture and five extra correctness checks per shape are outside the timed pairs. There is no vector search, HTTP round trip or LLM generation.
- The capture call, including the ordinary reference, warmup and comparison, took **50.77–72.25 ms**. Subtracting the eager median and dividing by per-call median savings gives about **18–23 further replays** to recover that cost. A stream of mostly unique shapes may never do so.
- The six slots together increased PyTorch's **reserved** GPU memory by **238 MiB** after clearing unused allocator blocks at each measurement. Peak **allocated** memory was 2,630.29 MiB in each run. These metrics overlap. They do not measure total system memory on a shared-memory device.

## What went wrong in the first attempt

For an unpadded batch, an eager SDPA call received no mask and used grouped-query attention. Under graph capture, the model wrapper produced a 4-D mask and changed that dispatch. Even with identical tokens, the outputs differed. A second trap was the causal default when calling the decoder layers directly.

The final implementation decides padding from CPU tokenizer output. For these bidirectional towers it passes `is_causal=False`, keeps unpadded attention mask-free, and rebuilds a boolean key mask from a fresh 2-D mask for padded batches. It copies new token IDs and masks into stable buffers, replays the text layers and mean pooling, and clones the output before reusing those buffers. The initial replay must match the ordinary pooled output exactly. A mismatch disables replay for that tower.

## When to enable it

`ELEPHAS_CUDA_GRAPHS=0` is the default. Try `ELEPHAS_CUDA_GRAPHS=3 ELEPHAS_RERANK_SCORE_CACHE_MAX=0 elephas serve --gpu` in a dedicated inference process. Check `/api/info` under `gpu.text_graphs` for admitted shapes, replay counts and rejections. The benchmark switches modes internally. A regular deployment can keep its score cache.

Each tower admits up to the configured number of recurring shapes (1–8) on the third encounter, with distinct slots for padded and unpadded inputs. The current limits are 32 rows, width 1,024 and 4,096 tokens including padding. Full caches fall back to eager on new shapes. There is no eviction. This path requires Triton packing and Transformers 5.6.2. Images, CPU reranking and non-default streams stay eager. Do not run unrelated CUDA work in the same process during capture. See [PyTorch's capture constraints](https://docs.pytorch.org/docs/2.11/notes/cuda.html#constraints).
