"""Compare real uncached public text APIs on a local, isolated Blackwell GPU."""

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path


def samples(index, batch, padded):
    # The longest row stays the same width. Other lengths change *after*
    # sorting as well, so copying just the token IDs would not pass this test.
    texts = []
    for row in range(batch):
        copies = 7 if row == 0 or not padded else (index + row * row) % 7
        texts.append(
            f"Restore task {index:04d} for project {row:02d} and verify"
            + " release" * copies + " notes before proceeding."
        )
    split = index % batch
    return texts[split:] + texts[:split]


def summary(values):
    return {
        "median_ms": round(statistics.median(values), 4),
        "p95_ms": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def measure(torch, model, graphs, request):
    model.graphs = graphs
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = request()
    torch.cuda.synchronize()
    return result, round((time.perf_counter_ns() - start) / 1e6, 4)


def benchmark(torch, model, name, runs):
    import numpy as np

    from .text_graphs import TextGraphs

    eager = TextGraphs(0)
    graphs = TextGraphs(3)
    results = []
    for batch, padded in ((1, False), (8, False), (8, True)):
        def request_for(index, batch=batch, padded=padded):
            texts = samples(index, batch, padded)
            if name == "embed":
                return lambda: model.encode_texts(texts)
            pairs = [("Which release needs verification?", passage) for passage in texts]
            return lambda: model.logits(pairs)

        def compare(left, right):
            if not np.array_equal(left, right):
                raise RuntimeError(f"{name} eager/replay mismatch")

        # Warm kernels separately and count the third hit's validation cost.
        for i in range(5):
            measure(torch, model, eager, request_for(i))
        for i in range(2):
            call = request_for(i)
            compare(measure(torch, model, eager, call)[0], measure(torch, model, graphs, call)[0])
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        call = request_for(2)
        reference, _ = measure(torch, model, eager, call)
        checked, capture = measure(torch, model, graphs, call)
        compare(reference, checked)
        if len(graphs.stats()["shapes"]) != len(results) + 1:
            raise RuntimeError("Expected a validated graph. Check device, model and dependency versions.")
        gc.collect()
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved() - before
        for i in range(3, 8):
            call = request_for(i)
            compare(measure(torch, model, eager, call)[0], measure(torch, model, graphs, call)[0])
        pairs = []
        previous = None
        replays = graphs.replays
        for i in range(runs):
            call = request_for(i + 8)
            # Counterbalance order, with identical data for each pair.
            tests = [eager, graphs] if i % 2 == 0 else [graphs, eager]
            observations = {mode: measure(torch, model, mode, call) for mode in tests}
            reference, baseline = observations[eager]
            actual, elapsed = observations[graphs]
            compare(reference, actual)
            if previous is not None and np.array_equal(previous, reference):
                raise RuntimeError("Expected a changing result when the test input changed")
            previous = reference
            pairs.append([baseline, elapsed])
        if graphs.replays - replays != runs:
            raise RuntimeError("Unexpected eager fallback during the replay measurement")
        baseline = summary([p[0] for p in pairs])
        replay = summary([p[1] for p in pairs])
        saved = baseline["median_ms"] - replay["median_ms"]
        cost = max(0, capture - baseline["median_ms"])
        results.append({
            "tower": name, "shape_batch_tokens_padded": graphs.stats()["shapes"][-1],
            "eager": baseline, "replay": replay, "matching_pairs": runs,
            "capture_call_ms": capture, "extra_reserved_mib": round(reserved / 2**20, 2),
            "estimated_replays_to_break_even": math.ceil(cost / saved) if saved > 0 else None,
            "paired_ms_eager_replay": pairs,
        })
    # A full cache must fall back, without eviction or replay of a different shape.
    texts = ["A new width for this request.", "A shorter request."]
    if name == "embed":
        def novel():
            return model.encode_texts(texts)
    else:
        def novel():
            return model.logits([("New query", text) for text in texts])
    count = graphs.replays
    compare(measure(torch, model, eager, novel)[0], measure(torch, model, graphs, novel)[0])
    if graphs.replays != count or graphs.stats()["slots"] != 3:
        raise RuntimeError("Unexpected graph reuse on a new shape")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=50, help="matched pairs per shape (even, 10 to 1000)")
    args = parser.parse_args()
    if not (10 <= args.runs <= 1000 and args.runs % 2 == 0):
        parser.error("--runs must be an even integer between 10 and 1000")
    if not all(os.getenv(key) for key in ("ELEPHAS_EMBED_DIR", "ELEPHAS_RERANK_DIR")):
        parser.error("Set ELEPHAS_EMBED_DIR and ELEPHAS_RERANK_DIR to the pinned local NVFP4 snapshots")

    os.environ["ELEPHAS_RERANK_SCORE_CACHE_MAX"] = "0"
    os.environ["ELEPHAS_CUDA_GRAPHS"] = "0"
    import torch
    import transformers

    from .nemotron_reranker import NVFP4_REVISION, NemotronReranker
    from .nvfp4_embed import REVISION, Encoder
    from .nvfp4_ops import packer_name

    embed_path = Path(os.environ["ELEPHAS_EMBED_DIR"])
    rerank_path = Path(os.environ["ELEPHAS_RERANK_DIR"])
    if embed_path.name != REVISION or rerank_path.name != NVFP4_REVISION:
        parser.error("Use the exact pinned NVFP4 snapshot directories")
    models = [("embed", Encoder(embed_path)), ("rerank", NemotronReranker(rerank_path))]
    report = {
        "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "transformers": transformers.__version__, "packer": packer_name(),
        "embed_revision": REVISION, "rerank_revision": NVFP4_REVISION, "score_cache": False,
        "runs_per_case": args.runs, "cases": [],
    }
    for name, model in models:
        report["cases"].extend(benchmark(torch, model, name, args.runs))
    report["new_shape_checks"] = len(models)
    report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
