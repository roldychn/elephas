"""Print the GPU memory the Elephas retrieval stack actually reserves.

Run from a checkout inside a configured Blackwell GPU environment, with
``ELEPHAS_EMBED_DIR`` and ``ELEPHAS_RERANK_DIR`` pointing at the official
checkpoint snapshots:

    python examples/vram_probe.py

The allocator numbers are maxima for this one process with both models on
the GPU. The device-level readings include every process on the device, so
their deltas also cover the CUDA context and any co-tenants.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from elephas.semantic import Semantic  # noqa: E402


def used_gib():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**30, 2)


def main():
    out = {}
    out["pre_used_gib"] = used_gib()
    stack = Semantic()
    out["runtime"] = stack.runtime
    torch.cuda.synchronize()
    out["post_load_used_gib"] = used_gib()

    texts = stack.encoder.encode_texts(
        ["Use A5 for print. Keep the PDF at A4.", "Batch the nightly export at 02:00."],
        role="document",
    )
    image = Image.open(
        Path(__file__).resolve().parent.parent / "elephas/assets/astronaut.png"
    ).convert("RGB")
    picture = stack.encoder.encode_image(image, role="document")
    score = stack.reranker.compute_score(
        [("What size did we settle on for print?", "Use A5 for print. Keep the PDF at A4.")]
    )
    torch.cuda.synchronize()

    out["post_workload_used_gib"] = used_gib()
    out["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    out["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    out["dims"] = [
        int(np.asarray(texts[0]).shape[-1]),
        int(np.asarray(picture).shape[-1]),
    ]
    out["rerank_score"] = round(float(score[0]), 4)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
