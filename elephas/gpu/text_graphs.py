"""Bounded CUDA Graph replay for pinned, bidirectional NVFP4 text towers.

Use only in a dedicated inference process. During capture, no other thread in
the process may enqueue unrelated CUDA work. Keep the eager path as the oracle.
"""

import os
import threading
from collections import OrderedDict
from contextlib import nullcontext

_CAPTURE_LOCK = threading.RLock()


def _pool(hidden, mask):
    return hidden.masked_fill(~mask[..., None].bool(), 0).sum(1) / mask.sum(1)[:, None]


def _static_forward(tower, ids, mask, padded):
    import torch

    # In Transformers 5.6.2, tracing can turn the no-padding case into a
    # full 4-D mask. That changes GQA / SDPA dispatch. Preserve the eager
    # distinction without reading a device scalar or changing global flags.
    attn = mask[:, None, None, :].bool().expand(-1, 1, ids.shape[1], -1) if padded else None
    hidden = tower.embed_tokens(ids)
    positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
    rotary = tower.rotary_emb(hidden, position_ids=positions)
    for layer in tower.layers:
        hidden = layer(
            hidden, attention_mask=attn, position_ids=positions,
            position_embeddings=rotary, use_cache=False, is_causal=False,
        )
    return _pool(tower.norm(hidden), mask)


class _Slot:
    def __init__(self, tower, ids, mask, padded):
        import torch

        self.ids, self.mask = ids.clone(), mask.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=ids.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _static_forward(tower, self.ids, self.mask, padded)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = _static_forward(tower, self.ids, self.mask, padded)

    def replay(self, ids, mask):
        self.ids.copy_(ids)
        self.mask.copy_(mask)
        self.graph.replay()
        # A later call must never overwrite the caller's result. Clear the
        # reusable I/O buffers before accepting the next set of tokens.
        result = self.output.clone()
        self.ids.zero_()
        self.mask.zero_()
        self.output.zero_()
        return result


class TextGraphs:
    """At most eight slots per tower. No eviction, padding buckets or score reuse."""

    def __init__(self, capacity=None):
        if capacity is None:
            capacity = int(os.getenv("ELEPHAS_CUDA_GRAPHS", "0"))
        if type(capacity) is not int or not 0 <= capacity <= 8:
            raise ValueError("ELEPHAS_CUDA_GRAPHS must be an integer from 0 to 8")
        self.capacity = capacity
        self.lock = _CAPTURE_LOCK if capacity else nullcontext()
        self._slots = {}
        self._pending = OrderedDict()
        self._disabled = False
        self.replays = self.misses = self.rejections = 0

    def stats(self):
        with self.lock:
            return {
                "capacity": self.capacity, "slots": len(self._slots),
                "shapes": [list(key[:3]) for key in self._slots],
                "replays": self.replays, "eager_calls": self.misses,
                "rejections": self.rejections, "disabled": self._disabled,
            }

    def _promote(self, key):
        batch, width = key[:2]
        if (not self.capacity or self._disabled or len(self._slots) >= self.capacity
                or not (1 <= width <= 1024 and 1 <= batch <= 32 and batch * width <= 4096)):
            return False
        seen = self._pending.pop(key, 0) + 1
        if seen == 3:
            return True
        if len(self._pending) >= 64:
            self._pending.popitem(last=False)
        self._pending[key] = seen
        return False

    def _eligible(self, model, data):
        if not self.capacity or self._disabled or set(data) != {"input_ids", "attention_mask"}:
            return False
        import torch
        import transformers

        from .nvfp4_ops import packer_name

        ids, mask = data["input_ids"], data["attention_mask"]
        cfg = model.config.text_config
        return (
            transformers.__version__ == "5.6.2" and packer_name() == "triton"
            and ids.is_cuda and ids.device == mask.device and ids.ndim == 2 and ids.shape == mask.shape
            and ids.device.index == torch.cuda.current_device()
            and torch.cuda.current_stream() == torch.cuda.default_stream()
            and torch.is_inference_mode_enabled() and not torch.is_autocast_enabled()
            and not model.training and not cfg.is_causal and cfg.sliding_window is None and not cfg.use_cache
            and cfg._attn_implementation == "sdpa"
        )

    def pooled(self, model, data, *, padded):
        """Caller holds self.lock across transfers, inference and host readback."""
        mask = data["attention_mask"]

        def eager():
            self.misses += 1
            return _pool(model(**data).last_hidden_state, mask)

        if not self._eligible(model, data):
            return eager()
        import torch

        ids = data["input_ids"]
        key = (*ids.shape, padded, ids.device, ids.dtype, mask.dtype)
        slot = self._slots.get(key)
        if slot is not None:
            result = slot.replay(ids, mask)
            self.replays += 1
            return result
        if not self._promote(key):
            return eager()
        reference = eager()
        try:
            slot = _Slot(model.language_model, ids, mask, padded)
            replay = slot.replay(ids, mask)
            if torch.equal(reference, replay):
                self._slots[key] = slot
                return reference
        except (RuntimeError, NotImplementedError):
            # Never treat a failed capture as a success. Surface an unusable
            # CUDA context instead of trying to continue on a broken stream.
            torch.cuda.synchronize()
        self._disabled = True
        self.rejections += 1
        self._slots.clear()
        return reference
