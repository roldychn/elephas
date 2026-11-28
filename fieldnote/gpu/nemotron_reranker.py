"""Text reranking on the pinned Nemotron-3.5 BF16 checkpoint for local Spark retrieval."""

import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoProcessor

MODEL_ID = "nvidia/Nemotron-3.5-Rerank-1B-BF16"
REVISION = "3beced21c39e9b7749480654af0a73fa9b343d4d"


def length_groups(lengths, batch_limit=15):
    """Minimize padded tokens plus fixed launch cost; every document stays in its query."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    best = [0.0] + [math.inf] * len(order)
    previous = [0] * len(best)
    for end in range(1, len(best)):
        longest = lengths[order[end - 1]]
        for begin in range(max(0, end - batch_limit), end):
            cost = best[begin] + 384 + (end - begin) * longest * (1 + longest / 16384)
            if cost < best[end]:
                best[end], previous[end] = cost, begin
    groups = []
    end = len(order)
    while end:
        groups.append(order[previous[end] : end])
        end = previous[end]
    return list(reversed(groups))


class NemotronReranker:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        if model_dir.name != REVISION:
            raise ValueError("Unexpected revision for Nemotron text reranking")
        self.device = os.environ.get("FIELDNOTE_RERANK_DEVICE", "cuda:0")
        if self.device not in {"cpu", "cuda:0"}:
            raise ValueError("FIELDNOTE_RERANK_DEVICE must be cpu or cuda:0")
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        # Transformers 5.6 records the vendor's conversion mapping under the
        # architecture name but does not apply it to this classification head.
        if (
            set(info["missing_keys"]) - {"score.weight"}
            or set(info["unexpected_keys"]) - {"language_model.score.weight"}
            or info.get("mismatched_keys")
        ):
            raise ValueError(f"Unexpected Nemotron checkpoint loading result: {info}")
        key = "language_model.score.weight"
        weight_file = json.loads(
            (model_dir / "model.safetensors.index.json").read_text()
        )["weight_map"][key]
        with (
            safe_open(str(model_dir / weight_file), framework="pt") as weights,
            torch.no_grad(),
        ):
            self.model.score.weight.copy_(weights.get_tensor(key))
        self.model.eval()
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @torch.inference_mode()
    def logits(self, pairs):
        if not pairs:
            return []
        messages = [
            [
                {"role": "query", "content": [{"type": "text", "text": query}]},
                {"role": "document", "content": [{"type": "text", "text": passage}]},
            ]
            for query, passage in pairs
        ]
        # Render the checkpoint's actual training template, then tokenize exactly once.
        prompts = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        inputs = self.processor.tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=32768,
            return_tensors="pt",
        )
        lengths = inputs["attention_mask"].sum(1).tolist()
        groups = length_groups(lengths)
        positions = []
        logits = []
        for group in groups:
            width = max(lengths[i] for i in group)
            span = (
                slice(-width, None)
                if self.processor.tokenizer.padding_side == "left"
                else slice(None, width)
            )
            data = {
                k: v[group, span].contiguous().to(self.device)
                for k, v in inputs.items()
            }
            logits.append(self.model(**data).logits.squeeze(-1).float())
            positions.extend(group)
        scores = torch.cat(logits).cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite Nemotron rerank score")
        out = [0.0] * len(positions)
        for position, score in zip(positions, scores.tolist(), strict=True):
            out[position] = score
        return out

    def cache_info(self):
        with self._cache_lock:
            return {
                "size": len(self._cache),
                "capacity": 128,
                "hits": self._hits,
                "misses": self._misses,
            }

    def _model_scores(self, pairs):
        # Length-framed query/document pairs cover every model input, including order.
        # Store only their digest and model scores; never retain retrieved text in the cache.
        digest = hashlib.sha256()
        for query, document in pairs:
            for value in (query, document):
                encoded = value.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
        key = digest.digest()
        with self._cache_lock:
            values = self._cache.get(key)
            if values is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return values
            self._misses += 1
        values = tuple(self.logits(pairs))
        with self._cache_lock:
            self._cache[key] = values
            self._cache.move_to_end(key)
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return values

    def compute_score(self, pairs, normalize=True):
        values = self._model_scores(pairs)
        if not normalize:
            return list(values)
        if len(values) <= 1:
            return [1.0] * len(values)
        # Reranker logits have a different scale from the BGE probabilities. Midrank
        # percentile makes the existing 60/30/10 blend independent of the model's scale.
        return [
            (sum(other < value for other in values) + (values.count(value) - 1) / 2)
            / (len(values) - 1)
            for value in values
        ]
