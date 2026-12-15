"""Text reranking on pinned NVIDIA Nemotron-3.5 1B NVFP4 (default) or BF16 checkpoints."""

import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch
import transformers
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoProcessor,
)

from .nvfp4_ops import MXFP8Linear, NVFP4Linear
from .text_graphs import TextGraphs

NVFP4_MODEL_ID = "nvidia/Nemotron-3.5-Rerank-1B-NVFP4"
NVFP4_REVISION = "0f4b9b908e6ea0ae6669e9158672f899ef9fb307"
BF16_MODEL_ID = "nvidia/Nemotron-3.5-Rerank-1B-BF16"
BF16_REVISION = "3beced21c39e9b7749480654af0a73fa9b343d4d"

MODEL_ID = NVFP4_MODEL_ID
REVISION = NVFP4_REVISION
SUPPORTED_REVISIONS = (NVFP4_REVISION, BF16_REVISION)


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
        self.device = os.environ.get("ELEPHAS_RERANK_DEVICE", "cuda:0")
        if self.device not in {"cpu", "cuda:0"}:
            raise ValueError("ELEPHAS_RERANK_DEVICE must be cpu or cuda:0")

        self._quantized = False
        self.quantized_counts = {}
        self.score_weight = None

        if model_dir.name == NVFP4_REVISION:
            if self.device != "cuda:0":
                raise ValueError(
                    "Nemotron-3.5-Rerank-1B-NVFP4 requires ELEPHAS_RERANK_DEVICE=cuda:0; "
                    f"use BF16 snapshot {BF16_REVISION} for CPU reranking"
                )
            self._load_nvfp4(model_dir)
        elif model_dir.name == BF16_REVISION:
            self._load_bf16(model_dir)
        else:
            raise ValueError(
                f"Unexpected revision {model_dir.name} for Nemotron text reranking; "
                f"expected NVFP4 {NVFP4_REVISION} (recommended) or BF16 {BF16_REVISION}"
            )

        self.graphs = TextGraphs(None if self._quantized else 0)
        self._cache = OrderedDict()
        self._cache_max = max(
            0, int(os.environ.get("ELEPHAS_RERANK_SCORE_CACHE_MAX", "1024"))
        )
        self._cache_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _load_nvfp4(self, model_dir: Path):
        self._quantized = True
        self.model_id = NVFP4_MODEL_ID
        self.revision = NVFP4_REVISION
        self.precision = "NVFP4+MXFP8"
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        qcfg = getattr(cfg, "quantization_config", None) or {}
        groups = qcfg.get("config_groups") or {}
        if (
            qcfg.get("quant_method") != "compressed-tensors"
            or groups.get("nvfp4", {}).get("format") != "nvfp4-pack-quantized"
            or groups.get("mxfp8", {}).get("format") != "mxfp8-quantized"
            or cfg.text_config.is_causal
        ):
            raise ValueError(
                "Unexpected Nemotron NVFP4 reranker quantization config or architecture"
            )
        del cfg.quantization_config
        if (
            transformers.__version__.startswith("5.6.")
            and cfg.vision_config.rope_parameters.get("rope_type") == "axial"
        ):
            cfg.vision_config.rope_parameters["rope_type"] = "default"
        try:
            self.processor = AutoProcessor.from_pretrained(
                model_dir, local_files_only=True, backend="pil"
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(
                model_dir, local_files_only=True
            )
        with init_empty_weights():
            backbone = AutoModel.from_config(
                cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            weight_files = sorted(
                set(json.loads(index_path.read_text())["weight_map"].values())
            )
        else:
            weight_files = ["model.safetensors"]
        if len(weight_files) != 1:
            raise ValueError(f"Expected single safetensors shard, got {weight_files}")
        with safe_open(
            str(model_dir / weight_files[0]), framework="pt", device="cpu"
        ) as fp:
            keys = set(fp.keys())
            if "language_model.score.weight" not in keys:
                raise ValueError(
                    "Missing language_model.score.weight in NVFP4 reranker checkpoint"
                )
            self.score_weight = (
                fp.get_tensor("language_model.score.weight").to("cuda:0").float()
            )
            mkeys = {
                k.removeprefix("model."): k for k in keys if k.startswith("model.")
            }
            nvfp4_names = sorted(
                k.removesuffix(".weight_packed")
                for k in mkeys
                if k.endswith(".weight_packed")
            )
            nvfp4_set = set(nvfp4_names)
            mxfp8_names = sorted(
                k.removesuffix(".weight_scale")
                for k in mkeys
                if k.endswith(".weight_scale")
                and k.removesuffix(".weight_scale") not in nvfp4_set
            )
            consumed = set()
            for name in nvfp4_names:
                old = backbone.get_submodule(name)
                if not isinstance(old, torch.nn.Linear):
                    raise ValueError(f"Packed NVFP4 tensor {name} has no matching Linear")
                names = [
                    name + "." + s
                    for s in (
                        "weight_packed",
                        "weight_scale",
                        "weight_global_scale",
                        "input_global_scale",
                    )
                ]
                bias = name + ".bias"
                layer = NVFP4Linear(
                    *(fp.get_tensor(mkeys[k]) for k in names),
                    bias=fp.get_tensor(mkeys[bias]) if bias in mkeys else None,
                )
                if (old.in_features, old.out_features) != (
                    layer.in_features,
                    layer.out_features,
                ):
                    raise ValueError(f"NVFP4 projection mismatch at {name}")
                backbone.set_submodule(name, layer)
                consumed.update(names)
                if bias in mkeys:
                    consumed.add(bias)
            for name in mxfp8_names:
                old = backbone.get_submodule(name)
                if not isinstance(old, torch.nn.Linear):
                    raise ValueError(f"MXFP8 tensor {name} has no matching Linear")
                wkey, skey, bkey = (
                    name + ".weight",
                    name + ".weight_scale",
                    name + ".bias",
                )
                layer = MXFP8Linear(
                    fp.get_tensor(mkeys[wkey]),
                    fp.get_tensor(mkeys[skey]),
                    bias=fp.get_tensor(mkeys[bkey]) if bkey in mkeys else None,
                )
                if (old.in_features, old.out_features) != (
                    layer.in_features,
                    layer.out_features,
                ):
                    raise ValueError(f"MXFP8 projection mismatch at {name}")
                backbone.set_submodule(name, layer)
                consumed.update([wkey, skey])
                if bkey in mkeys:
                    consumed.add(bkey)
            dense = {
                k: fp.get_tensor(mkeys[k]).to("cuda:0")
                for k in set(mkeys) - consumed
            }
            backbone.load_state_dict(dense, strict=True, assign=True)
        if not nvfp4_names or not mxfp8_names:
            raise ValueError(
                f"Unexpected quantized projection counts: nvfp4={len(nvfp4_names)} mxfp8={len(mxfp8_names)}"
            )
        self.quantized_counts = {"nvfp4": len(nvfp4_names), "mxfp8": len(mxfp8_names)}
        self.model = backbone.to("cuda:0").eval()

    def _load_bf16(self, model_dir: Path):
        self._quantized = False
        self.model_id = BF16_MODEL_ID
        self.revision = BF16_REVISION
        self.precision = "BF16"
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
        with safe_open(str(model_dir / weight_file), framework="pt") as weights:
            with torch.no_grad():
                self.model.score.weight.copy_(weights.get_tensor(key))
        self.model.eval()

    @torch.inference_mode()
    def logits(self, pairs):
        with self.graphs.lock:
            return self._logits(pairs)

    def _logits(self, pairs):
        if not pairs:
            return []
        messages = [
            [
                {"role": "query", "content": [{"type": "text", "text": query}]},
                {"role": "document", "content": [{"type": "text", "text": passage}]},
            ]
            for query, passage in pairs
        ]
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
            if self._quantized:
                pooled = self.graphs.pooled(
                    self.model, data, padded=any(lengths[i] != width for i in group)
                )
                logits.append(
                    torch.nn.functional.linear(
                        pooled.float(), self.score_weight
                    ).squeeze(-1)
                )
            else:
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
                "capacity": self._cache_max,
                "hits": self._hits,
                "misses": self._misses,
            }

    def compute_score(self, pairs, normalize=True):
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
        if values is None:
            with self._cache_lock:
                self._misses += 1
            values = tuple(self.logits(pairs))
            if self._cache_max > 0:
                with self._cache_lock:
                    self._cache[key] = values
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_max:
                        self._cache.popitem(last=False)
        if not normalize:
            return list(values)
        # Reranker logits have a different scale from BGE probabilities. Midrank
        # percentiles preserve the exact reranker order without distorting ties.
        if len(values) <= 1:
            return [1.0] * len(values)
        return [
            (sum(other < value for other in values) + (values.count(value) - 1) / 2)
            / (len(values) - 1)
            for value in values
        ]
