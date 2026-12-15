"""Unified text/image encoder using NVIDIA's published Nemotron NVFP4 weights."""

import threading
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import init_empty_weights
from PIL import Image, ImageOps
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoProcessor

from .nvfp4_ops import NVFP4Linear
from .text_graphs import TextGraphs

MODEL_ID = "nvidia/Nemotron-3.5-Embed-1B-NVFP4"
REVISION = "74be9a95780080480b909a4ee4a1d3a70a63d09f"
DIMENSIONS = 2048
TEXT_LIMIT = 1024
REPRESENTATION = f"{MODEL_ID}@{REVISION}:retrieval-template:mean:l2-f32"


class Encoder:
    def __init__(self, model_dir):
        path = Path(model_dir)
        self.device = torch.device("cuda:0")
        self._lock = threading.Lock()
        self.graphs = TextGraphs()
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        if (
            cfg.quantization_config["config_groups"]["nvfp4"]["format"]
            != "nvfp4-pack-quantized"
            or cfg.text_config.hidden_size != DIMENSIONS
            or cfg.text_config.is_causal
        ):
            raise ValueError("Unexpected checkpoint format or language architecture")
        del cfg.quantization_config
        # Pixtral 5.6 implements 2D axial RoPE under the older "default" name.
        if (
            transformers.__version__.startswith("5.6.")
            and cfg.vision_config.rope_parameters.get("rope_type") == "axial"
        ):
            cfg.vision_config.rope_parameters["rope_type"] = "default"
        self.processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, backend="pil"
        )
        # Keep real-token positions identical to a singleton regardless of batch padding.
        self.processor.tokenizer.padding_side = "right"
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        with init_empty_weights():
            self.model = AutoModel.from_config(
                cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        with safe_open(
            str(path / "model.safetensors"), framework="pt", device="cpu"
        ) as fp:
            keys = set(fp.keys())
            quantized = sorted(
                key.removesuffix(".weight_packed")
                for key in keys
                if key.endswith(".weight_packed")
            )
            consumed = set()
            for name in quantized:
                old = self.model.get_submodule(name)
                if not isinstance(old, torch.nn.Linear):
                    raise ValueError(f"Packed tensor {name} has no matching projection")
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
                    *(fp.get_tensor(key) for key in names),
                    bias=fp.get_tensor(bias) if bias in keys else None,
                )
                if (old.in_features, old.out_features) != (
                    layer.in_features,
                    layer.out_features,
                ):
                    raise ValueError(f"Packed projection does not match {name}")
                self.model.set_submodule(name, layer)
                consumed.update(names)
                if bias in keys:
                    consumed.add(bias)
            dense = {key: fp.get_tensor(key).to(self.device) for key in keys - consumed}
            self.model.load_state_dict(dense, strict=True, assign=True)
        if not quantized:
            raise ValueError("Checkpoint has no packed weights")
        self.quantized = {
            tower: sum(n.startswith(tower + ".") for n in quantized)
            for tower in ("language_model", "vision_tower", "multi_modal_projector")
        }
        if sum(self.quantized.values()) != len(quantized) or not all(
            self.quantized.values()
        ):
            raise ValueError(f"Unexpected NVFP4 projection groups {self.quantized}")
        self.model = self.model.to(self.device).eval()

    @staticmethod
    def _messages(content, role):
        if role not in ("query", "document"):
            raise ValueError("Role must be 'query' or 'document'")
        prefix = "query:" if role == "query" else "passage:"
        return [
            {"role": "system", "content": [{"type": "text", "text": prefix}]},
            {"role": "user", "content": content},
        ]

    def _forward(self, inputs):
        with self.graphs.lock:
            return self._pooled_result(inputs)

    def _pooled_result(self, inputs):
        padded = bool(self.graphs.capacity and not inputs["attention_mask"].all())
        inputs = inputs.to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        pooled = self.graphs.pooled(self.model, inputs, padded=padded)
        result = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()
        if not np.isfinite(result).all() or not np.allclose(
            np.linalg.norm(result, axis=1), 1, atol=2e-4
        ):
            raise RuntimeError("Nonfinite or unnormalized multimodal embedding")
        return result

    def encode_texts(self, texts, role="query"):
        if not texts:
            return np.empty((0, DIMENSIONS), np.float32)
        with self._lock, torch.inference_mode():
            # Use the official chat template for escaping bracket tokens and constructing the retrieval prefix.
            tokenizer = self.processor.tokenizer
            prompts = [
                tokenizer.apply_chat_template(
                    self._messages([{"type": "text", "text": text}], role),
                    chat_template=self.processor.chat_template,
                    tokenize=False,
                )
                for text in texts
            ]
            batch = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=TEXT_LIMIT,
                add_special_tokens=False,
                return_tensors="pt",
            )
            return self._forward(batch)

    def encode_image(self, image, role="document", text=""):
        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL image")
        content = [
            {"type": "image", "image": ImageOps.exif_transpose(image).convert("RGB")}
        ]
        if text:
            content.append({"type": "text", "text": text})
        with self._lock, torch.inference_mode():
            batch = self.processor.apply_chat_template(
                self._messages(content, role),
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if batch["input_ids"].shape[-1] > 32768:
                raise ValueError("Image input exceeds the checkpoint window")
            return self._forward(batch)[0]

    def status(self):
        return {
            "model": MODEL_ID,
            "revision": REVISION,
            "dimensions": DIMENSIONS,
            "precision": "NVFP4",
            "quantization": "W4A4-E2M1/FP8-E4M3-1x16",
            "backend": "torch.nn.functional.scaled_mm/Blackwell block-scaled GEMM",
            "packed_projections": dict(self.quantized),
            "device": str(self.device),
        }
