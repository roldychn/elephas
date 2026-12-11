"""Inference from packed compressed-tensors NVFP4 and MXFP8 weights on Blackwell."""

import os
import sys
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm


def swizzle(scales):
    n, groups = scales.shape
    if n % 128:
        scales = nn.functional.pad(
            scales.view(torch.uint8), (0, 0, 0, (-n) % 128)
        ).view(torch.float8_e4m3fn)
    return (
        scales.reshape(-1, 128, groups // 4, 4)
        .permute(0, 2, 1, 3)
        .reshape(-1, 4, 32, 4)
        .transpose(1, 2)
        .contiguous()
        .flatten()
    )


def swizzle_u8(scales):
    n, groups = scales.shape
    if n % 128:
        scales = nn.functional.pad(scales, (0, 0, 0, (-n) % 128))
    return (
        scales.reshape(-1, 128, groups // 4, 4)
        .permute(0, 2, 1, 3)
        .reshape(-1, 4, 32, 4)
        .transpose(1, 2)
        .contiguous()
        .flatten()
    )


def pack_torch(x, input_quant_scale):
    """Pack activations into E2M1 pairs using CUDA tensor operations."""
    rows, width = x.shape
    groups = x.float().reshape(rows, width // 16, 16)
    maxima = groups.abs().amax(dim=-1)
    scale = (maxima * (input_quant_scale / 6)).clamp(max=448).to(torch.float8_e4m3fn)
    fscale = scale.float()
    inv = torch.where(fscale > 0, input_quant_scale / fscale, 0.0)
    values = groups * inv.unsqueeze(-1)
    magnitude = values.abs()
    # Midpoints of the eight positive E2M1 codes. At a tie, choose the even code.
    edges = values.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    codes = torch.bucketize(magnitude, edges, out_int32=True).to(torch.uint8)
    codes += (magnitude == 0.75) | (magnitude == 1.75) | (magnitude == 3.5)
    codes |= torch.signbit(values).to(torch.uint8) << 3
    pairs = codes.reshape(rows, width // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    if rows % 16:
        packed = nn.functional.pad(packed, (0, 0, 0, (-rows) % 16))
    return packed.view(torch.float4_e2m1fn_x2), swizzle(scale)


def pack_mxfp8_torch(x):
    """Pack activations into FP8 E4M3 with per-32 UE8M0 scales using CUDA tensor ops."""
    rows, width = x.shape
    groups = x.float().reshape(rows, width // 32, 32)
    maxima = groups.abs().amax(dim=-1)
    ratio = (maxima * (1.0 / 448.0)).clamp(min=1.17549435e-38)
    bits = ratio.view(torch.int32)
    exp_biased = ((bits + 0x007FFFFF) >> 23) & 0xFF
    exp_biased = torch.where(
        maxima > 0.0,
        exp_biased.clamp(1, 254),
        torch.full_like(exp_biased, 127),
    )
    inv_exp = (254 - exp_biased).to(torch.int32)
    inv_scale = (inv_exp << 23).view(torch.float32)
    scaled = torch.where(
        maxima.unsqueeze(-1) > 0.0, groups * inv_scale.unsqueeze(-1), 0.0
    )
    out_fp8 = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(rows, width)
    if rows % 16:
        out_fp8 = nn.functional.pad(
            out_fp8.view(torch.uint8), (0, 0, 0, (-rows) % 16)
        ).view(torch.float8_e4m3fn)
    return out_fp8, swizzle_u8(exp_biased.to(torch.uint8))


def packer_name():
    choice = os.environ.get("ELEPHAS_NVFP4_PACKER", "auto").lower()
    if choice == "auto":
        return (
            "triton"
            if sys.platform.startswith("linux") and find_spec("triton")
            else "torch"
        )
    if choice not in {"torch", "triton"}:
        raise ValueError("ELEPHAS_NVFP4_PACKER must be auto, torch or triton")
    return choice


class NVFP4Linear(nn.Module):
    def __init__(
        self, packed, block_scale, weight_global_scale, input_global_scale, bias=None
    ):
        super().__init__()
        if packer_name() == "triton":
            from .pack_triton import pack_activation

            self.pack = pack_activation
        else:
            self.pack = pack_torch
        self.out_features, kbytes = packed.shape
        self.in_features = 2 * kbytes
        if (
            packed.dtype != torch.uint8
            or self.in_features % 64
            or self.out_features % 16
        ):
            raise ValueError("Unsupported packed projection dimensions or dtype")
        if (
            block_scale.shape != (self.out_features, self.in_features // 16)
            or block_scale.dtype != torch.float8_e4m3fn
        ):
            raise ValueError("Invalid FP8 per-16 weight scales")
        if not all(
            t.numel() == 1 and 0 < t.float().item() < float("inf")
            for t in (input_global_scale, weight_global_scale)
        ):
            raise ValueError("Invalid checkpoint global scale")
        self.register_buffer(
            "packed", packed.to("cuda").view(torch.float4_e2m1fn_x2), persistent=False
        )
        self.register_buffer(
            "wscale", swizzle(block_scale.to("cuda")), persistent=False
        )
        self.register_buffer(
            "wglobal",
            weight_global_scale.reshape(1).float().reciprocal().cuda(),
            persistent=False,
        )
        self.register_buffer(
            "aquant", input_global_scale.reshape(1).float().cuda(), persistent=False
        )
        self.register_buffer("aglobal", self.aquant.reciprocal(), persistent=False)
        self.register_buffer(
            "bias", bias.cuda() if bias is not None else None, persistent=False
        )

    def forward(self, x):
        src = x.reshape(-1, self.in_features)
        activations, scale = self.pack(src, self.aquant)
        recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
        layout = [SwizzleType.SWIZZLE_32_4_4]
        result = scaled_mm(
            activations,
            self.packed.T,
            [scale, self.aglobal],
            recipe,
            [self.wscale, self.wglobal],
            recipe,
            swizzle_a=layout,
            swizzle_b=layout,
            output_dtype=torch.bfloat16,
        )
        output = result[: src.shape[0]].reshape(*x.shape[:-1], self.out_features)
        return output if self.bias is None else output + self.bias


class MXFP8Linear(nn.Module):
    def __init__(self, weight_fp8, weight_scale_u8, bias=None):
        super().__init__()
        if packer_name() == "triton":
            from .pack_triton import pack_mxfp8_activation

            self.pack = pack_mxfp8_activation
        else:
            self.pack = pack_mxfp8_torch
        self.out_features, self.in_features = weight_fp8.shape
        if (
            weight_fp8.dtype != torch.float8_e4m3fn
            or self.in_features % 128
            or self.out_features % 16
        ):
            raise ValueError(
                f"Unsupported MXFP8 projection dims/dtype: {weight_fp8.shape} {weight_fp8.dtype}"
            )
        if (
            weight_scale_u8.shape != (self.out_features, self.in_features // 32)
            or weight_scale_u8.dtype != torch.uint8
        ):
            raise ValueError(
                f"Invalid MXFP8 per-32 UE8M0 weight scales: {weight_scale_u8.shape} {weight_scale_u8.dtype}"
            )
        self.register_buffer("weight", weight_fp8.to("cuda"), persistent=False)
        self.register_buffer(
            "wscale",
            swizzle_u8(weight_scale_u8.to("cuda")).view(torch.float8_e8m0fnu),
            persistent=False,
        )
        self.register_buffer(
            "bias", bias.cuda() if bias is not None else None, persistent=False
        )

    def forward(self, x):
        src = x.reshape(-1, self.in_features).contiguous()
        rows = src.shape[0]
        out_fp8, scales_u8 = self.pack(src)
        result = scaled_mm(
            out_fp8,
            self.weight.T,
            scale_a=scales_u8.view(torch.float8_e8m0fnu),
            scale_recipe_a=ScalingType.BlockWise1x32,
            scale_b=self.wscale,
            scale_recipe_b=ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=SwizzleType.SWIZZLE_32_4_4,
            output_dtype=torch.bfloat16,
        )
        output = result[:rows].reshape(*x.shape[:-1], self.out_features)
        return output if self.bias is None else output + self.bias
