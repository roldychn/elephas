"""Inference from packed compressed-tensors NVFP4 weights on Blackwell."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm


@triton.jit
def _pack_activation(
    x, packed, scales, global_scale, rows, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(x + row * K + col, mask=(row < rows) & (col < K), other=0.0).to(
        tl.float32
    )
    quant_scale = tl.load(global_scale)
    groups = val.reshape((BLOCK // 16, 16))
    maxima = tl.max(tl.abs(groups), 1)
    exp_scale = tl.minimum(maxima * (quant_scale / 6.0), 448.0).to(tl.float8e4nv)
    fscale = exp_scale.to(tl.float32)
    inv = tl.where(fscale > 0, quant_scale / fscale, 0.0)
    scaled = (groups * inv[:, None]).reshape((BLOCK // 2, 2))
    even, odd = tl.split(scaled)
    payload = tl.inline_asm_elementwise(
        asm="{ .reg .b8 fp; cvt.rn.satfinite.e2m1x2.f32 fp, $2, $1; mov.b32 $0, {fp,fp,fp,fp}; }",
        constraints="=r,f,f",
        args=[even, odd],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    byte_col = tl.program_id(1) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    tl.store(
        packed + row * (K // 2) + byte_col, payload.to(tl.uint8), mask=byte_col < K // 2
    )
    block_col = tl.program_id(1) * (BLOCK // 16) + tl.arange(0, BLOCK // 16)
    # cuBLASLt 128-row x 4-scale tile, each row split into four 32-row slices.
    index = ((row // 128) * (K // 64) + block_col // 4) * 512
    index += (row % 32) * 16 + (row % 128 // 32) * 4 + block_col % 4
    tl.store(scales + index, exp_scale, mask=block_col < K // 16)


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


def pack_activation(x, input_quant_scale):
    rows, width = x.shape
    padded = triton.cdiv(rows, 16) * 16
    packed = torch.empty((padded, width // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty(
        (triton.cdiv(padded, 128) * 128 * width // 16,),
        device=x.device,
        dtype=torch.float8_e4m3fn,
    )
    # Unused scale rows at the end of a tile are never read for a valid output row.
    block = 512
    _pack_activation[(padded, triton.cdiv(width, block))](
        x.contiguous(),
        packed,
        scales,
        input_quant_scale,
        rows,
        width,
        block,
        num_warps=4,
    )
    return packed.view(torch.float4_e2m1fn_x2), scales


class NVFP4Linear(nn.Module):
    def __init__(
        self, packed, block_scale, weight_global_scale, input_global_scale, bias=None
    ):
        super().__init__()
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
        activations, scale = pack_activation(src, self.aquant)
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
