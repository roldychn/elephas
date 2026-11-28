"""Fused activation packing for Linux CUDA runtimes with Triton."""

import torch
import triton
import triton.language as tl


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
