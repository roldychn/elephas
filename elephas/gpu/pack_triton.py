"""Fused NVFP4 and MXFP8 activation packing for Linux CUDA runtimes with Triton."""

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


@triton.jit
def _pack_mxfp8_activation(
    x, out_fp8, scales_u8, rows, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(x + row * K + col, mask=(row < rows) & (col < K), other=0.0).to(
        tl.float32
    )
    groups = val.reshape((BLOCK // 32, 32))
    maxima = tl.max(tl.abs(groups), 1)
    ratio = tl.maximum(maxima * (1.0 / 448.0), 1.17549435e-38).to(tl.float32)
    bits = ratio.to(tl.int32, bitcast=True)
    exp_biased = ((bits + 0x007FFFFF) >> 23) & 0xFF
    exp_biased = tl.where(
        maxima > 0.0, tl.minimum(tl.maximum(exp_biased, 1), 254), 127
    )
    inv_exp = (254 - exp_biased).to(tl.int32)
    inv_scale = (inv_exp << 23).to(tl.float32, bitcast=True)
    scaled = tl.where(maxima[:, None] > 0.0, groups * inv_scale[:, None], 0.0)
    fp8 = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv).reshape((BLOCK,))
    tl.store(out_fp8 + row * K + col, fp8, mask=col < K)
    block_col = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    index = ((row // 128) * (K // 128) + block_col // 4) * 512
    index += (row % 32) * 16 + (row % 128 // 32) * 4 + block_col % 4
    tl.store(scales_u8 + index, exp_biased.to(tl.uint8), mask=block_col < K // 32)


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


def pack_mxfp8_activation(x):
    rows, width = x.shape
    padded = triton.cdiv(rows, 16) * 16
    out_fp8 = torch.empty((padded, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales_u8 = torch.empty(
        (triton.cdiv(padded, 128) * 128 * (width // 32),),
        device=x.device,
        dtype=torch.uint8,
    )
    block = 512
    _pack_mxfp8_activation[(padded, triton.cdiv(width, block))](
        x.contiguous(),
        out_fp8,
        scales_u8,
        rows,
        width,
        block,
        num_warps=4,
    )
    return out_fp8, scales_u8
