"""Vectorized NVFP4 packing for SCAIL FP16 activations (SM120).
Preserve the original Triton scale calculation, positive zero and nibble order.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, Scale, Output, Scales, rows, K: tl.constexpr, B: tl.constexpr):
    # One CTA handles B aligned groups of 16 values, no row-crossing groups.
    pid = tl.program_id(0)
    groups = pid * B + tl.arange(0, B)
    row = groups // (K // 16)
    col = groups % (K // 16)
    offsets = groups[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + offsets, mask=row[:, None] < rows, other=0.0).to(tl.float32)
    global_scale = tl.load(Scale)
    local = tl.max(tl.abs(x), axis=1) / 6.0
    s = tl.minimum(local / global_scale, 448.0).to(tl.float8e4nv)
    dst = ((row // 128) * (K // 64) + col // 4) * 512
    dst += (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4
    tl.store(Scales + dst, s)
    t = global_scale * s.to(tl.float32)
    zero = t < 1.0e-10
    y = x / tl.where(zero, 1.0, t)[:, None]
    y = tl.where(zero[:, None] | (y == 0.0), 0.0, y)
    hi, lo = tl.split(tl.reshape(y, (B * 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $1, $2; mov.b16 $0, {p, 0}; }",
        constraints="=h,f,f",
        args=[hi, lo],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )
    tl.store(Output + pid * (B * 8) + tl.arange(0, B * 8), packed.to(tl.uint8))


def _check_input(x):
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or not x.is_contiguous()
        or x.ndim != 2
        or x.shape[1] != 5120
        or not 1 <= x.shape[0] <= 393216
    ):
        raise ValueError("Expected contiguous CUDA FP16 activations [1..393216, 5120]")


def pack(x, scale):
    _check_input(x)
    if scale.device != x.device or scale.dtype != torch.float32 or scale.numel() != 1:
        raise ValueError("Expected a single FP32 scale on the activation device")
    m, k = x.shape
    n = (m + 15) // 16 * 16
    q = torch.empty((n, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.zeros(
        ((n + 127) // 128 * 128, k // 16), device=x.device, dtype=torch.float8_e4m3fn
    )
    _pack[(n * k // 1024,)](x, scale, q, s, m, k, 64)
    return q, s


@triton.jit
def _mx(X, Output, Scales, rows, K: tl.constexpr, B: tl.constexpr):
    groups = tl.program_id(0) * B + tl.arange(0, B)
    row = groups // (K // 32)
    col = groups % (K // 32)
    offsets = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + offsets, mask=row[:, None] < rows, other=0.0).to(tl.float32)
    ratio = tl.max(tl.abs(x), axis=1) / 448.0
    ratio = tl.minimum(tl.maximum(ratio, 2.0 ** (-127)), 2.0**127)
    e = tl.ceil(tl.log2(ratio)).to(tl.int32) + 127
    e = tl.minimum(tl.maximum(e, 0), 254)
    dst = ((row // 128) * (K // 128) + col // 4) * 512
    dst += row % 32 * 16 + (row % 128) // 32 * 4 + col % 4
    tl.store(Scales + dst, e.to(tl.uint8))
    scale = tl.exp2((e - 127).to(tl.float32))
    small = scale < 1.0e-30
    y = x / tl.where(small, 1.0, scale)[:, None]
    y = tl.where(small[:, None], 0.0, y)
    tl.store(
        Output + offsets, tl.maximum(tl.minimum(y, 448.0), -448.0).to(tl.float8e4nv)
    )


def pack_mx(x):
    _check_input(x)
    m, k = x.shape
    n = (m + 31) // 32 * 32
    q = torch.empty((n, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.zeros(
        ((n + 127) // 128 * 128, k // 32), device=x.device, dtype=torch.uint8
    )
    _mx[(n * k // 1024,)](x, q, s, m, k, 32)
    return q, s.view(torch.float8_e8m0fnu)
