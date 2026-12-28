import torch
import triton
import triton.language as tl

TARGET = "upsamples.12.residual.2"


@triton.jit
def _quant_pack(X, Q, S, G, NG: tl.constexpr, B: tl.constexpr):
    grp = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(
        X + grp[:, None] * 16 + tl.arange(0, 16)[None, :], grp[:, None] < NG, 0
    ).to(tl.float32)
    g = tl.load(G)
    bs = tl.minimum(tl.max(tl.abs(v), 1) * (1.0 / 6.0) / g, 448.0).to(tl.float8e4nv)
    tl.store(S + grp, bs, grp < NG)
    inv = tl.minimum(1.0 / (bs.to(tl.float32) * g), 3.402823466e38)
    e, o = tl.split(tl.reshape(v * inv[:, None], (B, 8, 2)))
    byte = tl.inline_asm_elementwise(
        "{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,$1,$2; mov.b16 $0,{p,0};}",
        constraints="=h,f,f",
        args=[e, o],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )
    tl.store(
        Q + grp[:, None] * 8 + tl.arange(0, 8)[None, :],
        byte.to(tl.uint8),
        grp[:, None] < NG,
    )


@triton.jit
def _patch(
    Q,
    S,
    A,
    BS,
    START,
    M: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    g = tl.program_id(0) * B + tl.arange(0, B)
    row = g // (K // 16)
    col = g % (K // 16)
    dst = row + START
    tap = col // (C // 16)
    src = (
        (
            (dst // (T * H * W) * (T + 2) + dst // (H * W) % T + tap // 9) * (H + 2)
            + dst // W % H
            + tap // 3 % 3
        )
        * (W + 2)
        + dst % W
        + tap % 3
    ) * (C // 16) + col % (C // 16)
    valid = (row < M) & (tap < 27)
    j = tl.arange(0, 8)
    v = tl.load(Q + src[:, None] * 8 + j[None, :], valid[:, None], 0)
    tl.store(A + g[:, None] * 8 + j[None, :], v, row[:, None] < tl.cdiv(M, 16) * 16)
    scale = tl.load(S + src, valid, 0)
    pos = (
        ((row // 128) * (K // 64) + col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + col % 4
    )
    tl.store(BS + pos, scale, row < tl.cdiv(M, 128) * 128)


def pack(v, g):
    if not v.is_cuda or not v.is_contiguous() or v.ndim != 5 or v.shape[-1] % 16:
        raise ValueError(
            "Expected a contiguous CUDA NTHWC tensor with aligned channels"
        )
    if g.device != v.device or g.numel() != 1 or g.dtype != torch.float32:
        raise ValueError("Expected one FP32 scale on the activation device")
    ng = v.numel() // 16
    q = torch.empty(ng * 8, device=v.device, dtype=torch.uint8)
    s = torch.empty(ng, device=v.device, dtype=torch.float8_e4m3fn)
    _quant_pack[(triton.cdiv(ng, 64),)](v, q, s, g, ng, 64)
    return q, s


def patch(q, s, start, m, t, h, w, c, k):
    if min(m, t, h, w, c) < 1 or start < 0 or c % 16 or k < 27 * c or k % 128:
        raise ValueError("Invalid 3x3x3 window dimensions")
    batches = triton.cdiv(start + m, t * h * w)
    groups = batches * (t + 2) * (h + 2) * (w + 2) * (c // 16)
    if q.numel() < groups * 8 or s.numel() < groups or s.device != q.device:
        raise ValueError("Packed buffer and requested windows do not match")
    a = q.new_empty((triton.cdiv(m, 16) * 16, k // 2))
    b = s.new_empty((triton.cdiv(m, 128) * 128, k // 16))
    _patch[(triton.cdiv(b.numel(), 128),)](
        q, s.view(torch.uint8), a, b.view(torch.uint8), start, m, t, h, w, c, k, 128
    )
    return a, b
