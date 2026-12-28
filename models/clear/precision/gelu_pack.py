import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(
    X, Q, S, G, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    group = tl.program_id(0) * B + tl.arange(0, B)
    row = group // (K // 16)
    col = group % (K // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + idx, row[:, None] < M, other=0.0).to(tl.float32)
    z = 0.7978845608028654 * tl.fma(0.044715, x * x * x, x)
    y = (0.5 * x * (1.0 + libdevice.tanh(z))).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G)
    bs = tl.minimum(tl.max(tl.abs(y), 1) * (1.0 / 6.0) / g, 448.0).to(tl.float8e4nv)
    pos = (
        ((row // 128) * (K // 64) + col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + col % 4
    )
    tl.store(S + pos, bs, row < tl.cdiv(M, 128) * 128)
    inv = tl.minimum(1.0 / (bs.to(tl.float32) * g), 3.402823466e38)
    even, odd = tl.split(tl.reshape(y * inv[:, None], (B, 8, 2)))
    byte = tl.inline_asm_elementwise(
        "{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,$1,$2; mov.b16 $0,{p,0};}",
        constraints="=h,f,f",
        args=[even, odd],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )
    tl.store(
        Q + group[:, None] * 8 + tl.arange(0, 8)[None, :],
        byte.to(tl.uint8),
        row[:, None] < N,
    )


def gelu_pack(x, g):
    m, k = x.shape
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16 and k % 64 == 0
    n = triton.cdiv(m, 16) * 16
    q = torch.empty((n, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty(
        (triton.cdiv(m, 128) * 128, k // 16), device=x.device, dtype=torch.float8_e4m3fn
    )
    # Include unused scale rows in the launch so their bytes are initialized.
    _pack[(triton.cdiv(s.shape[0] * (k // 16), 64),)](x, q, s, g, m, k, n, 64)
    return q, s
