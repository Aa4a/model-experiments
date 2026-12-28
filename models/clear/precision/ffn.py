"""In-place inference adapter for the 30-block CLEAR Wan DiT. Use a fresh model per run."""

import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from gelu_pack import gelu_pack

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 2048


@triton.jit
def _gelu_quant(X, OUT, K, inv_scale, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * K
    for k0 in range(0, K, BLOCK):
        idx = k0 + tl.arange(0, BLOCK)
        m = idx < K
        x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        g = x * tl.sigmoid(2.0 * z)
        q = tl.maximum(tl.minimum(g * inv_scale, 448.0), -448.0)
        tl.store(OUT + base + idx, q.to(tl.float8e4nv), mask=m)


@triton.jit
def _lnmod_quant(
    X, SH, SC, OUT, K, L, inv_scale, eps, BROADCAST: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    base = row * K
    idx = tl.arange(0, BLOCK)
    m = idx < K
    x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(tl.where(m, x, 0.0), axis=0) / K
    xc = tl.where(m, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / K
    rstd = 1.0 / tl.sqrt(var + eps)
    off = (row // L) * K if BROADCAST else row * K
    sh = tl.load(SH + off + idx, mask=m, other=0.0).to(tl.float32)
    sc = tl.load(SC + off + idx, mask=m, other=0.0).to(tl.float32)
    y = xc * rstd * (1.0 + sc) + sh
    q = tl.maximum(tl.minimum(y * inv_scale, 448.0), -448.0)
    tl.store(OUT + base + idx, q.to(tl.float8e4nv), mask=m)


def gelu_quant(x2, scale):
    m, k = x2.shape
    out = torch.empty((m, k), dtype=FP8, device=x2.device)
    _gelu_quant[(m,)](x2, out, k, 1.0 / scale, BLOCK=BLOCK)
    return out


def lnmod_quant(x, shift, scale_vec, qscale, eps):
    batch, length, d = x.shape
    if shift.shape != scale_vec.shape or shift.shape not in ((batch, 1, d), x.shape):
        raise ValueError("Modulation must be per batch or per token")
    if d > BLOCK:
        raise ValueError("FFN input exceeds LayerNorm tile")
    x2 = x.reshape(-1, d).contiguous()
    out = torch.empty((x2.shape[0], d), dtype=FP8, device=x.device)
    broadcast = shift.shape[1] == 1
    sh = shift.reshape(-1, d).contiguous()
    sc = scale_vec.reshape(-1, d).contiguous()
    _lnmod_quant[(x2.shape[0],)](
        x2, sh, sc, out, d, length, 1.0 / qscale, eps, BROADCAST=broadcast, BLOCK=BLOCK
    )
    return out


def gemm(x8, lin, rows, sa):
    sw, wq = lin.fp8_scale, lin.weight
    if not torch.is_tensor(sa):
        sa = torch.tensor([float(sa)], device=x8.device, dtype=torch.float32)
    pad = (-rows) % 16
    if pad:
        x8 = F.pad(x8, (0, 0, 0, pad))
    out = torch._scaled_mm(
        x8,
        wq.t(),
        scale_a=sa.reshape(()),
        scale_b=sw.reshape(()),
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    out = out[:rows]
    if lin.bias is not None:
        out = out + lin.bias.to(out.dtype)
    return out


def patch_fp8(pipe, take8, s_in, s_mid):
    for i, blk in enumerate(pipe.dit.blocks):
        if i not in take8:
            continue
        l0, l2 = blk.ffn[0], blk.ffn[2]

        def forward(
            self,
            x,
            context,
            t_mod,
            freqs,
            i=i,
            l0=l0,
            l2=l2,
            s_in=s_in,
            s_mid=s_mid,
        ):
            has_seq = len(t_mod.shape) == 4
            cd = 2 if has_seq else 1
            sh_m, sc_m, g_m, sh_f, sc_f, g_f = (
                self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
            ).chunk(6, dim=cd)
            if has_seq:
                sh_m, sc_m, g_m, sh_f, sc_f, g_f = (
                    t.squeeze(2) for t in (sh_m, sc_m, g_m, sh_f, sc_f, g_f)
                )
            ix = self.norm1(x) * (1 + sc_m) + sh_m
            x = self.gate(x, g_m, self.self_attn(ix, freqs))
            x = x + self.cross_attn(self.norm3(x), context)
            shp = x.shape
            rows = shp[0] * shp[1]
            x8 = lnmod_quant(x, sh_f, sc_f, s_in[i], self.norm2.eps)
            h = gemm(x8, l0, rows, s_in[i])
            g8 = gelu_quant(h, s_mid[i])
            out = gemm(g8, l2, rows, s_mid[i])
            return self.gate(x, g_f, out.reshape(shp))

        blk.forward = forward.__get__(blk, type(blk))


def calibrate(wrapper, pipe, frames, run_once):
    s_in, s_mid = {}, {}
    hooks = []
    for i, blk in enumerate(pipe.dit.blocks):

        def mk(i, d):
            def h(m, args):
                d[i] = max(d.get(i, 0.0), float(args[0].detach().abs().amax()))

            return h

        hooks.append(blk.ffn[0].register_forward_pre_hook(mk(i, s_in)))
        hooks.append(blk.ffn[2].register_forward_pre_hook(mk(i, s_mid)))
    try:
        with torch.no_grad():
            run_once(wrapper, pipe, frames)
    finally:
        for h in hooks:
            h.remove()
    return (
        {i: max(v / FP8_MAX, 1e-12) for i, v in s_in.items()},
        {i: max(v / FP8_MAX, 1e-12) for i, v in s_mid.items()},
    )


@torch.inference_mode()
def install_quantized_ffn(pipe, scales, mode="all4"):
    """Apply one experiment from api/ffn.json after LoRA merge and calibration."""
    config = json.loads(
        Path(__file__).with_name("api").joinpath("ffn.json").read_text()
    )
    take8 = set(config["fp8_blocks"][mode])
    blocks = pipe.dit.blocks
    if len(blocks) != config["blocks"]:
        raise ValueError("Expected 30 DiT blocks")
    if mode == "bf16":
        return
    if len(scales) != 2 or any(set(map(int, d)) != set(range(30)) for d in scales):
        raise ValueError("Expected input and intermediate scales for every block")
    scales = [{int(i): float(v) for i, v in d.items()} for d in scales]
    if any(not 0 < v < float("inf") for table in scales for v in table.values()):
        raise ValueError("Calibration scales must be finite and positive")
    if take8:
        for i, block in enumerate(blocks):
            if i not in take8:
                continue
            for lin in (block.ffn[0], block.ffn[2]):
                w = lin.weight.detach().cuda().float()
                scale = (w.abs().amax() / 448).clamp_min(1e-12).reshape(1)
                lin.weight = torch.nn.Parameter(
                    (w / scale).clamp(-448, 448).to(FP8), requires_grad=False
                )
                lin.register_buffer("fp8_scale", scale)
        patch_fp8(pipe, take8, *scales)
    if len(take8) < 30:
        from comfy_kitchen.backends.cuda import quantize_nvfp4, scaled_mm_nvfp4

        # Explicit CUDA backend: no emulated GEMM fallback.
        for i, block in enumerate(blocks):
            if i in take8:
                continue
            block.ffn[1] = torch.nn.Identity()
            for k, j in ((0, 0), (2, 1)):
                lin = block.ffn[k]
                w = lin.weight.detach().cuda().contiguous()
                scale = (w.abs().amax().float() / 2688).clamp_min(1e-12).reshape(1)
                q, bs = quantize_nvfp4(w, scale, pad_16x=True)
                lin.weight = torch.nn.Parameter(q, requires_grad=False)
                lin.register_buffer("block_scale", bs)
                lin.register_buffer("weight_scale", scale)
                lin.register_buffer(
                    "act_scale",
                    torch.tensor(
                        [scales[j][i] / 6], dtype=torch.float32, device="cuda"
                    ),
                )

                def forward(self, x, second=(k == 2)):
                    shape = x.shape
                    flat = x.reshape(-1, shape[-1]).contiguous()
                    if second:
                        act, ab = gelu_pack(flat, self.act_scale)
                    else:
                        act, ab = quantize_nvfp4(flat, self.act_scale, pad_16x=True)
                    result = scaled_mm_nvfp4(
                        act,
                        self.weight,
                        self.act_scale,
                        self.weight_scale,
                        ab,
                        self.block_scale,
                        out_dtype=torch.bfloat16,
                    )
                    result = result[: x.numel() // shape[-1]]
                    if self.bias is not None:
                        result = result + self.bias
                    return result.reshape(*shape[:-1], -1)

                lin.forward = forward.__get__(lin, type(lin))
    gc.collect()
    torch.cuda.empty_cache()
