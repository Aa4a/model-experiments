"""Test window gathering against explicit 3x3x3 unfolding on SM120."""

import torch
from comfy_kitchen.backends.cuda import quantize_nvfp4, scaled_mm_nvfp4
from conv_pack import pack, patch
from gelu_pack import gelu_pack


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This test targets SM120")
    torch.manual_seed(42)
    c = 64
    x = torch.randn((1, 5, 7, 9, c), device="cuda", dtype=torch.bfloat16)
    scale = x.abs().amax().float() / 2688
    q, s = pack(x, scale)
    m, k = 3 * 5 * 7, ((27 * c + 127) // 128) * 128
    a, b = patch(q, s, 0, m, 3, 5, 7, c, k)
    ref = x.unfold(1, 3, 1).unfold(2, 3, 1).unfold(3, 3, 1)
    ref = ref.permute(0, 1, 2, 3, 5, 6, 7, 4).reshape(m, -1)
    ref = torch.nn.functional.pad(ref, (0, k - 27 * c))
    qa, qb = quantize_nvfp4(ref, scale, pad_16x=True)
    if not torch.equal(a, qa) or not torch.equal(
        b.view(torch.uint8), qb.view(torch.uint8)
    ):
        raise ValueError("Incorrect window payload or block scales")
    weights = torch.randn(128, k, device="cuda", dtype=x.dtype)
    ws = weights.abs().amax().float() / 2688
    w, wb = quantize_nvfp4(weights, ws, pad_16x=True)
    for label, (data, scales) in [("gather", (a, b)), ("gelu", gelu_pack(ref, scale))]:
        y = scaled_mm_nvfp4(data, w, scale, ws, scales, wb, out_dtype=x.dtype)
        if y[:m].shape != (m, 128) or not torch.isfinite(y[:m]).all():
            raise ValueError(label)
        print(label, "GEMM OK")


if __name__ == "__main__":
    main()
