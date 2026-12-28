"""Compare both payload and scale bytes against Comfy Kitchen Triton on SM120."""

import torch
from comfy_kitchen.backends import triton as reference
from nvpack import pack, pack_mx


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This test targets SM120")
    torch.manual_seed(42)
    for m in (33, 512, 12528, 46368, 49664, 77868):
        x = torch.randn(m, 5120, device="cuda", dtype=torch.float16)
        x[0].zero_()
        x[1, ::3] = -0.0
        scale = (x.abs().amax() / 2688).float()
        for fmt in ("mxfp8", "nvfp4"):
            if fmt == "mxfp8":
                a = reference.quantize_mxfp8(x, pad_32x=True)
                b = pack_mx(x)
            else:
                a = reference.quantize_nvfp4(x, scale, pad_16x=True)
                b = pack(x, scale)
            for label, u, v in zip(("payload", "scales"), a, b, strict=True):
                if u.dtype != v.dtype or not torch.equal(
                    u.view(torch.uint8), v.view(torch.uint8)
                ):
                    raise ValueError((m, fmt, label))
            print(m, fmt, "OK")
            del a, b, u, v
        del x


if __name__ == "__main__":
    main()
