"""Derive the expected SCAIL-2 layout and optionally check a local safetensors header."""

import argparse
import json
from collections import Counter
from pathlib import Path


def expected():
    names = (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.k_img",
        "cross_attn.v_img",
        "cross_attn.o",
        "ffn.0",
        "ffn.2",
    )
    layout = {}
    for i in range(40):
        mx = {"self_attn.v", "self_attn.o"}
        if i < 4 or i >= 36:
            mx.update(("self_attn.q", "self_attn.k", "ffn.0"))
        for name in names:
            layout[f"blocks.{i}.{name}"] = "mxfp8" if name in mx else "nvfp4"
    return layout


def verify(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError("Invalid header length")
        header = json.loads(f.read(length))
    layers = json.loads(header["__metadata__"]["_quantization_metadata"])["layers"]
    actual = {name: row["format"] for name, row in layers.items()}
    diff = sorted(actual.items() ^ expected().items())
    if diff:
        raise ValueError(
            f"Unexpected module layouts (first 10 differences): {diff[:10]}"
        )
    bf16 = sum(
        v.get("dtype") == "BF16" for k, v in header.items() if k.endswith(".weight")
    )
    if bf16 != 253:
        raise ValueError(f"Expected 253 BF16 weights, found {bf16}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        print(
            "Verified header, BF16 weights=253",
            Counter(verify(args.checkpoint).values()),
        )
    else:
        print("Expected layout only", Counter(expected().values()))
