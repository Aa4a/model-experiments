"""Offline regression checks for the published CLEAR and SCAIL-2 experiments."""

import csv
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

models = Path(__file__).resolve().parents[1] / "models"
precision = models / "clear/precision"
schedule = models / "clear/scheduling"
mixed = models / "scail2/mixed-precision"
packing = models / "scail2/packing"
sys.path[:0] = [str(schedule), str(mixed)]

import layout  # noqa: E402
from replay import select, trials  # noqa: E402
from windows import balanced_segments, model_size, padded_count  # noqa: E402


def rows(folder, name, count):
    with (folder / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == count and all(
        None not in r and None not in r.values() for r in data
    )
    return data


def reduction(a, b):
    return round((1 - Decimal(b) / Decimal(a)) * 100, 2)


def check_clear():
    cfg = json.loads((precision / "api/ffn.json").read_text())
    ffn = rows(precision, "ffn", 5)
    assert set(cfg["fp8_blocks"]) == {r["mode"] for r in ffn}
    assert cfg["blocks"] * cfg["linear_per_block"] == 60
    assert cfg["fp8_blocks"]["late4"] == list(range(15))
    assert cfg["fp8_blocks"]["early4"] == list(range(15, 30))
    assert (
        min(ffn, key=lambda r: float(r["wall_s"]))["mode"] == cfg["default"] == "all4"
    )
    roi = rows(precision, "roi", 2)
    assert reduction(*[r["wall_s"] for r in roi]) == Decimal("2.92")
    proj = rows(precision, "projection", 4)
    assert all(float(r["process_s"]) > float(r["wall_s"]) for r in proj)
    names = {r["variant"] for r in proj}
    for pair in rows(precision, "quality", 3):
        assert {pair["reference"], pair["candidate"]} <= names
    assert len({(r["region"], r["state"]) for r in rows(precision, "gate", 4)}) == 4
    for r in rows(schedule, "decode", 4):
        assert padded_count(int(r["frames"])) == int(r["padded"])
        assert r["same_video_and_masks"] == "True"
    late, all4 = trials("late4"), trials("all4")
    assert Counter(r["status"] for r in late) == {"ok": 71, "oom": 8}
    assert len(all4) == 22 and sum("wall_s" in r for r in all4) == 11
    for r in late + all4:
        if r["status"] == "oom":
            assert "seconds" not in r
            continue
        assert r["status"] == "ok" and min(r["seconds"], r["peak_gib"]) > 0
        parts = balanced_segments(r["n"], r["capacity"])
        assert (
            len(parts) == r["parts"]
            and sum(p["padded_frames"] for p in parts) == r["processed"]
        ), r
        pos = 0
        for p in parts:
            assert p["owned_start"] == pos < p["owned_end"]
            pos = p["owned_end"]
            assert p["source_start"] == max(0, p["owned_start"] - 8)
            assert p["source_end"] == min(r["n"], pos + 8)
            assert (
                padded_count(p["source_end"] - p["source_start"])
                == p["padded_frames"]
                <= r["capacity"]
            )
        assert pos == r["n"]
    for budget, n, enc, t in [(14.5, 1, 6, 125.815), (10, 2, 3, 125.959)]:
        best = select(late, (720, 96), 1335, budget)
        assert (len(best["segments"]), best["encode"], best["median_s"]) == (n, enc, t)
        assert (
            best["decode"] == 2 and best["peak_gib"] <= budget and best["repeats"] == 3
        )
    assert select(all4, (720, 96), 1335, 10)["status"] == "probe_required"
    assert select(all4, (352, 320), 180, 13.8)["median_s"] == 23.334
    assert model_size(1280, 720) == (448, 256)


def check_scail():
    expected = layout.expected()
    assert Counter(expected.values()) == {"nvfp4": 376, "mxfp8": 104}
    assert all(expected[f"blocks.{i}.ffn.2"] == "nvfp4" for i in range(40))
    layers = {k: {"format": v} for k, v in expected.items()}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "header"

        def write_header():
            h = {f"{i}.weight": {"dtype": "BF16"} for i in range(253)}
            h["__metadata__"] = {
                "_quantization_metadata": json.dumps({"layers": layers})
            }
            content = json.dumps(h).encode()
            path.write_bytes(len(content).to_bytes(8, "little") + content)

        write_header()
        assert layout.verify(path) == expected
        layers["blocks.0.self_attn.q"]["format"] = "nvfp4"
        write_header()
        try:
            layout.verify(path)
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect layout accepted")
    cfg = json.loads((mixed / "api/portrait.json").read_text())
    data = rows(mixed, "offline", 6)
    assert cfg["ffn_specialized_calls"] == cfg["steps"] * 40
    assert cfg["reused"] / cfg["projections"] == 0.4
    assert round(mean(cfg["offline_repeats_s"]), 2) == float(data[-1]["wall_s"])
    assert reduction(data[0]["wall_s"], data[-1]["wall_s"]) == Decimal("64.90")
    assert rows(mixed, "service", 3)[-1]["output_frames"] == "240"
    rows(mixed, "memory", 3)
    cases = rows(packing, "packing", 4)
    assert reduction(cases[0]["before_s"], cases[0]["after_s"]) == Decimal("37.79")
    assert Decimal(cases[2]["after_s"]) + Decimal(cases[2]["tracking_s"]) == Decimal(
        "423.93"
    )


if __name__ == "__main__":
    check_clear()
    check_scail()
    print(
        "OK: CLEAR 101 trials, 8 OOM, 5 FFN modes; SCAIL-2 480 layouts, timing and header tests"
    )
