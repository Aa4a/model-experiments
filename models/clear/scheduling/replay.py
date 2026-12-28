"""Select only measured profiles, without interpolation or cross-precision fallback."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from windows import balanced_segments, model_size


def trials(mode):
    path = Path(__file__).parent / "results" / (mode + ".jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def select(rows, size, frames, budget):
    groups = defaultdict(list)
    for row in rows:
        if tuple(row["model"]) == size and row["n"] == frames and row["status"] == "ok":
            groups[row["capacity"], row["encode"], row["decode"]].append(row)
    options = []
    for (cap, enc, dec), runs in groups.items():
        peak = max(r["peak_gib"] for r in runs)
        if peak > budget:
            continue
        walls = [r["wall_s"] for r in runs if "wall_s" in r]
        for r in runs:
            walls.extend(r.get("wall_repeats", []))
        values = walls or [r["seconds"] for r in runs]
        options.append(
            dict(
                scope="wall" if walls else "model",
                median_s=median(values),
                repeats=len(values),
                peak_gib=peak,
                encode=enc,
                decode=dec,
                segments=balanced_segments(frames, cap),
            )
        )
    if not options:
        return {"status": "probe_required"}
    return min(
        options, key=lambda x: (x["scope"] != "wall", x["median_s"], x["peak_gib"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all4", "late4"])
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("frames", type=int)
    parser.add_argument("budget_gib", type=float)
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.budget_gib < float("inf"):
        parser.error("frames and memory budget must be positive and finite")
    size = model_size(args.width, args.height)
    result = select(trials(args.mode), size, args.frames, args.budget_gib)
    print(json.dumps(dict(mode=args.mode, model=size, **result), indent=2))
