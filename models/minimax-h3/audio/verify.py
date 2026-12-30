"""Check aggregate tables with Python's standard library."""
import csv
from pathlib import Path


def rows(name):
    with Path(__file__).with_name(name + ".csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index(name):
    data = rows(name)
    result = {(r["model"], int(r["step"])): r for r in data}
    assert len(result) == len(data) == 9
    return result


m, grid = index("merge"), index("strength")
for group in ("joint", "dual", "qat"):
    for step in (100, 200, 300):
        r = grid[group, step]
        values = [float(v) for k, v in r.items() if k.startswith("g")]
        assert len(values) == 7 and all(v > 0 for v in values)
        assert abs(float(r["g1"]) - float(m[group, step]["independent_fm"])) <= 6e-6

counts = {}
for r in rows("blind"):
    votes = [int(r[k]) for k in ("win", "tie", "loss", "uncertain", "missing")]
    assert min(votes) >= 0 and sum(votes) == 8
    counts[r["candidate"], r["control"]] = votes
assert len(counts) == 7 and counts["qat", "native"] == [0, 2, 6, 0, 0]
paired = [counts[k, k + "-ref"] for k in ("joint", "dual", "qat")]
assert list(map(sum, zip(*paired))) == [21, 2, 1, 0, 0]
print("OK: H3 audio, 63 strengths, 9 merge comparisons, 56 paired ratings")
