"""Offline validation: no GPU or network required."""
import ast
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for f in root.rglob("*.py"):
    ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
for f in root.rglob("*.json"):
    json.loads(f.read_text(encoding="utf-8"))
h = root / "models/minimax-h3"
for phase, count in [("r4", 4), ("r5", 8)]:
    files = list((h/phase/"api").glob("*.json"))
    assert len(files) == count
    for f in files:
        p = json.loads(f.read_text())
        assert p["138"]["inputs"]["value"].startswith("Replace with")
        assert p["129"]["inputs"]["noise_seed"] == 4568
        assert p["124"]["inputs"]["steps"] == 20
        assert p["124"]["inputs"]["model"] == p["126"]["inputs"]["model"]
        for node in p.values():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    assert v[0] in p, (f, v)
assert len(json.loads((h/"r5/results/distribution.json").read_text())) == 50
assert len((h/"r5/results/verified_calls.txt").read_text().splitlines()) == 7
print("OK: Python syntax, JSON, 12 workflows, 50 layers, 7 R5 runs")

subprocess.run([sys.executable, str(root / "tools/check_quantization.py")], check=True)
subprocess.run([sys.executable, str(h / "audio/verify.py")], check=True)
