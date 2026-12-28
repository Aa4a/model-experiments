"""Fetch the pinned upstream source tree without executing its installer."""
import hashlib
from pathlib import Path
import tarfile
import requests

sha = "d0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b"
url = "https://pypi.org/pypi/flash-attn/2.8.3.post2/json"
archive = Path("fa.tgz")
if not archive.exists():
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    file = next(x for x in response.json()["urls"] if x["digests"]["sha256"] == sha)
    response = requests.get(file["url"], timeout=180)
    response.raise_for_status()
    archive.write_bytes(response.content)
if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
    raise SystemExit("Unexpected archive digest")
if Path("fa").exists():
    raise SystemExit("fa already exists; use the previous verified tree or a clean directory")
with tarfile.open(archive) as data:
    root = data.getmembers()[0].name.split("/")[0]
    if root != "flash_attn-2.8.3.post2":
        raise SystemExit("Unexpected top-level folder")
    data.extractall(filter="data")
Path(root).rename("fa")
