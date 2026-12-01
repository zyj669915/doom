"""Paths and small helpers for the isolated development baseline."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
MAIN = Path(r"D:\doom")
VENDOR = Path(r"D:\fly\doomfly")
REFERENCE = Path(r"D:\doomfly")
GRAPH = VENDOR / "outputs/doom/malecns_v1/graph.npz"
BRAIN_MANIFEST = GRAPH.with_name("manifest.json")
DATA = VENDOR / "connectome_data/malecns_v1"
FROZEN = MAIN / "diagnostics/2026-11-30-monitor-replay"
LATEST = MAIN / "diagnostics/2026-11-30-column-replay-r3"
COLUMN = MAIN / "diagnostics/2026-11-30-column-replay"
DT = .1
FRAME_MS = 100


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def arm(name, module):
    p = str(OUT / "copies")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module(f"arm_{name}.live.{module}")
