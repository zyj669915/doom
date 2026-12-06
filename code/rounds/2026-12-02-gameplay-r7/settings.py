"""R7 paths and immutable experiment definition."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R6_CODE = HERE.parent / "2026-12-01-gpu-gameplay-r6"
R6_ROOT = Path(os.environ.get("R7_R6_ROOT", "/root/doom-r6"))
R5 = Path(os.environ.get("R7_R5_ROOT", "/root/doom/diagnostics/2026-12-01-full-vision-r5"))
ACC = R6_ROOT / ".r6-acc" / "acc"
GRAY = R6_ROOT / "runs" / "bench" / "r5_reference_gray.npy"
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(R6_CODE))
