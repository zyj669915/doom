"""R5: official MaleCNS v1.0 compile with locked hashes, plus eye geometry."""
from __future__ import annotations

import json
import time
from pathlib import Path

from flycns.release import compile_malecns_v1
from flycns.compiled import read_compiled

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
RAW = ROOT / "raw"
OUT = ROOT / "compiled"


def main():
    log = []

    def say(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        log.append(line)

    t0 = time.time()
    manifest = compile_malecns_v1(RAW, OUT, progress=say)
    elapsed = time.time() - t0
    say(f"compile done in {elapsed:.1f}s")
    (ROOT / "compile_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (ROOT / "compile_log.txt").write_text("\n".join(log), encoding="utf-8")
    g = read_compiled(OUT)
    print("neurons", g.n_neurons, "edges", len(g["csr_indices"]),
          "synapses", int(g["csr_count"].astype("int64").sum()), flush=True)


if __name__ == "__main__":
    main()
