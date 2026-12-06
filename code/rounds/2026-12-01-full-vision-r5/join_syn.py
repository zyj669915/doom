from pathlib import Path
ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5\raw")
prefix = ROOT / "syn-points-male-cns-v1.0-minconf-0.5.feather"
parts = [ROOT / f"part{i}" for i in range(8)]
out = ROOT / "syn-points-male-cns-v1.0-minconf-0.5.feather.joined"
with open(out, "wb") as w:
    with open(prefix, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            w.write(b)
    for p in parts:
        with open(p, "rb") as f:
            while True:
                b = f.read(1 << 22)
                if not b:
                    break
                w.write(b)
print(out.stat().st_size)
