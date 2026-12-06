import csv

import numpy as np

rows = list(csv.DictReader(open("data/scene_metrics.csv", encoding="utf-8")))
G = 4.25e-5
keys = [("attack", "开火"), ("left", "左转"), ("right", "右转"), ("forward", "前进"), ("back", "后退")]
print(f"{'scene':16s}" + "".join(f"{zh:>8}" for _, zh in keys))
for lab in dict.fromkeys(r["key"] for r in rows):
    sel = [r for r in rows if r["key"] == lab]
    vals = [np.mean([max(float(r[k]), 0) / G for r in sel]) for k, _ in keys]
    print(f"{lab:16s}" + "".join(f"{v:8.2f}" for v in vals))