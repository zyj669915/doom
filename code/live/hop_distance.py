"""遍历图结构：给定读出池，算每个解剖分组到读出的最短跳数。

用途：解释刺激表结果。如果某组到读出的最短跳数是 6–8 跳、且每跳只有几百条边，
那么注入电流几乎不可能在 100 ms 内改变读出——这不是"脑不响应"，是路径太远。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live.readout import STIM_GROUPS, load_manifest  # noqa: E402

GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
MANIFEST = r"D:\fly\doomfly\outputs\doom\malecns_v1\manifest.json"
OUT = Path(r"D:\doom\00_archive\2026-11-24")


def main(max_level=10):
    t0 = time.perf_counter()
    z = np.load(GRAPH, allow_pickle=False)
    ptr, post = z["ptr"], z["post"]
    n = len(z["ids"])
    superclass = z["superclass"]
    manifest = load_manifest(MANIFEST)
    reads = np.array([int(e["index"]) for e in manifest["readouts"]], np.int64)

    cnt = np.bincount(post, minlength=n)
    rev_ptr = np.zeros(n + 1, np.int64)
    np.cumsum(cnt, out=rev_ptr[1:])
    order = np.argsort(post, kind="stable")
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))
    rev_src = src[order]
    del order, src
    print(f"rev-CSR built in {time.perf_counter()-t0:.1f}s", flush=True)

    dist = np.full(n, 255, np.uint8)
    dist[reads] = 0
    frontier = reads
    for level in range(1, max_level + 1):
        lens = rev_ptr[frontier + 1] - rev_ptr[frontier]
        total = int(lens.sum())
        if total == 0:
            break
        starts = np.repeat(rev_ptr[frontier], lens)
        offs = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        preds = rev_src[starts + offs]
        preds = preds[dist[preds] == 255]
        preds = np.unique(preds)
        dist[preds] = level
        frontier = preds
        print(f"level {level}: {len(preds)} new neurons ({time.perf_counter()-t0:.1f}s)", flush=True)

    groups = {}
    for g in STIM_GROUPS:
        m = superclass == g
        d = dist[m]
        groups[g] = {"n": int(m.sum()),
                     "min_hop": int(d.min()) if m.any() else None,
                     "within_3": int((d <= 3).sum()), "within_5": int((d <= 5).sum()),
                     "within_8": int((d <= 8).sum()),
                     "unreachable": int((d == 255).sum())}
    # 读出池自身
    pool_sc = ("descending_neuron", "vnc_motor", "cb_motor")
    pool = np.flatnonzero(np.isin(superclass, pool_sc))
    groups["_readout_pool"] = {"n": int(len(pool)), "min_hop": 0,
                               "within_3": int((dist[pool] <= 3).sum()),
                               "within_5": int((dist[pool] <= 5).sum()),
                               "within_8": int((dist[pool] <= 8).sum()),
                               "unreachable": int((dist[pool] == 255).sum())}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hop_distance.json").write_text(
        json.dumps({"max_level": max_level, "groups": groups}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    for g, v in groups.items():
        print(f"{g:>20s} n={v['n']:6d} min_hop={v['min_hop']} within3={v['within_3']:5d} "
              f"within5={v['within_5']:5d} unrea={v['unreachable']:6d}", flush=True)
    print(f"total {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
