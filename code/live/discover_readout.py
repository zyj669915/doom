"""从脑里"找"可用的读出细胞：不是先验选 DNp20，而是实测谁对画面敏感。

流程：固定 6 个视觉条件（暗 / 暗灰 / 亮 / 左条 / 右条 / 上条），
每个条件先静置再用 8 个 tic 统计每个细胞的放电率，
然后在读出池（下行 + 运动神经元）里挑：
  转向通道：左条比右条更能激活的细胞（→ 左转）、右条更能激活的（→ 右转）
  前进通道：亮度升高时放电率上升的细胞
输出：candidates.json + 打印候选清单（供 readout.py 重建用）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.brain import StimBrain  # noqa: E402
from live.readout import readout_pool  # noqa: E402
from live.retina import Retina  # noqa: E402
from live.visual_control import frame  # noqa: E402

GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
OUT = Path(r"D:\doom\00_archive\2026-11-24")

CONDITIONS = ["dark", "step_0.2", "step_0.8", "bar_left", "bar_right", "bar_top"]


def measure_all(brain, retina, gain, tics=8, rest=6, ms=100.0):
    acc = {}
    for cond in CONDITIONS:
        rgb = frame(cond)
        retina.reset()
        for _ in range(rest):
            brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * gain)
        counts = np.zeros(brain.n, np.int64)
        for _ in range(tics):
            c, _ = brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * gain)
            counts += c
        acc[cond] = counts / (tics * ms / 1000.0)
        print(f"  {cond}: spikes={int(counts.sum())} active_cells={int((counts>0).sum())}", flush=True)
    return acc


def main():
    gain = 20.0
    z = np.load(GRAPH, allow_pickle=False)
    brain = StimBrain(GRAPH)
    retina = Retina(z["uv"])
    superclass = z["superclass"]

    print("测量各视觉条件下的全脑放电率", flush=True)
    acc = measure_all(brain, retina, gain)

    pool = readout_pool(superclass)
    ids = z["ids"]
    L, R = acc["bar_left"], acc["bar_right"]
    dim, bright = acc["step_0.2"], acc["step_0.8"]

    base = np.minimum(L, R)
    left_score = (L - R) / (np.abs(L) + np.abs(R) + 2.0)
    right_score = (R - L) / (np.abs(L) + np.abs(R) + 2.0)
    fwd_score = (bright - dim) / (bright + dim + 2.0)

    def top(score, k=8, min_rate=5.0):
        s = score[pool]
        rate = np.maximum(L, R)[pool]
        ok = rate >= min_rate
        idx = pool[ok][np.argsort(-s[ok])[:k]]
        return [{"index": int(i), "id": str(ids[i]), "superclass": str(superclass[i]),
                 "rate_left": round(float(L[i]), 1), "rate_right": round(float(R[i]), 1),
                 "rate_bright": round(float(bright[i]), 1), "rate_dim": round(float(dim[i]), 1),
                 "score": round(float(score[i]), 3)} for i in idx]

    cand = {"gain": gain, "turn_left": top(left_score), "turn_right": top(right_score),
            "forward": top(fwd_score)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "readout_candidates.json").write_text(json.dumps(cand, indent=2, ensure_ascii=False), encoding="utf-8")

    for ch in ("turn_left", "turn_right", "forward"):
        print(f"\n[{ch}]", flush=True)
        for c in cand[ch]:
            print(f"  {c['superclass']:<18s} id={c['id']:>7s} L={c['rate_left']:6.1f} "
                  f"R={c['rate_right']:6.1f} bright={c['rate_bright']:6.1f} "
                  f"dim={c['rate_dim']:6.1f} score={c['score']:+.3f}", flush=True)

    np.savez_compressed(OUT / "condition_rates.npz", **acc)
    print("saved candidates", flush=True)


if __name__ == "__main__":
    main()
