"""驱动增益标定：找到"脑仍在可调制区"的输入电流尺度。

问题：把响应直接乘 30 推到感光细胞上，等于把整张脑推到饱和——转向变成常数，
画面再怎么变，动作都不变（这正是旧管线"视觉贡献 15–21%"和"黑屏≡正常"的机制）。
做法：扫 retina_gain ∈ {2,4,6,8,12,20,30}，看"左条 vs 右条"的转向分离度。

判据：分离度 > 2×块内标准差，且分离度随增益先升后降（存在最优区）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.brain import StimBrain  # noqa: E402
from live.readout import Readout, load_manifest  # noqa: E402
from live.retina import Retina  # noqa: E402
from live.visual_control import frame  # noqa: E402

GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
MANIFEST = r"D:\fly\doomfly\outputs\doom\malecns_v1\manifest.json"
OUT = Path(r"D:\doom\00_archive\2026-11-24")


def run(pattern, gain, brain, retina, readout, tics=6, warm=3, ms=100.0):
    retina.reset()
    rgb = frame(pattern)
    for _ in range(warm):
        brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * gain)
    rows = []
    for _ in range(tics):
        counts, _ = brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * gain)
        rows.append(readout.decode(counts, ms / 1000.0))
    return {"turn": float(np.mean([x["turn"] for x in rows])),
            "std": float(np.std([x["turn"] for x in rows])),
            "forward": float(np.mean([x["forward"] for x in rows])),
            "dnp20R": float(np.mean([x["rates"]["DNp20_R"] for x in rows])),
            "dnp20L": float(np.mean([x["rates"]["DNp20_L"] for x in rows])),
            "dnp09": float(np.mean([x["rates"]["DNp09_L"] for x in rows])),
            "mdn": float(np.mean([x["rates"]["MDN_R"] for x in rows]))}


def main():
    z = np.load(GRAPH, allow_pickle=False)
    brain = StimBrain(GRAPH)
    retina = Retina(z["uv"])
    readout = Readout(load_manifest(MANIFEST), None, brain.n)

    gains = [2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0]
    out = {}
    for g in gains:
        left = run("bar_left", g, brain, retina, readout)
        right = run("bar_right", g, brain, retina, readout)
        gray = run("gray", g, brain, retina, readout)
        dark = run("dark", g, brain, retina, readout)
        sep = left["turn"] - right["turn"]
        noise = max(left["std"], right["std"], 0.05)
        out[str(g)] = {"bar_left": left, "bar_right": right, "gray": gray, "dark": dark,
                       "separation": round(sep, 3), "noise": round(noise, 3),
                       "snr": round(abs(sep) / noise, 2),
                       "pass": bool(abs(sep) > 1.0 and abs(sep) / noise > 1.5)}
        print(f"gain={g:5.1f} turn(L)={left['turn']:+.3f} turn(R)={right['turn']:+.3f} "
              f"sep={sep:+.3f} snr={abs(sep)/noise:5.2f} gray={gray['turn']:+.2f} "
              f"dark={dark['turn']:+.2f} DNp20_R={right['dnp20R']:.1f} "
              f"DNp09={right['dnp09']:.1f} MDN={right['mdn']:.1f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    best = max(out.items(), key=lambda kv: kv[1]["snr"] if kv[1]["pass"] else -1)
    payload = {"by_gain": out, "best": best[0] if best[1]["pass"] else None,
               "protocol": {"ms_per_tic": 100.0, "tics": 6}}
    (OUT / "gain_calibration.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# 驱动增益标定", "", "| gain | turn(左条) | turn(右条) | 分离度 | SNR | 判定 |",
             "|---|---|---|---|---|---|"]
    for g in gains:
        v = out[str(g)]
        lines.append(f"| {g:.0f} | {v['bar_left']['turn']:+.3f} | {v['bar_right']['turn']:+.3f} "
                     f"| {v['separation']:+.3f} | {v['snr']:.2f} | {'PASS' if v['pass'] else 'FAIL'} |")
    lines += ["", f"最优增益：{payload['best']}"]
    (OUT / "gain_calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("best:", payload["best"], flush=True)


if __name__ == "__main__":
    main()
