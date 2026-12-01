"""视觉—动作通道验证：画面变化能否被正确转换成行为。

这是用户关心的核心一问（"画面传进脑这一步有没有问题"）。
固定若干视觉刺激，每个刺激先静置、再测 10 个 tic，比较转向/前进/攻击三个通道。

判据：
1. 亮条在左 vs 在右 → turn 反向（方向一致性）
2. 均匀灰 vs 全黑 → 行为有可测差异（否则"黑屏≡正常"）
3. 亮度阶梯（暗→亮）→ forward 单调
4. 左条/右条时 DNp20 左右放电率反向（读出可读）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.brain import StimBrain  # noqa: E402
from live.readout import MeasuredReadout, load_manifest  # noqa: E402
from live.retina import Retina  # noqa: E402

GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
MANIFEST = r"D:\fly\doomfly\outputs\doom\malecns_v1\manifest.json"
OUT = Path(r"D:\doom\00_archive\2026-11-24")
H, W = 480, 640
GAIN = 20.0


def frame(kind, level=0.9):
    img = np.zeros((H, W, 3), np.uint8)
    if kind == "dark":
        return img
    if kind == "gray":
        return np.full((H, W, 3), 128, np.uint8)
    if kind == "bar_left":
        img[:, 40:110, :] = int(level * 255)
        return img
    if kind == "bar_right":
        img[:, W - 110:W - 40, :] = int(level * 255)
        return img
    if kind == "bar_top":
        img[30:100, :, :] = int(level * 255)
        return img
    if kind.startswith("step"):
        return np.full((H, W, 3), int(float(kind.split("_")[1]) * 255), np.uint8)
    raise ValueError(kind)


def run(pattern, brain, retina, readout, tics=10, rest=6, warm=10, ms=100.0):
    retina.reset()
    rgb = frame(pattern)
    for _ in range(rest + warm):
        brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * GAIN)
    rows = []
    for _ in range(tics):
        counts, _ = brain.step(retina.step(rgb), ms, retina_gain_vec=retina.rgain * GAIN)
        rows.append(readout.decode(counts, ms / 1000.0))
    return {"turn": float(np.mean([x["turn"] for x in rows])),
            "turn_std": float(np.std([x["turn"] for x in rows])),
            "forward": float(np.mean([x["forward"] for x in rows])),
            "attack": float(np.mean([1.0 if x["attack"] else 0.0 for x in rows])),
            "rates": {k: round(float(np.mean([x["rates"][k] for x in rows])), 2)
                      for k in rows[-1]["rates"]}}


def main():
    z = np.load(GRAPH, allow_pickle=False)
    brain = StimBrain(GRAPH)
    retina = Retina(z["uv"])
    readout = MeasuredReadout(load_manifest(MANIFEST), None, brain.n)

    patterns = ["dark", "gray", "bar_left", "bar_right", "bar_top",
                "step_0.15", "step_0.35", "step_0.55", "step_0.8"]
    res = {p: run(p, brain, retina, readout) for p in patterns}
    for p in patterns:
        v = res[p]
        print(f"{p:>10s} turn={v['turn']:+.2f}+-{v['turn_std']:.2f} fwd={v['forward']:5.2f} "
              f"att={v['attack']:.2f} | DNp20R={v['rates']['DNp20_R']:5.1f} "
              f"DNp20L={v['rates']['DNp20_L']:5.1f} DNpe017R={v['rates']['DNpe017_R']:5.1f}", flush=True)

    lr = res["bar_left"]["turn"] - res["bar_right"]["turn"]
    gray_dark = abs(res["gray"]["turn"] - res["dark"]["turn"])
    steps = [res[f"step_{s}"]["forward"] for s in ("0.15", "0.35", "0.55", "0.8")]
    dnp = (res["bar_right"]["rates"]["DNp20_R"] - res["bar_right"]["rates"]["DNp20_L"]) - \
          (res["bar_left"]["rates"]["DNp20_R"] - res["bar_left"]["rates"]["DNp20_L"])
    checks = {
        "left_right_reversal": {"value": round(lr, 2), "pass": bool(lr < -1.0)},
        "gray_vs_dark": {"value": round(gray_dark, 2), "pass": bool(gray_dark > 0.5)},
        "forward_monotonic": {"value": [round(s, 2) for s in steps],
                              "pass": bool(all(steps[i] < steps[i + 1] + 1e-3 for i in range(3)))},
        "dnp20_reversal": {"value": round(dnp, 1), "pass": bool(dnp > 5.0)},
    }
    payload = {"patterns": res, "checks": checks, "gain": GAIN,
               "all_pass": all(c["pass"] for c in checks.values()),
               "protocol": {"neural_ms_per_tic": 100.0, "tics": 10, "rest": 6, "warmup": 10,
                            "input": "synthetic frames through Retina(cluster)"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "visual_control.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# 视觉—动作通道验证（gain=20，实测读出）", "",
             "| 刺激 | turn | forward | attack | DNp20_R | DNp20_L | DNpe017_R |",
             "|---|---|---|---|---|---|---|"]
    for p in patterns:
        v = res[p]
        lines.append(f"| {p} | {v['turn']:+.2f} | {v['forward']:.2f} | {v['attack']:.2f} "
                     f"| {v['rates']['DNp20_R']:.1f} | {v['rates']['DNp20_L']:.1f} "
                     f"| {v['rates']['DNpe017_R']:.1f} |")
    lines += ["", "## 判定", "", "| 检查 | 数值 | 结果 |", "|---|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {v['value']} | {'PASS' if v['pass'] else 'FAIL'} |")
    lines += ["", f"**总判定：{'通过' if payload['all_pass'] else '不通过'}**"]
    (OUT / "visual_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[lines.index("## 判定"):]), flush=True)


if __name__ == "__main__":
    main()
