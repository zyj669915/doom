"""输出层验证：读出权重是否"有效"，即刺激能否被正确转换成动作。

两个实验：
A. 剂量—反应（每类命名读出）：给某类细胞注入 15/30/60，看该类放电率是否单调上升，
   以及它对应的动作通道是否沿声明方向移动 → 判定"可读懂 / 单调 / 方向一致"。
B. 超类扫描：给 10 个解剖分组各注入 40，看 6 个读出率与 3 个动作通道各变化多少
   → 判定"哪一层真的能控制输出"（这也是"第一步"的通过/不通过依据）。

固定输入：均匀灰 response=0.5，不接游戏，避免视觉混淆。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.brain import StimBrain  # noqa: E402
from live.readout import (STIM_GROUPS, Readout, load_manifest,  # noqa: E402
                          superclass_indices)

GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
MANIFEST = r"D:\fly\doomfly\outputs\doom\malecns_v1\manifest.json"
OUT = Path(r"D:\doom\00_archive\2026-11-24")


def make_brain():
    brain = StimBrain(GRAPH)
    n_ret = len(brain.retina)
    resp = np.full(n_ret, 0.5, np.float32)
    gain_vec = np.ones(n_ret, np.float32)
    return brain, resp, gain_vec


def measure(brain, resp, gain_vec, readout, idx=None, dose=0.0, tics=8, warm=5, ms=100.0):
    if idx is None or dose == 0:
        brain.clear_stim()
    else:
        brain.clear_stim()
        brain.add_stim(idx, dose)
    for _ in range(warm):
        counts, _ = brain.step(resp, ms, retina_gain_vec=gain_vec)
    rows = []
    for _ in range(tics):
        counts, _ = brain.step(resp, ms, retina_gain_vec=gain_vec)
        a = readout.decode(counts, ms / 1000.0)
        rows.append(a)
    rates = {k: v for k, v in rows[-1]["rates"].items()}
    turn = float(np.mean([r["turn"] for r in rows]))
    forward = float(np.mean([r["forward"] for r in rows]))
    attack = float(np.mean([1.0 if r["attack"] else 0.0 for r in rows]))
    return {"rates": rates, "turn": turn, "forward": forward, "attack": attack,
            "spikes": int(counts.sum())}


def part_a(brain, resp, gain_vec, readout, entries):
    doses = [15.0, 30.0, 60.0]
    out = []
    expect_sign = {"DNa02": +1, "DNp20": +1, "DNp09": +1, "MDN": -1, "DNpe017": -1}
    for e in entries:
        typ, side = e["type"], e["side"]
        if typ not in expect_sign:
            continue
        idx = np.array([int(e["index"])], np.int64)
        base = measure(brain, resp, gain_vec, readout)
        curve = [measure(brain, resp, gain_vec, readout, idx, d) for d in doses]
        key = f"{typ}_{side}"
        own = [c["rates"].get(key, 0.0) for c in curve]
        mono = all(own[i] < own[i + 1] + 1e-6 for i in range(len(own) - 1)) and own[0] > 0
        turn_dir = np.sign(np.mean([c["turn"] for c in curve]) - base["turn"]) if typ in ("DNa02", "DNp20") else 0
        if typ in ("DNa02", "DNp20"):
            sign_ok = bool(turn_dir == expect_sign[typ])
            chan = "turn"
            delta = float(np.mean([c["turn"] for c in curve]) - base["turn"])
        elif typ == "DNp09":
            sign_ok = bool(np.mean([c["forward"] for c in curve]) - base["forward"] > 0)
            chan = "forward"
            delta = float(np.mean([c["forward"] for c in curve]) - base["forward"])
        elif typ == "MDN":
            sign_ok = bool(np.mean([c["forward"] for c in curve]) - base["forward"] < 0)
            chan = "forward"
            delta = float(np.mean([c["forward"] for c in curve]) - base["forward"])
        else:  # MN9 / DNpe017
            sign_ok = bool(np.mean([c["attack"] for c in curve]) - base["attack"] > 0)
            chan = "attack"
            delta = float(np.mean([c["attack"] for c in curve]) - base["attack"])
        out.append({"type": typ, "side": side, "channel": chan, "own_rate_curve": own,
                    "own_rate_base": base["rates"].get(key, 0.0),
                    "delta_channel": round(delta, 3), "baseline_turn": round(base["turn"], 3),
                    "baseline_forward": round(base["forward"], 3),
                    "monotonic": bool(mono), "sign_ok": bool(sign_ok),
                    "pass": bool(mono and sign_ok)})
    return out


def part_b(brain, resp, gain_vec, readout, groups, dose=40.0):
    base = measure(brain, resp, gain_vec, readout)
    keys = sorted(base["rates"].keys())
    rows = []
    for g in STIM_GROUPS:
        idx = groups[g]
        if idx.size == 0:
            continue
        sub = idx if idx.size <= 400 else idx[np.random.default_rng(0).choice(idx.size, 400, replace=False)]
        r = measure(brain, resp, gain_vec, readout, sub, dose)
        d_turn = r["turn"] - base["turn"]
        d_fwd = r["forward"] - base["forward"]
        d_att = r["attack"] - base["attack"]
        d_fire = sum(abs(r["rates"][k] - base["rates"][k]) for k in keys)
        rows.append({"group": g, "n_total": int(idx.size), "n_stim": int(len(sub)),
                     "d_turn": round(d_turn, 3), "d_forward": round(d_fwd, 3),
                     "d_attack": round(d_att, 3), "d_readout_l1": round(d_fire, 2),
                     "spikes": r["spikes"]})
    return base, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tics", type=int, default=8)
    a = p.parse_args()

    z = np.load(GRAPH, allow_pickle=False)
    superclass = z["superclass"]
    manifest = load_manifest(MANIFEST)
    brain, resp, gain_vec = make_brain()
    readout = Readout(manifest, None, brain.n)
    groups = superclass_indices(superclass, STIM_GROUPS)

    print("A. 剂量—反应（单细胞类型）", flush=True)
    A = part_a(brain, resp, gain_vec, readout, manifest["readouts"])
    for r in A:
        print(f"  {r['type']}_{r['side']}: own={['%.2f' % v for v in r['own_rate_curve']]} "
              f"{r['channel']} Δ={r['delta_channel']:+.3f} mono={r['monotonic']} "
              f"sign={r['sign_ok']} -> {'PASS' if r['pass'] else 'FAIL'}", flush=True)

    print("B. 超类扫描（注入 40，400 个细胞）", flush=True)
    base, B = part_b(brain, resp, gain_vec, readout, groups)
    print(f"  基线 turn={base['turn']:+.3f} forward={base['forward']:.3f} "
          f"attack={base['attack']:.2f} spikes={base['spikes']}", flush=True)
    for r in B:
        print(f"  {r['group']:>20s} n={r['n_total']:6d}: Δturn={r['d_turn']:+.3f} "
              f"Δfwd={r['d_forward']:+.3f} Δatt={r['d_attack']:+.2f} "
              f"|Δrate|={r['d_readout_l1']:.1f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"dose_response": A, "superclass_sweep": B,
               "baseline": {k: v for k, v in base.items() if k != "rates"},
               "baseline_rates": base["rates"],
               "currents": {"part_a": [15, 30, 60], "part_b": 40.0},
               "protocol": {"neural_ms_per_tic": 100.0, "warmup_tics": 5, "measure_tics": a.tics,
                            "input": "uniform gray response=0.5, no game"}}
    (OUT / "readout_validation.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# 输出层验证（读出权重是否有效）", "",
             "固定输入：均匀灰，不接游戏；神经时间 100 ms/tic。", "",
             f"基线：turn={base['turn']:+.3f}，forward={base['forward']:.3f}，attack={base['attack']:.2f}，"
             f"spikes/tic={base['spikes']}", "",
             "## A. 单类细胞注入（15/30/60）", "",
             "| 细胞 | 自身放电率（低→高） | 目标通道 | Δ通道 | 单调 | 方向 | 判定 |",
             "|---|---|---|---|---|---|---|"]
    for r in A:
        lines.append(f"| {r['type']}_{r['side']} | {' / '.join('%.2f' % v for v in r['own_rate_curve'])} "
                     f"| {r['channel']} | {r['delta_channel']:+.3f} | "
                     f"{'是' if r['monotonic'] else '否'} | {'对' if r['sign_ok'] else '错'} | "
                     f"{'PASS' if r['pass'] else 'FAIL'} |")
    lines += ["", "## B. 解剖分组扫描（注入 40）", "",
              "| 分组 | 细胞数 | Δturn | Δforward | Δattack | 读出率绝对变化和 |",
              "|---|---|---|---|---|---|"]
    for r in B:
        lines.append(f"| {r['group']} | {r['n_total']} | {r['d_turn']:+.3f} | {r['d_forward']:+.3f} "
                     f"| {r['d_attack']:+.2f} | {r['d_readout_l1']:.1f} |")
    (OUT / "readout_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved:", OUT / "readout_validation.md", flush=True)


if __name__ == "__main__":
    main()
