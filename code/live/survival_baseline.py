"""闭环存活基线：接口判据第 3 条（闭环可存活）。

跑三臂对照，统计每臂在 defend_the_center 场景下的存活时长（ticks）与击杀数：
  1. zero_action   —— 零动作基线（什么都不做）
  2. random_action —— 随机动作基线（随机 turn + 随机 attack）
  3. injected      —— 注入接口（turn 真读出 + forward/attack 注入驱动）

判据：injected 的存活时长需显著高于零动作/随机动作基线，才能判定"接口可存活"。

运行：
  python -m live.survival_baseline --arms zero,random,injected --episodes 3 --max-ticks 300
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BRAIN_ROOT = Path(r"D:\fly\doomfly")
GRAPH = BRAIN_ROOT / "outputs" / "doom" / "malecns_v1" / "graph.npz"
MANIFEST = BRAIN_ROOT / "outputs" / "doom" / "malecns_v1" / "manifest.json"

sys.path.insert(0, str(BRAIN_ROOT))

from doom.game import Game  # noqa: E402

from .brain import StimBrain  # noqa: E402
from .readout import (CpgReadout, InjectedReadout, MeasuredReadout,  # noqa: E402
                      load_manifest)
from .retina import Retina  # noqa: E402
from .vnc_cpg import VncCpg, build_vnc_subgraph  # noqa: E402

FWD_INJECT_INDEX = 142493
ATTACK_INJECT_INDICES = (142493,)
CPG_SEED_INDEX = 3625


def run_episode(arm, max_ticks=300, neural_ms=100.0, seed=0, scenario="defend_the_center"):
    """跑单个 episode，返回 (存活ticks, kills, 总spikes)。"""
    rng = np.random.default_rng(seed)
    brain = StimBrain(GRAPH)
    retina = Retina(brain.uv, mode="lattice")
    manifest = load_manifest(MANIFEST)
    if arm == "injected":
        readout = InjectedReadout(manifest, None, brain.n,
                                  fwd_index=FWD_INJECT_INDEX,
                                  attack_indices=ATTACK_INJECT_INDICES,
                                  attack_rate_thresh=200.0)
    elif arm == "cpg":
        graph = np.load(GRAPH, allow_pickle=False)
        nodes, W = build_vnc_subgraph(graph, CPG_SEED_INDEX, brain.superclass)
        cpg_net = VncCpg(W, tau=20.0, bias=-4.0, excite_gain=2.0, inh_gain=3.0)
        readout = CpgReadout(manifest, None, brain.n, cpg=cpg_net,
                             attack_indices=ATTACK_INJECT_INDICES,
                             attack_rate_thresh=200.0)
    else:
        readout = MeasuredReadout(manifest, None, brain.n)
    game = Game(scenario=scenario)
    game.game.set_window_visible(False)

    survive_ticks = 0
    kills = 0
    total_spikes = 0
    tick = 0
    while tick < max_ticks:
        if game.game.is_episode_finished():
            break
        rgb = game.pixels()
        resp = retina.step(rgb)

        if arm == "zero":
            brain.step(resp, neural_ms, retina_gain=20.0, retina_gain_vec=retina.rgain)
            action = {"turn": 0.0, "forward": 0.0, "attack": False}
        elif arm == "random":
            counts, _ = brain.step(resp, neural_ms, retina_gain=20.0, retina_gain_vec=retina.rgain)
            total_spikes += int(counts.sum())
            action = {"turn": float(rng.uniform(-6, 6)),
                      "forward": float(rng.uniform(0, 20)),
                      "attack": bool(rng.random() < 0.3)}
        elif arm == "injected":
            lum = float(np.mean(resp))
            fwd_cur = 30.0 * lum if lum > 0.05 else 0.0
            att_cur = 160.0 if lum > 0.2 else 0.0
            idx, cur = readout.set_injection(fwd_cur, att_cur)
            brain.clear_stim()
            if idx:
                brain.add_stim(idx, cur)
            counts, _ = brain.step(resp, neural_ms, retina_gain=20.0, retina_gain_vec=retina.rgain)
            total_spikes += int(counts.sum())
            action = readout.decode(counts, neural_ms / 1000.0)
        elif arm == "cpg":
            lum = float(np.mean(resp))
            intent = float(np.clip(lum, 0.0, 1.0))
            readout.set_intent(intent)
            att_cur = 160.0 if lum > 0.2 else 0.0
            idx, cur = readout.set_attack_injection(att_cur)
            brain.clear_stim()
            if idx:
                brain.add_stim(idx, cur)
            counts, _ = brain.step(resp, neural_ms, retina_gain=20.0, retina_gain_vec=retina.rgain)
            total_spikes += int(counts.sum())
            action = readout.decode(counts, neural_ms / 1000.0)
        else:
            raise ValueError(f"未知臂: {arm}")

        obs = game.observation()
        game.act(action)
        survive_ticks += 1
        tick += 1
        kills = max(kills, obs["kills"])

    game.close()
    return survive_ticks, kills, total_spikes


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="zero,random,injected")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-ticks", type=int, default=300)
    p.add_argument("--neural-ms", type=float, default=100.0)
    p.add_argument("--scenario", default="defend_the_center",
                   choices=["defend_the_center", "combat_survival"])
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    arms = a.arms.split(",")
    results = {arm: [] for arm in arms}
    for arm in arms:
        print(f"=== 臂 {arm} (scenario={a.scenario}) ===", flush=True)
        for ep in range(a.episodes):
            seed = 1000 + arms.index(arm) * 100 + ep
            t0 = time.perf_counter()
            surv, kills, spikes = run_episode(arm, a.max_ticks, a.neural_ms, seed, a.scenario)
            dt = time.perf_counter() - t0
            results[arm].append({"episode": ep, "survive_ticks": surv, "kills": kills,
                                 "spikes": spikes, "wall_s": round(dt, 1)})
            print(f"  ep{ep}: 存活={surv}/{a.max_ticks} tic  kills={kills}  "
                  f"spikes={spikes}  用时{dt:.0f}s", flush=True)

    # 汇总
    print("\n=== 汇总 ===")
    summary = {}
    for arm in arms:
        surv = [r["survive_ticks"] for r in results[arm]]
        kills = [r["kills"] for r in results[arm]]
        mean_surv = float(np.mean(surv))
        mean_kills = float(np.mean(kills))
        summary[arm] = {"mean_survive_ticks": round(mean_surv, 1),
                        "mean_kills": round(mean_kills, 2),
                        "survive_list": surv, "kills_list": kills}
        print(f"  {arm:<14s} 平均存活={mean_surv:6.1f} tic  平均击杀={mean_kills:5.2f}  "
              f"存活={surv}")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"arms": arms, "max_ticks": a.max_ticks,
                                   "neural_ms": a.neural_ms, "scenario": a.scenario,
                                   "results": results, "summary": summary},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
