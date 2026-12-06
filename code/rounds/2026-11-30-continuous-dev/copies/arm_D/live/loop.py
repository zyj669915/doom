"""实时闭环：ViZDoom → 输入层 → 冻结脑 → 输出层 → 按键。

运行：
  python -m live.loop --scenario defend_the_center --ticks 300
  python -m live.loop --no-view --ticks 120      # 只跑不显示

时间标定：`--neural-ms` 决定每个游戏 tic 对应的神经时间。
默认 100 ms（约 2.5 fps，肉眼可看）；忠实于上游标定用 285.7（约 0.9 fps）。
两者差别写在 docs/LIVE_LOOP.md 里，做对照实验时用哪个必须记录。
"""
from __future__ import annotations

import argparse
import csv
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
                      load_manifest, superclass_indices)
from .retina import Retina  # noqa: E402
from .vnc_cpg import VncCpg, build_vnc_subgraph  # noqa: E402

NEURAL_MS_PER_TIC = 10000 / 35.0
DISPLAY_GROUPS = ("ol_sensory", "ol_intrinsic", "visual_projection", "cb_intrinsic",
                  "descending_neuron", "vnc_motor", "ascending_neuron", "vnc_intrinsic")

# 路线 a：forward/attack 的注入目标（真实神经元 index，来自 manifest）。
# DNpe017_R=142493（descending_neuron，视觉传导后进入活跃集，注入可线性调制放电率）。
# 注意：MN9(cb_motor) 不在活跃集内，注入电流无效（见 propagation_diagnosis.md），故 attack
# 也改用 DNpe017 高频放电触发——与上游 doomfly 作者 Wormuth 的选择一致。
FWD_INJECT_INDEX = 142493
ATTACK_INJECT_INDICES = (142493,)

# 前进 CPG：前进命令下行神经元（idx=3625，449 条纯兴奋边直连 VNC 运动层）。
CPG_SEED_INDEX = 3625
CPG_TAU = 20.0
CPG_BIAS = -4.0
CPG_EXCITE_GAIN = 2.0
CPG_INH_GAIN = 3.0


def build(scenario="defend_the_center", mode="lattice", injected=False, cpg=False):
    brain = StimBrain(GRAPH)
    retina = Retina(brain.uv, mode=mode)
    manifest = load_manifest(MANIFEST)
    if cpg:
        graph = np.load(GRAPH, allow_pickle=False)
        nodes, W = build_vnc_subgraph(graph, CPG_SEED_INDEX, brain.superclass)
        cpg_net = VncCpg(W, tau=CPG_TAU, bias=CPG_BIAS,
                         excite_gain=CPG_EXCITE_GAIN, inh_gain=CPG_INH_GAIN)
        readout = CpgReadout(manifest, counts_by_type=None, n_neurons=brain.n,
                             cpg=cpg_net, attack_indices=ATTACK_INJECT_INDICES,
                             attack_rate_thresh=200.0)
    elif injected:
        readout = InjectedReadout(manifest, counts_by_type=None, n_neurons=brain.n,
                                  fwd_index=FWD_INJECT_INDEX,
                                  attack_indices=ATTACK_INJECT_INDICES,
                                  attack_rate_thresh=200.0)
    else:
        readout = MeasuredReadout(manifest, counts_by_type=None, n_neurons=brain.n)
    groups = superclass_indices(brain.superclass, DISPLAY_GROUPS)
    return brain, retina, readout, groups


def run(scenario="defend_the_center", ticks=200, view=True, log_path=None, mode="lattice",
        snapshot=None, retina_gain=20.0, neural_ms=100.0, injected=False, cpg=False):
    brain, retina, readout, groups = build(scenario, mode, injected=injected, cpg=cpg)
    game = Game(scenario=scenario)
    viewer = None
    if view:
        from .brain_map import BrainMap
        from .view import Viewer
        bm = BrainMap(brain.ids)
        viewer = Viewer([(k, v) for k, v in groups.items()], retina, bm)

    rows = []
    t0 = time.perf_counter()
    last = t0
    fps = 0.0
    tick = 0
    try:
        while tick < ticks:
            if game.game.is_episode_finished():
                game.new_episode()
                retina.reset()
            rgb = game.pixels()
            resp = retina.step(rgb)
            # 路线 a：注入电流桥接 forward/attack 断裂的上游通路。
            # 语义（诚实边界，见 readout.InjectedReadout 文档）：
            #   - 前进：注入电流由画面亮度调制（亮→前进），宏观保留"视觉→前进"因果。
            #   - 攻击：站桩防守场景，用"持续高频注入"驱动 DNpe017 高频放电触发开火。
            #     这不是"检测到敌人才开火"（那会读 observation 破坏像素边界），
            #     而是"给定注入桥接假设下，攻击通道能否被稳定驱动"的接口验证。
            if injected:
                lum = float(np.mean(resp))
                # 前进注入：亮度调制（DNpe017 在 24pA 即 107Hz，线性区良好）
                fwd_cur = 30.0 * lum if lum > 0.05 else 0.0
                # 攻击注入：高电流档 → 高频放电 → 超过 attack_rate_thresh 触发开火
                # 仅在画面足够亮时开火（避免黑屏也疯狂开枪）
                att_cur = 160.0 if lum > 0.2 else 0.0
                idx, cur = readout.set_injection(fwd_cur, att_cur)
                brain.clear_stim()
                if idx:
                    brain.add_stim(idx, cur)
            # CPG 前进：前进命令神经元被亮度门控，经真实 VNC 环算前进读出。
            # 前进意图 = 画面亮度（宏观保留"视觉→前进"因果，但视觉→命令神经元
            # 这一跳仍断裂，由外部意图桥接，见 vnc_cpg_verification.md）。
            # attack 复用注入方案（DNpe017 高频放电触发，见注入语义注释）。
            if cpg:
                lum = float(np.mean(resp))
                intent = float(np.clip(lum, 0.0, 1.0))
                readout.set_intent(intent)
                att_cur = 160.0 if lum > 0.2 else 0.0
                idx, cur = readout.set_attack_injection(att_cur)
                brain.clear_stim()
                if idx:
                    brain.add_stim(idx, cur)
            counts, _ = brain.step(resp, neural_ms, retina_gain=retina_gain,
                                   retina_gain_vec=retina_gain * retina.rgain)
            action = readout.decode(counts, neural_ms / 1000.0)
            obs = game.observation()
            game.act(action)
            tick += 1
            now = time.perf_counter()
            fps = 0.7 * fps + 0.3 * (1.0 / max(now - last, 1e-6))
            last = now
            if log_path:
                row = {"tick": tick, "turn": round(action["turn"], 4),
                       "forward": round(action["forward"], 4), "attack": int(action["attack"]),
                       "spikes": int(counts.sum()), "health": obs["health"], "kills": obs["kills"]}
                if injected:
                    row["injected_fwd"] = int(action.get("injected", {}).get("forward", False))
                    row["injected_att"] = int(action.get("injected", {}).get("attack", False))
                if cpg and "cpg_forward_rate" in action:
                    row["cpg_fwd_rate"] = action["cpg_forward_rate"]
                rows.append(row)
            if viewer is not None:
                viewer.update(rgb, resp, counts, action, action["rates"], obs, fps, tick,
                              neural_ms=neural_ms, injected=action.get("injected"))
            if tick % 25 == 0:
                tag = "[cpg]" if cpg else ("[inj]" if injected else "")
                print(f"[{tick}/{ticks}]{tag} fps={fps:.2f} spikes={int(counts.sum())} "
                      f"turn={action['turn']:+.2f} fwd={action['forward']:.1f} "
                      f"attack={action['attack']} kills={obs['kills']}", flush=True)
    finally:
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        if snapshot:
            Path(snapshot).parent.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            Image.fromarray(rgb).save(snapshot)
        game.close()
        if viewer is not None:
            viewer.close()
    print(f"done: {tick} tics, {time.perf_counter() - t0:.1f}s wall")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="defend_the_center")
    p.add_argument("--ticks", type=int, default=200)
    p.add_argument("--no-view", action="store_true")
    p.add_argument("--log", default=None)
    p.add_argument("--snapshot", default=None)
    p.add_argument("--mode", default="lattice", choices=["lattice", "cluster", "grid", "cells"])
    p.add_argument("--neural-ms", type=float, default=NEURAL_MS_PER_TIC,
                   help="每个游戏 tic 对应的神经时间；演示可用 100 提高帧率")
    p.add_argument("--injected", action="store_true",
                   help="路线 a：forward/attack 用注入电流驱动（面板标注非生理）")
    p.add_argument("--cpg", action="store_true",
                   help="前进 CPG：forward 用真实 VNC 环 firing-rate 门控（见 vnc_cpg.py）")
    a = p.parse_args(argv)
    run(a.scenario, a.ticks, not a.no_view, a.log, a.mode, a.snapshot, neural_ms=a.neural_ms,
        injected=a.injected, cpg=a.cpg)


if __name__ == "__main__":
    main()
