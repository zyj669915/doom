"""录一段动态画面：把整条链路按真实节奏存成 GIF，用来核对"转视角时输入与脑活动是否跟着变"。

输出：
  live_demo.gif        —— 面板逐 tic 的画面（缩放后，按真实节奏播放）
  live_demo_ticks.csv  —— 每个 tic 的 turn / forward / attack / 视网膜均值 / 尖峰数
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.brain_map import BrainMap  # noqa: E402
from live.loop import build  # noqa: E402
from live.view import Viewer  # noqa: E402
from doom.game import Game  # noqa: E402

OUT = Path(r"D:\doom\00_archive\2026-11-24")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticks", type=int, default=60)
    p.add_argument("--neural-ms", type=float, default=100.0)
    p.add_argument("--gain", type=float, default=20.0)
    p.add_argument("--scenario", default="defend_the_center")
    p.add_argument("--size", type=int, default=960)
    p.add_argument("--gif", default=str(OUT / "live_demo.gif"))
    a = p.parse_args()

    brain, retina, readout, groups = build()
    bm = BrainMap(brain.ids)
    viewer = Viewer.__new__(Viewer)
    viewer.groups = [(k, np.asarray(v)) for k, v in groups.items()]
    viewer.retina = retina
    viewer.brain_map = bm
    viewer.uv = np.asarray(brain.uv)
    viewer.spark = np.zeros(220, np.float32)
    viewer.photo = None

    game = Game(scenario=a.scenario)
    frames, rows = [], []
    t0 = time.perf_counter()
    for tick in range(a.ticks):
        if game.game.is_episode_finished():
            game.new_episode()
            retina.reset()
        rgb = game.pixels()
        resp = retina.step(rgb)
        counts, _ = brain.step(resp, a.neural_ms, retina_gain=a.gain, retina_gain_vec=retina.rgain)
        action = readout.decode(counts, a.neural_ms / 1000.0)
        obs = game.observation()
        game.act(action)
        fps = (tick + 1) / max(time.perf_counter() - t0, 1e-6)
        img = viewer.render(rgb, resp, counts, action, action["rates"], obs, fps, tick, a.neural_ms)
        img = img.resize((a.size, int(img.height * a.size / img.width)))
        frames.append(img)
        rows.append({"tick": tick, "turn": round(action["turn"], 3),
                     "forward": round(action["forward"], 2), "attack": int(action["attack"]),
                     "retina_mean": round(float(resp.mean()), 4),
                     "retina_std": round(float(resp.std()), 4),
                     "spikes": int(counts.sum()), "health": obs.get("health"),
                     "kills": obs.get("kills")})
    game.close()

    gif = Path(a.gif)
    gif.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, a.ticks // 40)
    frames[::step][0].save(gif, save_all=True, append_images=frames[::step][1:],
                           duration=int(a.neural_ms * step), loop=0, optimize=True)
    with open(gif.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 再存一张 4 帧拼图，方便静态看"转视角时输入与脑活动怎么变"
    from PIL import Image, ImageDraw
    picks = [0, a.ticks // 3, 2 * a.ticks // 3, a.ticks - 1]
    strip = Image.new("RGB", (frames[0].width, frames[0].height * 4 + 24), (11, 13, 16))
    d = ImageDraw.Draw(strip)
    for i, idx in enumerate(picks):
        strip.paste(frames[idx], (0, i * frames[0].height + 6 * i))
        d.text((8, i * frames[0].height + 6 * i + 2), f"tick {idx}", fill=(200, 210, 220))
    strip.save(gif.with_name(gif.stem + "_strip.png"))
    print(f"saved {gif} ({a.ticks} tics, {step}-frame stride)")


if __name__ == "__main__":
    main()
