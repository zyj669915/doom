"""离屏渲染：不开 Tk 也能出一张"实时窗口"长什么样。

用途：把 live 链路的画面存成 PNG 作为凭据，也方便我在没有屏幕的环境里核对布局。
"""
from __future__ import annotations

import argparse
import sys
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
    p.add_argument("--ticks", type=int, default=8)
    p.add_argument("--neural-ms", type=float, default=100.0)
    p.add_argument("--out", default=str(OUT / "live_preview.png"))
    a = p.parse_args()

    brain, retina, readout, groups = build()
    bm = BrainMap(brain.ids)
    viewer = Viewer.__new__(Viewer)          # 只借用渲染，不建 Tk 窗口
    viewer.groups = [(k, np.asarray(v)) for k, v in groups.items()]
    viewer.retina = retina
    viewer.brain_map = bm
    viewer.uv = np.asarray(brain.uv)
    viewer.spark = np.zeros(220, np.float32)
    viewer.photo = None

    game = Game(scenario="defend_the_center")
    img = None
    for tick in range(a.ticks):
        rgb = game.pixels()
        resp = retina.step(rgb)
        counts, _ = brain.step(resp, a.neural_ms, retina_gain=20.0, retina_gain_vec=retina.rgain)
        action = readout.decode(counts, a.neural_ms / 1000.0)
        obs = game.observation()
        game.act(action)
        img = viewer.render(rgb, resp, counts, action, action["rates"], obs, 2.5, tick,
                            a.neural_ms)
        print(f"tick {tick}: turn={action['turn']:+.2f} fwd={action['forward']:.2f} "
              f"attack={action['attack']} spikes={int(counts.sum())}", flush=True)
    game.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
