"""Live fly-brain viewer: pick a scene, watch the brain and the decoded action.

    D:\\fly\\doomfly\\.venv-neural\\Scripts\\python.exe -B brain_live.py

Named mode uses one of the two declared upstream mappings (biological or BCI),
resolved by body ID. The visualized continuous state is not a spike count.

Two drive modes, toggle with the button at the bottom:
  trained  explicit historical learned-readout comparison only
  named    default; no trained readout loaded
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import named
import viz
from named_runtime import NamedRuntime
from viz import Brain, SCENES, draw_actions, draw_brain, draw_pano, draw_trace, draw_view, new_figure
from arena import Arena, Layout, sweep

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(r"D:\doom\code\rounds\2026-12-06-doom-vision-r14\actual_doom_train\readout.npz")
SCALE = HERE / "data" / "named_scale.npz"
GOAL_X = 384.


class Viewer:
    def __init__(self, scene_index=0, drive="named", mode='biological'):
        self.brain = Brain(mode=mode)
        self.runtime=NamedRuntime(self.brain.net,mode)
        self.weight = np.load(WEIGHTS)["weight"] if drive=='trained' else None
        self.scale={k: self.runtime.decoder.cal['turn_scale' if k in ('left','right') else 'attack_threshold' if k=='attack' else 'move_scale'] for k in self.runtime.indices}
        self.drive = drive
        self.fig, self.axes = new_figure(bottom=0.13)
        self.arena = None
        self.scene = None
        self.state = None
        self.t = 0
        self.spin = 0.0
        self.trace = []
        self.buttons = {}
        self._make_buttons()
        self.timer = self.fig.canvas.new_timer(interval=120)
        self.timer.add_callback(self.step)
        self.load(scene_index)
        self.timer.start()

    # ------------------------------------------------------------------ scenes
    def _make_buttons(self):
        from matplotlib.widgets import Button
        n = len(SCENES)
        for i, scene in enumerate(SCENES):
            w = 0.97 / n
            ax = self.fig.add_axes([0.015 + i * w, 0.035, w - 0.005, 0.055])
            b = Button(ax, f"{i + 1} {scene.label}", color="#151a20", hovercolor="#1f2833")
            b.label.set_color(viz.FG)
            b.label.set_fontsize(8)
            b.on_clicked(lambda _event, k=i: self.load(k))
            self.buttons[scene.key] = b
        ax = self.fig.add_axes([0.015, 0.005, 0.11, 0.028])
        b = Button(ax, "重开本场景", color="#151a20", hovercolor="#1f2833")
        b.label.set_color(viz.FG)
        b.label.set_fontsize(8)
        b.on_clicked(lambda _event: self.load(self.index))
        ax2 = self.fig.add_axes([0.13, 0.005, 0.075, 0.028])
        b2 = Button(ax2, "暂停/继续", color="#151a20", hovercolor="#1f2833")
        b2.label.set_color(viz.FG)
        b2.label.set_fontsize(8)
        b2.on_clicked(self._toggle)
        ax3 = self.fig.add_axes([0.21, 0.005, 0.115, 0.028])
        self.drive_btn = Button(ax3, f"驱动：{self._drive_label()}", color="#1d2630", hovercolor="#26333f")
        self.drive_btn.label.set_color(viz.ACCENT)
        self.drive_btn.label.set_fontsize(8)
        self.drive_btn.on_clicked(self._toggle_drive)
        self.fig.canvas.mpl_connect("key_press_event", self._key)

    def _drive_label(self):
        return "历史训练读出" if self.drive == "trained" else self.runtime.mode

    def _toggle_drive(self, _event=None):
        self.drive = "named" if self.drive == "trained" else "trained"
        self.weight=np.load(WEIGHTS)['weight'] if self.drive=='trained' else None
        self.runtime.reset()
        self.drive_btn.label.set_text(f"驱动：{self._drive_label()}")
        self.fig.canvas.draw_idle()

    def _toggle(self, _event=None):
        self.paused = not getattr(self, "paused", False)

    def _key(self, event):
        if event.key and event.key.isdigit():
            k = int(event.key) - 1
            if 0 <= k < len(SCENES):
                self.load(k)
        elif event.key == " ":
            self._toggle()
        elif event.key in ("d", "D"):
            self._toggle_drive()

    def load(self, index):
        self.index = index % len(SCENES)
        scene = SCENES[self.index]
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        work = HERE / "work_live" / scene.key
        work.mkdir(parents=True, exist_ok=True)
        self.axes["note"].clear()
        self.axes["note"].axis("off")
        self.axes["note"].text(0.0, 0.55, "装载中…", color=viz.ACCENT, fontsize=12)
        self.fig.canvas.draw_idle()
        self.arena = Arena(Layout(**scene.layout_kwargs), work / "maps",enable_attack=True)
        if scene.pre_forward > 0 and scene.layout_kwargs.get("target", True):
            remaining = scene.pre_forward
            for _ in range(12):
                if remaining <= 4:
                    break
                moved = self.arena.forward_to(min(60., remaining))
                remaining -= moved
                if moved < 1:
                    break
        self.scene = scene
        self.runtime.reset();self.state=self.runtime.state
        self.t = 0
        self.trace = []
        self.paused = False
        self.step()

    # ------------------------------------------------------------------- frame
    def step(self, _event=None):
        if self.arena is None or getattr(self, "paused", False):
            return
        brain = self.brain
        rgb, stats = sweep(self.arena, brain.net.directions)
        cmd=self.runtime.step(rgb,stats['visible_mask'],blank=self.scene.blank)
        self.state=self.runtime.state;raw=cmd['raw']
        norm = named.normalise(raw, self.scale)
        if self.drive=='trained':
            trained=self.state[brain.net.outputs].T@self.weight
            turn=float(np.clip(trained[0,0],-1,1));forward=float(np.clip(trained[0,1],0,1));attack=False
        else:
            turn,forward,attack=cmd['turn'],cmd['move'],cmd['attack']
        pose = self.arena.pose()
        target = self.scene.layout_kwargs.get("target", True)
        distance = float(np.hypot(GOAL_X - pose[0], self.scene.layout_kwargs.get("goal_y", 0) - pose[1])) if target else float("nan")
        self.t += 1
        self.spin += 0.12
        self.trace.append(dict(t=self.t, norm=norm, distance=distance,
                               ref_forward=forward, ref_turn=turn))
        if len(self.trace) > 120:
            self.trace.pop(0)

        draw_view(self.axes["view"], self.arena.frame())
        draw_pano(self.axes["pano"], rgb, brain.net.directions)
        draw_brain(self.axes["brain"], brain, self.state, yaw=self.spin, norm=norm)
        draw_trace(self.axes["trace"], self.trace)
        draw_actions(self.axes["out"], norm, raw, distance,
                     np.isfinite(distance) and distance < 75,
                     note=f"步 {self.t} · 覆盖 {stats['covered']}/1771 柱 · 驱动={self._drive_label()}",
                     scale=self.scale,slots=brain.slot_specs)
        note = self.axes["note"]
        note.clear()
        note.axis("off")
        note.set_facecolor(viz.BG)
        note.text(0.0, 0.92, "场景", color=viz.DIM, fontsize=9)
        note.text(0.0, 0.70, self.scene.label, color=viz.FG, fontsize=13)
        note.text(0.0, 0.42, "1771 眼柱 → 连接组 → 具名神经元", color=viz.DIM, fontsize=8)
        note.text(0.0, 0.27, f"x={pose[0]:.0f} y={pose[1]:.0f} yaw={pose[2]:.0f}",
                  color=viz.DIM, fontsize=8)
        note.text(0.0, 0.14, f"实际请求 移动={forward:+.2f} 左转={turn:+.2f} 开火={int(attack)}",
                  color="#7a828d", fontsize=7)
        if self.scene.blank:
            note.text(0.0, 0.03, "外部驱动已置零（对照）", color="#d64545", fontsize=8)
        self.fig.canvas.draw_idle()
        self.arena.act(np.array([turn,forward,float(attack)]))


def main(args):
    viewer = Viewer(0, drive=args.drive,mode=args.mode)
    if args.save:
        import matplotlib
        matplotlib.use("Agg")  # headless check path
        for _ in range(args.save):
            viewer.step()
        viewer.fig.savefig(HERE / "live_smoke.png", dpi=100, facecolor=viz.BG)
        print("saved live_smoke.png")
        return
    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", type=int, default=0, help="render N steps headless instead of opening a window")
    p.add_argument("--drive", default="named", choices=["trained", "named"])
    p.add_argument('--mode',choices=('biological','bci'),default='biological')
    main(p.parse_args())
