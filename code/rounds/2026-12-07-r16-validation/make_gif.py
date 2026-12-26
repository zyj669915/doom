"""生成本轮实测 GIF：T10 闭环轨迹 + 每步真实命令 + 元数据标注。

规范要求新 GIF 必须带 run_id、模式、条件、step、原始活动、真实动作与位姿，
并与“示意 / 历史结果”区分。本图读 out/T10_trace.csv + out/T10_summary.json，
把 20 步闭环逐帧动画化，标题嵌入 run_id 与模式，标注为“本轮实测”。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16  # noqa: E402

OUT = r16.OUT
FIG = r16.FIG


def main():
    with (OUT / "T10_trace.csv").open(encoding="utf-8-sig") as fh:
        trace = list(csv.DictReader(fh))
    summ = json.loads((OUT / "T10_summary.json").read_text(encoding="utf-8"))
    run_id = json.loads((OUT / "T10.json").read_text(encoding="utf-8"))["run_id"]

    xs = [float(r["x"]) for r in trace]
    ys = [float(r["y"]) for r in trace]
    yaws = [float(r["yaw"]) for r in trace]
    turns = [float(r["turn"]) for r in trace]
    moves = [float(r["move"]) for r in trace]

    frames = []
    for t in range(len(trace)):
        fig = plt.figure(figsize=(9.6, 4.2), facecolor="#0b1218")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
        ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1])
        for ax in (ax0, ax1):
            ax.set_facecolor("#0f1a22")
            ax.tick_params(colors="#cfd8e3", labelsize=7)
            for s in ax.spines.values():
                s.set_color("#2a3b47")

        ax0.plot(xs[:t + 1], ys[:t + 1], "o-", color="#2ef07a", ms=4)
        ax0.plot(xs[t], ys[t], "o", color="#ffd166", ms=8)
        ax0.set_xlim(46, 50); ax0.set_ylim(-1.5, 1.5)
        ax0.set_title(f"closed-loop trajectory step {t}/19  yaw={yaws[t]:.2f} deg",
                      color="#e8f0f6", fontsize=8)
        ax0.set_xlabel("X", color="#cfd8e3", fontsize=7)
        ax0.set_ylabel("Y", color="#cfd8e3", fontsize=7)

        ax1.bar(["turn", "move"], [turns[t], moves[t]], color=["#5aa9e6", "#2ef07a"])
        ax1.axhline(0.1, color="#ffd166", ls="--", lw=0.8, label="engine deadzone ~0.1")
        ax1.axhline(-0.1, color="#ffd166", ls="--", lw=0.8)
        ax1.set_ylim(-1, 1)
        ax1.set_title("per-step command (all below deadzone)", color="#e8f0f6", fontsize=8)
        ax1.legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=6)

        fig.suptitle(f"R16 measured | T10 closed-loop | named-only | run_id={run_id} | "
                     f"cmd_norm range [{min(abs(x) for x in turns):.2f},{max(abs(x) for x in turns):.2f}]",
                     color="#cfd8e3", fontsize=8, y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(Image.fromarray(buf))
        plt.close(fig)

    gif_path = FIG / "R16_实测_T10_闭环_named-only.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=380, loop=0, optimize=False)
    print(json.dumps(dict(gif=str(gif_path), frames=len(frames), run_id=run_id,
                          mode="named-only", condition="closed-loop",
                          note="本轮实测：命令非零但低于引擎死区，位姿不变"), ensure_ascii=False))


if __name__ == "__main__":
    main()
