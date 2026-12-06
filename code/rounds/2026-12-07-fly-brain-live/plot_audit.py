"""Draw the wiring-audit figure used in the hand-off pack."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BG, FG, ACCENT, DIM = "#0b0d10", "#e8e2d6", "#f0b429", "#4a4f57"


def main():
    d = json.loads((HERE / "data" / "wiring_audit.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=BG)

    ax = axes[0]
    ax.set_facecolor(BG)
    hops = [c["hop"] for c in d["reach"]["curve"]]
    dn = [c["target_hit"] for c in d["reach"]["curve"]]
    alln = [c["frac"] for c in d["reach"]["curve"]]
    ax.plot(hops, alln, color=ACCENT, lw=2, marker="o", ms=3, label="全脑神经元可达比例")
    ax.plot(hops, dn, color="#5aa9e6", lw=2, marker="s", ms=3, label="下行神经元可达比例")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("从复眼出发的跳数", color=FG, fontsize=9)
    ax.set_title("视觉信号能否到达运动层（图连通性）", color=FG, fontsize=11)
    ax.tick_params(colors=DIM, labelsize=8)
    leg = ax.legend(fontsize=8, facecolor="#151a20", edgecolor="#2a3037")
    for t in leg.get_texts():
        t.set_color(FG)
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    ax.grid(color="#1b2026", lw=0.6)

    ax = axes[1]
    ax.set_facecolor(BG)
    dep = d["depth"]
    names = {"_all": "全脑中位", "descending_neuron": "下行神经元", "_named_cells": "具名读出细胞",
             "vnc_motor": "VNC 运动神经元"}
    keys = [k for k in names if k in dep]
    vals = [dep[k] for k in keys]
    bars = ax.bar(range(len(keys)), vals, color=[ACCENT, "#5aa9e6", "#e0453e", "#b07cd6"])
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([names[k] for k in keys], color=FG, fontsize=8.5)
    ax.set_ylabel("|活动| 中位数（对数）", color=FG, fontsize=9)
    ax.set_title("信号传到深层的衰减", color=FG, fontsize=11)
    ax.tick_params(colors=DIM, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3, f"{v:.1e}", color=FG,
                fontsize=8, ha="center")
    ax.grid(color="#1b2026", lw=0.6, axis="y")

    fig.tight_layout()
    out = HERE / "figs" / "wiring_audit.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor=BG)
    print("saved", out)


if __name__ == "__main__":
    main()