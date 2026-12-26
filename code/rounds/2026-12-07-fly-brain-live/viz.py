"""Shared renderer for the fly-brain live view.

One frame contains four things side by side:
  1. what the fly sees right now (first-person frame from ViZDoom)
  2. the same panorama flattened into an azimuth/elevation image
  3. the whole MaleCNS connectome drawn in 3D, coloured by instantaneous activity
  4. the decoded motor command (turn left / forward / turn right)

Positions are synapse-cloud centroids taken from the official syn-points table,
not fabricated layout.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R14 = HERE.parent / "2026-12-06-doom-vision-r14"
for p in (str(R14),):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.patches import Rectangle

from colour_controller import ColourConnectome, DEFAULT_ROOT, VISUAL_BASELINE, NEURAL_SUBSTEPS  # noqa: E402
import named  # noqa: E402

BG = "#0b0d10"
FG = "#e8e2d6"
ACCENT = "#f0b429"
DIM = "#4a4f57"

BG_COLOR = "#0b1218"
TARGET_GREEN = "#2ef07a"

SLOT_COLORS = {
    "attack": "#e0453e",
    "left": "#5aa9e6",
    "right": "#7ec8e3",
    "forward": ACCENT,
    "back": "#b07cd6",
}


@dataclass
class Scene:
    key: str
    label: str
    layout_kwargs: dict
    pre_forward: float = 0.0
    blank: bool = False


SCENES = [
    Scene("far", "目标·正前·远", dict(name="far", seed=71001, goal_y=0, start_y=0, start_yaw=0)),
    Scene("near", "目标·正前·近", dict(name="near", seed=71002, goal_y=0, start_y=0, start_yaw=0), pre_forward=250.),
    Scene("left", "目标·偏左", dict(name="left", seed=71003, goal_y=120, start_y=0, start_yaw=0)),
    Scene("right", "目标·偏右", dict(name="right", seed=71004, goal_y=-120, start_y=0, start_yaw=0)),
    Scene("block", "障碍·正前", dict(name="block", seed=71005, goal_y=0, start_y=0, start_yaw=0, obstacle_y=40)),
    Scene("empty", "空场·无目标", dict(name="empty", seed=71006, goal_y=0, start_y=0, start_yaw=0, target=False)),
    Scene("blind", "遮蔽视觉（对照）", dict(name="blind", seed=71007, goal_y=0, start_y=0, start_yaw=0), blank=True),
]


class Brain:
    """Connectome + 3D point cloud + projection cache."""

    def __init__(self, root=DEFAULT_ROOT, max_points=24000, mode='biological'):
        self.net = ColourConnectome(root, readout="vnc", baseline=VISUAL_BASELINE, colour=True)
        self.mode=mode;self.slot_specs=named.slot_specs(mode)
        data = np.load(HERE / "data" / "brain_positions.npz", allow_pickle=True)
        self.ids = data["ids"]
        xyz = data["xyz"]
        self.superclass = data["superclass"]
        ok = np.isfinite(xyz).all(1)
        idx = np.flatnonzero(ok)
        if len(idx) > max_points:
            rng = np.random.default_rng(0)
            weight = np.ones(len(idx))
            # keep the optic lobes and the VNC well represented
            sup = self.superclass[idx]
            weight *= np.where(np.isin(sup, ("optic", "visual_projection", "descending")), 3.0, 1.0)
            weight /= weight.sum()
            idx = rng.choice(idx, size=max_points, replace=False, p=weight)
        self.sel = idx
        p = xyz[idx].astype(np.float64)
        self._cent = p.mean(0)
        p = p - self._cent
        # PCA so the long CNS axis lies horizontally: brain at left, VNC to the right
        u, sv, vt = np.linalg.svd(p, full_matrices=False)
        self._vt = vt
        p = p @ vt.T
        self._flip = 1.0
        if p[:, 0].mean() < 0 or np.corrcoef(p[:, 0], xyz[idx][:, 0])[0, 1] < 0:
            self._flip = -1.0
            p[:, 0] *= -1
        self._xmin = float(p[:, 0].min())
        p[:, 0] -= self._xmin
        self._xmean = float(p[:, 0].mean())
        p[:, 0] -= self._xmean
        self._s = float(np.max(np.abs(p)))
        self.pos = p / self._s  # roughly [-1, 1]
        pad = 0.05
        self.xlim = (float(self.pos[:, 0].min() - pad), float(self.pos[:, 0].max() + pad))
        self.ylim = (float(self.pos[:, 1].min() - pad), float(self.pos[:, 1].max() + pad))
        self.driven = np.zeros(len(self.ids), bool)
        self.driven[self.net.inputs] = True
        self.driven[self.net.blue] = True
        self.driven[self.sel]  # noqa: B018  (keep attribute readable)
        self.is_driven = self.driven[self.sel]
        self.is_motor = np.isin(self.sel, self.net.motors)
        self.is_dn = np.isin(self.sel, self.net.dn)
        self.names = self.net.stats

        # ---- the declared readout cells, from manifest.json, placed in the same frame
        self.xyz = xyz
        self.declared = named.read_declared()
        self.slot_idx = named.resolve_mode(self.net,mode)
        self.slot_pos = {}
        for key, gi in self.slot_idx.items():
            xyzc = xyz[gi] if len(gi) else np.zeros((0, 3), np.float32)
            okc = np.isfinite(xyzc).all(1)
            self.slot_pos[key] = self.project_xyz(xyzc[okc]) if okc.any() else np.zeros((0, 3))
        self.cell_pos = {}
        for cell, cells in self.declared.items():
            gi = np.array([i for i, _ in cells])
            xyzc = xyz[gi]
            okc = np.isfinite(xyzc).all(1)
            if okc.any():
                self.cell_pos[cell] = self.project_xyz(xyzc[okc])

    def project_xyz(self, xyz):
        q = (np.asarray(xyz, np.float64) - self._cent) @ self._vt.T
        q[:, 0] *= self._flip
        q[:, 0] -= self._xmin
        q[:, 0] -= self._xmean
        return q / self._s

    # ---------------------------------------------------------------- activity
    def state(self, batch=1):
        return self.net.state(batch)

    def step(self, rgb, state, blank=False, visible=None):
        rgb = np.asarray(rgb, np.float32)
        if rgb.ndim == 2:
            rgb = rgb[None]
        if visible is None:raise ValueError('Camera visibility mask required')
        vis=np.asarray(visible,bool)
        if vis.ndim==1:vis=vis[None]
        if blank:
            vis = np.zeros(rgb.shape[:2], bool)
        return self.net.step_rgb(rgb, state, NEURAL_SUBSTEPS, visible=vis)

    def command(self, norm):
        """Engine command straight from the declared cells (turn: DNa02 pair)."""
        return named.command(norm)


def panorama_image(rgb, directions, w=360, h=160):
    """Splat eye-ray colours into an azimuth/elevation image."""
    az = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    el = np.degrees(np.arcsin(np.clip(directions[:, 2], -1, 1)))
    xi = ((az + 180) / 360 * (w - 1)).astype(int).clip(0, w - 1)
    yi = ((90 - el) / 180 * (h - 1)).astype(int).clip(0, h - 1)
    img = np.zeros((h, w, 3), np.float32)
    cnt = np.zeros((h, w), np.float32)
    np.add.at(img, (yi, xi), rgb.astype(np.float32))
    np.add.at(cnt, (yi, xi), 1.)
    cnt[cnt == 0] = 1.
    return np.clip(img / cnt[..., None], 0, 1)


def _project(pos, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x = pos[:, 0] * c - pos[:, 1] * s
    y = pos[:, 0] * s + pos[:, 1] * c
    depth = y
    return x, pos[:, 2], depth


def draw_brain(ax, brain, state, yaw, title="MaleCNS 全脑 · 166,700 神经元", norm=None):
    ax.clear()
    ax.set_facecolor(BG)
    act = np.abs(np.asarray(state[brain.sel]).reshape(-1))
    vmax = np.percentile(act, 99.5) + 1e-9
    vmax = max(vmax, 2e-3)
    heat = np.clip(act / vmax, 0, 1)
    x, z, depth = _project(brain.pos, yaw)
    order = np.argsort(depth)
    x, z, depth, heat = x[order], z[order], depth[order], heat[order]
    size = 3.0 + 4.0 * heat
    color = np.asarray(plt.cm.afmhot(0.15 + 0.75 * heat))
    color[:, 3] = 0.35 + 0.6 * heat
    ax.scatter(x, z, s=size, c=color, linewidths=0, rasterized=True)
    hot = heat > 0.55
    ax.scatter(x[hot], z[hot], s=18 * heat[hot], c="#ffd479", alpha=0.65, linewidths=0)

    # the declared readout cells, rotating with the same projection
    if norm is not None:
        c, s_ = np.cos(yaw), np.sin(yaw)
        order = sorted(brain.cell_pos, key=lambda k: -len(brain.cell_pos[k]))
        slot_cells = {s["cell"] for s in brain.slot_specs}
        for j, cell in enumerate(order):
            pos = brain.cell_pos[cell]
            px = pos[:, 0] * c - pos[:, 1] * s_
            pz = pos[:, 2]
            keys = [s["key"] for s in brain.slot_specs if s["cell"] == cell]
            val = max((norm.get(k, 0.0) for k in keys), default=0.0)
            col = SLOT_COLORS.get(keys[0], DIM) if keys else DIM
            ax.scatter(px, pz, s=110 + 320 * val, facecolors="none", edgecolors=col,
                       linewidths=1.3, alpha=0.5 + 0.5 * val, zorder=6)
            ax.scatter(px, pz, s=7, c=col, linewidths=0, zorder=7)
            if cell in slot_cells:
                ax.text(px.mean(), pz.mean() + (0.10 if j % 2 == 0 else -0.11), cell,
                        color=col, fontsize=6.5, ha="center", va="center", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.10", fc="#0e1418", ec="none", alpha=0.72))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    ax.set_title(title, color=FG, fontsize=10, pad=6)
    ax.text(-1.1, -1.1, f"活跃度 p99.5 归一  |  最活跃 {vmax:.3f}",
            color=DIM, fontsize=7)
    return act


def draw_actions(ax, norm, raw, distance=None, arrived=False, note="",
                 title="具名下行/运动神经元 → 动作", scale=None, slots=None):
    """Five slots, each bound to one declared cell group from manifest.json.

    Bar length uses ONE absolute scale shared by all five channels, so a silent
    neuron looks silent. The percentage on the right is the same value relative
    to that channel's own calibrated range -- it says "this neuron is doing
    something", not "this neuron is loud".
    """
    ax.clear()
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, color=FG, fontsize=10, pad=8)

    scale = scale or {}
    glob = max([abs(v) for v in scale.values()] + [1e-6])
    # signed: a neuron that is inhibited is not issuing its command
    slots=named.SLOTS if slots is None else slots
    v_abs = {s["key"]: max(raw.get(s["key"], 0.0), 0.0) / glob for s in slots}
    best = max(v_abs, key=v_abs.get) if v_abs else None
    top = 0.815
    for i, slot in enumerate(slots):
        key = slot["key"]
        y = top - i * 0.152
        col = SLOT_COLORS.get(key, ACCENT)
        v = float(np.clip(v_abs.get(key, 0.0), 0, 1))
        chosen = (key == best) and v > 0.15
        ax.add_patch(Rectangle((0.03, y - 0.062), 0.94, 0.124,
                               facecolor="#1d232b" if chosen else "#141920",
                               edgecolor=col if chosen else "#262c33",
                               lw=1.3 if chosen else 0.8))
        ax.text(0.055, y + 0.040, slot["label"], color=FG if chosen else "#98a0ab",
                fontsize=10.5, va="center", ha="left")
        side = "_" + slot["side"] if "side" in slot else ""
        tag = "生物" if slot["mode"] == "bio" else "BCI"
        ax.text(0.205, y + 0.040, f"{slot['cell']}{side} · {tag}", color=col,
                fontsize=7, va="center", ha="left")
        ax.add_patch(Rectangle((0.055, y - 0.032), 0.80, 0.036, facecolor="#1a2028", edgecolor="none"))
        ax.add_patch(Rectangle((0.055, y - 0.032), 0.80 * v, 0.036,
                               facecolor=col if chosen else "#4d5663", edgecolor="none"))
        ax.text(0.955, y + 0.040, f"{v:.2f}", color=col if chosen else "#8b939e",
                fontsize=8.5, va="center", ha="right")
        ax.text(0.868, y - 0.014, "√" if chosen else "", color=col, fontsize=11,
                va="center", ha="center")
        ax.text(0.955, y - 0.014, f"{raw.get(key, 0.0):+.1e}", color="#5d646e",
                fontsize=6, va="center", ha="right")

    y0 = 0.055
    ax.text(0.03, y0, "条形仅显示活动；动作按原始差值解码", color=DIM, fontsize=6.5)
    ax.text(0.03, y0 - 0.036, "连续状态代理，不是实测放电率", color=DIM, fontsize=6.5)
    if np.isfinite(distance):
        ax.text(0.03, y0 - 0.072,
                f"距目标 {distance:6.1f} {'已到达' if arrived else ''}",
                color=TARGET_GREEN if arrived else "#8b939e", fontsize=7)
    if note:
        ax.text(0.03, y0 - 0.106, note, color=DIM, fontsize=6.5)


def draw_trace(ax, history, title="五个具名通道的放电（归一）"):
    ax.clear()
    ax.set_facecolor(BG)
    if history:
        steps = [h["t"] for h in history]
        for slot in named.SLOTS:
            k = slot["key"]
            ys = [h["norm"].get(k, 0.0) for h in history]
            ax.plot(steps, ys, color=SLOT_COLORS.get(k, FG), lw=1.3, label=slot["label"])
        ax.axhline(0, color="#23282e", lw=0.8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(min(1, len(history)), max(4, len(history)))
    ax.set_yticks([0, 0.5, 1])
    ax.set_xticks([])
    ax.tick_params(colors=DIM, labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    ax.set_title(title, color=FG, fontsize=9, pad=4)
    for i, slot in enumerate(named.SLOTS):
        ax.text(0.995, 0.95 - i * 0.085, slot["label"], color=SLOT_COLORS.get(slot["key"], FG),
                fontsize=6, transform=ax.transAxes, ha="right", va="top")


def new_figure(bottom=0.06):
    fig = plt.figure(figsize=(13.6, 7.2), dpi=110, facecolor=BG)
    gs = fig.add_gridspec(3, 3, width_ratios=[0.85, 1.45, 0.9],
                          height_ratios=[1.05, 0.45, 0.45], hspace=0.28, wspace=0.12,
                          left=0.03, right=0.98, top=0.94, bottom=bottom)
    ax_view = fig.add_subplot(gs[0, 0])
    ax_pano = fig.add_subplot(gs[1:, 0])
    ax_brain = fig.add_subplot(gs[0:2, 1])
    ax_trace = fig.add_subplot(gs[2, 1])
    ax_out = fig.add_subplot(gs[1:, 2])
    ax_note = fig.add_subplot(gs[0, 2])
    for ax in (ax_view, ax_pano, ax_note):
        ax.set_facecolor(BG)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#23282e")
    ax_note.axis("off")
    ax_trace.set_facecolor(BG)
    ax_trace.tick_params(colors=DIM, labelsize=7)
    for sp in ax_trace.spines.values():
        sp.set_color("#23282e")
    return fig, dict(view=ax_view, pano=ax_pano, brain=ax_brain, trace=ax_trace,
                     out=ax_out, note=ax_note)


def draw_view(ax, frame, title="果蝇眼下的画面"):
    ax.clear()
    ax.set_facecolor(BG)
    ax.imshow(frame)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    ax.set_title(title, color=FG, fontsize=10, pad=6)


def draw_pano(ax, rgb, directions, title="1771 根眼柱 · 全景视野"):
    ax.clear()
    ax.set_facecolor(BG)
    az = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    el = np.degrees(np.arcsin(np.clip(directions[:, 2], -1, 1)))
    ax.scatter(az, el, c=np.clip(np.asarray(rgb, np.float32), 0, 1), s=10, marker="o", linewidths=0)
    ax.set_xlim(-185, 185)
    ax.set_ylim(-92, 92)
    ax.axhline(0, color="#1b2026", lw=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#23282e")
    ax.set_title(title, color=FG, fontsize=10, pad=6)








