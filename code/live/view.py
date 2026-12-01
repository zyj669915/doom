"""实时窗口：游戏画面 + 感光输入 + 脑活动 + 动作。

用 Tkinter + PIL，约 2–3 fps（受 LIF 全脑仿真吞吐限制，不是渲染限制）。
用途：肉眼确认"画面 → 感光 → 脑 → 按键"这条链真的在动。
"""
from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

W, H = 1280, 600


class Viewer:
    def __init__(self, groups, retina, brain_map=None, title="DOOM × MaleCNS 实时链路"):
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry(f"{W}x{H}+40+40")
        self.canvas = tk.Canvas(self.root, width=W, height=H, bg="#0b0d10", highlightthickness=0)
        self.canvas.pack()
        self.groups = [(name, np.asarray(idx)) for name, idx in groups]
        self.retina = retina
        self.brain_map = brain_map
        self.uv = np.asarray(getattr(retina, "uv", np.zeros((0, 2))))
        self.spark = np.zeros(220, np.float32)
        self.photo = None
        self.img = None

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass

    def _retina_image(self, response):
        """两只眼各画一张规整的视网膜图（不是散点）。"""
        r = self.retina
        nL = getattr(r, "n_left_nodes", 0)
        gw, gh = getattr(r, "grid", (32, 32))
        n_nodes = len(r.node_uv)
        if nL and nL * 2 == n_nodes and np.prod((gh, gw)) == nL:
            # 显示栅格上实际采到的亮度（不是 Hill 之后的响应），这样图才像"眼睛看到的画面"
            node_val = getattr(r, "last_node", None)
            if node_val is None or len(node_val) != n_nodes:
                counts = np.bincount(r.cell_node, minlength=n_nodes).astype(np.float32)
                node_val = np.bincount(r.cell_node, weights=response, minlength=n_nodes) / np.maximum(counts, 1)
            vals = np.clip(np.asarray(node_val, np.float32), 0, 1)
            p95 = float(np.percentile(vals, 95)) + 1e-6     # 仅用于显示的自适应亮度
            vals = np.clip(vals / p95, 0, 1) ** 0.5
            left_arr = vals[:nL].reshape(gh, gw)
            right_arr = vals[nL:].reshape(gh, gw)
            left = Image.fromarray((left_arr * 255).astype(np.uint8), mode="L").resize((112, 112), Image.NEAREST).convert("RGB")
            right = Image.fromarray((right_arr * 255).astype(np.uint8), mode="L").resize((112, 112), Image.NEAREST).convert("RGB")
            canvas = Image.new("RGB", (240, 112), (11, 13, 16))
            canvas.paste(left, (2, 0))
            canvas.paste(right, (126, 0))
            return canvas
        arr = np.zeros((240, 240), np.float32)
        n = np.zeros((240, 240), np.float32)
        xs = np.clip((self.uv[:, 0] * 239).astype(int), 0, 239)
        ys = np.clip((self.uv[:, 1] * 239).astype(int), 0, 239)
        np.add.at(arr, (ys, xs), response)
        np.add.at(n, (ys, xs), 1)
        arr = arr / np.maximum(n, 1)
        return Image.fromarray((arr * 255).astype(np.uint8), mode="L").resize((240, 240)).convert("RGB")

    def render(self, rgb, response, counts, action, rate, obs, fps, tick, neural_ms=100.0,
               injected=None):
        img = Image.new("RGB", (W, H), (11, 13, 16))
        d = ImageDraw.Draw(img)

        # 1) 游戏画面
        d.text((12, 26), "GAME  (ViZDoom)", fill=(120, 200, 255))
        game = Image.fromarray(np.asarray(rgb)).resize((480, 360), Image.BILINEAR)
        img.paste(game, (12, 50))

        # 2) 感光输入
        d.text((510, 26), "RETINA  (sampled luminance)", fill=(120, 200, 255))
        img.paste(self._retina_image(response), (510, 50))
        d.line((630, 50, 630, 162), fill=(80, 90, 100))
        d.text((510, 168), "left eye | right eye  (32×32 lattice)", fill=(120, 130, 140))

        # 3) 脑活动图（真实胞体点云 + 放电率着色）
        d.text((760, 26), "BRAIN  (soma point cloud × live spikes)", fill=(120, 200, 255))
        if self.brain_map is not None:
            brain_img, peak = self.brain_map.render(counts, size=(300, 300))
            img.paste(brain_img, (760, 50))
        else:
            vals = []
            for name, idx in self.groups:
                n = max(len(idx), 1)
                vals.append((name, 1000.0 * float(counts[idx].sum()) / n))
            top = max([v for _, v in vals] + [1e-6])
            for i, (name, v) in enumerate(vals):
                y = 52 + i * 22
                d.text((760, y), name[:18], fill=(170, 180, 190))
                d.rectangle((900, y + 2, 900 + int(160 * float(np.sqrt(v / top))), y + 14), fill=(90, 170, 120))

        # 4) 尖峰历史
        d.text((1080, 26), "spikes / tick", fill=(120, 200, 255))
        self.spark = np.roll(self.spark, -1)
        self.spark[-1] = counts.sum()
        m = max(self.spark.max(), 1)
        pts = [(1080 + i * 0.9, 96 - 46 * float(v) / m) for i, v in enumerate(self.spark)]
        d.line(pts, fill=(230, 180, 90), width=1)

        # 5) 动作
        d.text((1080, 106), "ACTIONS  (decoded)", fill=(120, 200, 255))
        cx, cy = 1120, 210
        d.line((cx, cy, cx, cy - 70), fill=(70, 80, 90))
        ang = np.deg2rad(-action["turn"] * 10)
        d.line((cx, cy, cx + int(62 * np.sin(ang)), cy - int(62 * np.cos(ang))), fill=(240, 120, 120), width=4)
        d.text((cx - 30, cy + 6), f"turn {action['turn']:+.1f}", fill=(240, 160, 160))
        fw = int(180 * min(action["forward"] / 20, 1))
        d.rectangle((1080, 226, 1260, 240), outline=(90, 100, 110))
        d.rectangle((1080, 226, 1080 + fw, 240), fill=(120, 180, 240))
        d.text((1080, 244), f"forward {action['forward']:.1f} / 20", fill=(160, 190, 230))
        d.ellipse((1080, 278, 1096, 294), fill=(240, 80, 80) if action["attack"] else (60, 60, 60))
        d.text((1104, 280), "ATTACK" if action["attack"] else "idle", fill=(220, 120, 120))

        # 5c) 注入标注（路线 a）：诚实标明 forward/attack 是注入而非生理读出
        if injected:
            inj = injected
            tag_fwd = "INJECTED" if inj.get("forward") else "readout"
            tag_att = "INJECTED" if inj.get("attack") else "readout"
            d.rectangle((1080, 356, 1260, 388), outline=(200, 150, 60))
            d.text((1086, 360), f"forward = {tag_fwd}", fill=(230, 190, 90))
            d.text((1086, 372), f"attack  = {tag_att}", fill=(230, 190, 90))
            d.text((1080, 392), "注入：电刺激桥接上游通路，非视觉自然读出",
                   fill=(200, 150, 60))

        # 5b) 离散按键（实际送进 ViZDoom 的那三个轴被阈值化成"按/不按"）
        cards = [("LEFT", action["turn"] < -0.5), ("RIGHT", action["turn"] > 0.5),
                 ("FWD", action["forward"] > 0.5), ("BACK", action["forward"] < -0.5),
                 ("FIRE", bool(action["attack"]))]
        x0 = 1080
        for i, (name, on) in enumerate(cards):
            x = x0 + i * 38
            d.rectangle((x, 306, x + 34, 330), outline=(70, 78, 90),
                        fill=(60, 130, 80) if on else (26, 30, 38))
            d.text((x + 3, 312), name, fill=(230, 240, 230) if on else (110, 118, 130))
        d.text((1080, 336), "keys sent to ViZDoom", fill=(120, 130, 140))

        # 6) 文本
        lines = [
            f"tick {tick}   fps {fps:4.1f}   neural {neural_ms:.0f} ms/tic   episode {obs.get('episode')}",
            f"spikes this tick {int(counts.sum()):,}   health {obs.get('health')}   kills {obs.get('kills')}",
            "readout Hz: " + "  ".join(f"{k} {v}" for k, v in list(rate.items())[:6]),
        ]
        for i, t in enumerate(lines):
            d.text((12, 424 + i * 18), t, fill=(190, 200, 210))

        return img

    def update(self, rgb, response, counts, action, rate, obs, fps, tick, neural_ms=100.0,
               injected=None):
        img = self.render(rgb, response, counts, action, rate, obs, fps, tick, neural_ms, injected)
        self.photo = ImageTk.PhotoImage(img)
        if self.img is None:
            self.img = self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        else:
            self.canvas.itemconfig(self.img, image=self.photo)
        self.root.update_idletasks()
        self.root.update()
