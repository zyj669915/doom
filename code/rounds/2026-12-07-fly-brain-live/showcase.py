"""Render the fly-brain experiment reel: several visual scenes, one GIF.

Named mode selects one of the two upstream-declared mappings, not the legacy
mixed grouping. The trained VNC mode is an explicit historical comparison.

    python showcase.py --steps 8 --drive trained --out fly_brain_scenes.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import named
from named_runtime import NamedRuntime
import viz
from viz import Brain, SCENES, draw_actions, draw_brain, draw_pano, draw_trace, draw_view, new_figure, panorama_image
from arena import Arena, Layout, sweep

WEIGHTS = Path(r"D:\doom\code\rounds\2026-12-06-doom-vision-r14\actual_doom_train\readout.npz")
SCALE = Path(__file__).resolve().parent / "data" / "named_scale.npz"
GOAL_X = 384.


def run_scene(brain, weight, scale, scene, steps, out_dir, drive="trained", yaw_start=0.0):
    layout = Layout(**scene.layout_kwargs)
    arena = Arena(layout, out_dir / "maps" / scene.key,enable_attack=True)
    runtime=NamedRuntime(brain.net,brain.mode)
    frames, trace = [], []
    try:
        if scene.pre_forward > 0 and layout.target:
            remaining = scene.pre_forward
            for _ in range(12):
                if remaining <= 4:
                    break
                moved = arena.forward_to(min(60., remaining))
                remaining -= moved
                if moved < 1:
                    break
        state = brain.state(1)
        yaw = yaw_start
        for t in range(steps):
            rgb, stats = sweep(arena, brain.net.directions)
            cmd=runtime.step(rgb,stats['visible_mask'],blank=scene.blank);state=runtime.state
            raw=cmd['raw']
            norm = named.normalise(raw, scale)
            ref_turn, ref_forward = cmd['turn'],cmd['move']
            trained_turn, trained_forward = _trained(brain, state, weight) if weight is not None else (0.,0.)
            if drive == "named":
                turn, forward = ref_turn, ref_forward
            else:
                turn, forward = trained_turn, trained_forward
            pose = arena.pose()
            distance = float(np.hypot(GOAL_X - pose[0], layout.goal_y - pose[1])) if layout.target else float("nan")
            frames.append(dict(frame=arena.frame(), rgb=rgb, pano=panorama_image(rgb, brain.net.directions),
                               state=state.copy(), norm=norm, raw=raw, distance=distance,
                               covered=stats["covered"], turn=turn, forward=forward))
            trace.append(dict(t=t + 1, norm=norm, distance=distance,
                              ref_forward=trained_forward, ref_turn=trained_turn))
            arena.act(np.array([turn,forward,float(cmd['attack'] if drive=='named' else False)]))
            yaw += 0.10
    finally:
        arena.close()
    return frames, trace


def _trained(brain, state, weight):
    raw = state[brain.net.outputs].T @ weight
    return float(np.clip(raw[0, 0], -1, 1)), float(np.clip(raw[0, 1], 0, 1))


def main(args):
    brain = Brain(mode=args.mode)
    weight = np.load(WEIGHTS)["weight"] if args.drive=='trained' else None
    calibration=named.load_decoder(brain.mode).cal
    scale={k:calibration['turn_scale' if k in ('left','right') else 'move_scale' if k in ('forward','back') else 'attack_threshold'] for k in brain.slot_idx}
    out_dir = Path(args.out).parent / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = SCENES if args.scenes == "all" else [s for s in SCENES if s.key in args.scenes.split(",")]
    fig, axes = new_figure()
    images = []
    for scene in scenes:
        frames, trace = run_scene(brain, weight, scale, scene, args.steps, out_dir, drive=args.drive)
        print(f"{scene.key}: fwd={[round(f['norm']['forward'], 2) for f in frames]} "
              f"L={[round(f['norm']['left'], 2) for f in frames]} "
              f"R={[round(f['norm']['right'], 2) for f in frames]}", flush=True)
        for i, f in enumerate(frames):
            draw_view(axes["view"], f["frame"])
            draw_pano(axes["pano"], f["rgb"], brain.net.directions)
            draw_brain(axes["brain"], brain, f["state"], yaw=0.35 + 0.06 * i, norm=f["norm"])
            draw_trace(axes["trace"], trace[:i + 1])
            draw_actions(axes["out"], f["norm"], f["raw"], f["distance"],
                         np.isfinite(f["distance"]) and f["distance"] < 75,
                         note=f"覆盖 {f['covered']}/1771 柱 · 驱动={args.drive}",
                         scale=scale,slots=brain.slot_specs)
            axes["note"].clear()
            axes["note"].axis("off")
            axes["note"].set_facecolor(viz.BG)
            axes["note"].text(0.0, 0.92, "场景", color=viz.DIM, fontsize=9)
            axes["note"].text(0.0, 0.72, scene.label, color=viz.FG, fontsize=13)
            axes["note"].text(0.0, 0.42, "1771 眼柱 → 连接组 → 具名神经元",
                              color=viz.DIM, fontsize=8)
            axes["note"].text(0.0, 0.27, "读出：manifest.json 声明的 14 个细胞",
                              color=viz.DIM, fontsize=7)
            if scene.blank:
                axes["note"].text(0.0, 0.12, "外部驱动已置零", color="#d64545", fontsize=9)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            images.append(buf.copy())
    from PIL import Image
    pil = [Image.fromarray(a).resize((1180, 626), Image.LANCZOS) for a in images]
    out = Path(args.out)
    pil[0].save(out, save_all=True, append_images=pil[1:], duration=args.duration, loop=0, optimize=True)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(pil)} frames)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--duration", type=int, default=420)
    p.add_argument("--scenes", default="all")
    p.add_argument("--drive", default="named", choices=["trained", "named"])
    p.add_argument('--mode',choices=('biological','bci'),default='biological')
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "fly_brain_scenes.gif"))
    main(p.parse_args())
