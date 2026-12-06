"""R14 真实 ViZDoom 运动演示：冻结的合成预检读出，直接在游戏里跑闭环。

只用于回答“它到底动不动”。读出权重来自 synthetic_pilot（合成几何训练），
没有在真实引擎里重新训练；因此这里的数字是“合成读出迁移到真实引擎”的结果，
不是 R14 README 里那次完整 Doom 训练/评估。
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image

import arena as A
from arena import Arena, Layout, sweep, wrap
from colour_controller import ColourConnectome, DEFAULT_ROOT
from experiment import layouts


def run(net, weight, layouts_, horizon, out, every=4, scale=1):
    out.mkdir(parents=True, exist_ok=True)
    A.STRICT_COVERAGE = False
    rows = []
    for layout in layouts_:
        t0 = time.time()
        a = Arena(layout, out / "maps")
        state = net.state(1)
        track, frames = [], []
        coverage = []
        try:
            for j in range(horizon):
                rgb, stats = sweep(a, net.directions)
                coverage.append(stats["covered"])
                state = net.step_rgb(rgb[None], state, 5,visible=np.asarray(stats['visible_mask'])[None])
                raw = (state[net.outputs].T @ weight)[0]
                action = np.clip(raw, [-1, 0], [1, 1])
                before = a.pose()
                a.act(action)
                after = a.pose()
                dist = float(np.hypot(384 - after[0], layout.goal_y - after[1]))
                track.append(dict(t=j + 1, action=[float(v) for v in action], raw_action=raw.tolist(), pose=[float(v) for v in after],
                                  yaw_delta=float(wrap(after[2] - before[2])),
                                  motion=float(np.linalg.norm(after[:2] - before[:2])), distance=dist,actuator=a.last_act,coverage=stats['covered']))
                if every and (j % every == 0 or j == horizon - 1):
                    im = Image.fromarray(a.frame())
                    if scale > 1:
                        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
                    frames.append(im)
        finally:
            a.close()
        distances = [x["distance"] for x in track]
        motion = [x["motion"] for x in track]
        row = dict(layout=vars(layout), arrived=min(distances) < 75, min_distance=float(min(distances)),
                   final_distance=float(distances[-1]), total_motion=float(sum(motion)),
                   mean_motion=float(np.mean(motion)), steps_with_motion=int(sum(m > 1 for m in motion)),
                   min_coverage=int(min(coverage)), seconds=round(time.time() - t0, 1), track=track)
        rows.append(row)
        if frames:
            frames[0].save(out / f"frames_{layout.name}.gif", save_all=True,
                           append_images=frames[1:], duration=140, loop=0)
        print(f"{layout.name}: arrived={row['arrived']} min_d={row['min_distance']:.1f} "
              f"final_d={row['final_distance']:.1f} motion={row['total_motion']:.1f} "
              f"cov={row['min_coverage']} {row['seconds']}s", flush=True)
        (out / "doom_motion.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main(args):
    net = ColourConnectome(DEFAULT_ROOT, readout=args.readout, baseline=96 / 255, colour=not args.grayscale)
    weight = np.load(args.readout_file)["weight"]
    cases = layouts(92822, args.test, "test")[: args.limit]
    rows = run(net, weight, cases, args.horizon, args.output, every=args.every, scale=args.scale)
    targets = [r for r in rows if r["layout"]["target"]]
    print(json.dumps(dict(cases=len(rows), arrived=sum(r["arrived"] for r in targets), targets=len(targets),
                          no_target_still=sum(not r["layout"]["target"] and r["total_motion"] < 5 for r in rows),
                          no_target=sum(not r["layout"]["target"] for r in rows)), ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--readout", choices=("dn", "vnc"), default="vnc")
    p.add_argument("--readout-file", default="synthetic_pilot/readout.npz")
    p.add_argument("--test", type=int, default=8)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--horizon", type=int, default=44)
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--scale", type=int, default=1)
    main(p.parse_args())
