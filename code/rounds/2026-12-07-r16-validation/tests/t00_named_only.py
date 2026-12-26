"""T00 无训练读出的 headless 入口：named-only 必须能独立跑完。

用法：
  python t00_named_only.py --steps 10 [--poison]
--poison 会把 np.load 换成“访问 readout.npz 即抛错”的替身，
用来证明具名模式没有偷偷加载训练读出权重。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--poison", action="store_true")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    if args.poison:
        original = np.load

        def guarded(*a, **k):
            p = str(a[0]) if a else ""
            if "readout" in p.lower():
                raise RuntimeError(f"R16-POISON: 具名模式试图访问训练读出 {p}")
            return original(*a, **k)

        np.load = guarded

    net = r16.prod_net()
    rows, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows)
    state = net.state(1)
    # 固定灰场：不使用游戏、不使用目标坐标、不使用 teacher
    rgb = np.full((1, len(net.directions), 3), r16.NEUTRAL, dtype=np.float32)
    trace = []
    for t in range(args.steps):
        state = net.step_rgb(rgb, state, steps=r16.SUBSTEPS)
        trace.append(r16.raw_activity(state, idx))
    raw = trace[-1]
    if r16.corrupt("trained"):
        # 负对照：模拟“具名模式偷偷回退到训练读出”——读 readout.npz 并覆盖具名活动
        z = np.load(r16.R14 / "actual_doom_train" / "readout.npz", allow_pickle=True)
        raw = {k: float(np.ravel(z[k])[0]) if k in z.files else v for k, v in raw.items()}
    finite = bool(np.isfinite(state).all())
    h = hashlib.sha256(np.ascontiguousarray(state, dtype=np.float32).tobytes()).hexdigest()[:16]
    rec = dict(tag=args.tag, poison=bool(args.poison), steps=args.steps, finite=finite,
               state_sha16=h, max_abs=float(np.abs(state).max()), raw=raw,
               readout_loaded=False)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    if not finite:
        sys.exit(1)


if __name__ == "__main__":
    main()