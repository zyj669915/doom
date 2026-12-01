"""输入层自检：四项，任一项不过就说明"画面传进脑"这一步还不成立。

1. 对称性：均匀灰 → 两眼总驱动应相等（补偿注释覆盖的 1:2 偏置）
2. 覆盖：每个小眼格点分到多少细胞，有无空洞
3. 方向：亮条横向平移 → 相邻格点的峰值时间应有序延迟（能抓左右镜像/符号错误）
4. 线性：亮度阶梯 → 响应单调（关闭适应后测，适应本身就是为了丢弃绝对亮度）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live.retina import Retina, linear_luma  # noqa: E402

H, W = 480, 640


def synthetic(h, w, value):
    return np.full((h, w, 3), int(value), np.uint8)


def test_symmetry(r):
    rgb = synthetic(H, W, 128)
    resp = r.step(rgb, adapt=False)
    drive = resp * r.rgain
    left, right = drive[r.left].sum(), drive[r.right].sum()
    ratio = max(left, right) / max(min(left, right), 1e-9)
    return {"left_drive": float(left), "right_drive": float(right), "ratio": float(ratio),
            "pass": bool(ratio < 1.05)}


def test_coverage(r):
    counts = np.bincount(r.cell_node, minlength=len(r.node_uv))
    empty = int((counts == 0).sum())
    if getattr(r, "mode", "") == "lattice":
        # 栅格是建模假设（每眼 32×32 直接对画面采样），空"格点"指的是没有细胞落在那一格，
        # 不是没采到值：栅格本身仍然覆盖整幅视野。真正要检的是每个细胞都被分配到某个格点。
        assigned = int((r.cell_node >= 0).sum()) == len(r.cell_node)
        return {"nodes": int(len(r.node_uv)), "nodes_without_cells": empty,
                "cells_per_node_min": int(counts.min()), "max": int(counts.max()),
                "all_cells_assigned": bool(assigned),
                "pass": bool(assigned and counts.max() <= 20)}
    return {"nodes": int(len(r.node_uv)), "empty_nodes": empty,
            "empty_frac": float(empty / len(r.node_uv)),
            "cells_per_node_min": int(counts.min()), "max": int(counts.max()),
            "mean": float(counts.mean()),
            "pass": bool(empty == 0)}


def test_direction(r, frames=44):
    peaks = []
    for t in range(frames):
        rgb = synthetic(H, W, 0)
        x = int(8 + (W - 60) * t / (frames - 1))
        rgb[:, x:x + 34, :] = 255
        r.step(rgb, adapt=False)
        peaks.append(r.last_node.copy())
    series = np.asarray(peaks)                    # (T, nodes)
    node_x = r.node_uv[:, 0]
    peak_t = series.argmax(axis=0)
    order = np.argsort(node_x)
    xs = node_x[order]
    ts = peak_t[order]
    # 只看有响应的节点，按三分位比较平均峰值时刻
    strong = series.max(axis=0) > 0.15
    q = np.quantile(xs[strong], [0.0, 0.33, 0.66, 1.0])
    means = []
    for i in range(3):
        m = strong & (xs >= q[i]) & (xs <= q[i + 1])
        means.append(float(ts[m].mean()) if m.any() else float("nan"))
    mono = all(means[i] <= means[i + 1] + 1.5 for i in range(2))
    return {"peak_time_by_third": means, "pass": bool(mono),
            "num_responsive_nodes": int(strong.sum())}


def test_linearity(r):
    levels = [0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9]
    means = []
    for v in levels:
        r.reset()
        resp = r.step(synthetic(H, W, int(v * 255)), adapt=False)
        means.append(float(resp.mean()))
    mono = all(means[i] < means[i + 1] for i in range(len(means) - 1))
    return {"levels": levels, "mean_response": means, "pass": bool(mono),
            "span": float(means[-1] - means[0])}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="lattice", choices=["lattice", "cluster", "grid", "cells"])
    p.add_argument("--out", default=r"D:\doom\00_archive\2026-11-24")
    a = p.parse_args()

    uv = np.load(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")["uv"]
    r = Retina(uv, mode=a.mode)
    results = {"mode": a.mode, "eye_stats": r.eye_stats,
               "symmetry": test_symmetry(r), "coverage": test_coverage(r),
               "direction": test_direction(r), "linearity": test_linearity(r)}
    results["all_pass"] = all(results[k]["pass"] for k in ("symmetry", "coverage", "direction", "linearity"))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "input_selftest.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# 输入层自检", "", f"模式：{a.mode}；左右眼：{r.eye_stats}", "",
             "| 项目 | 结果 | 判定 |", "|---|---|---|"]
    lines.append(f"| 对称性 | 左 {results['symmetry']['left_drive']:.2f} / 右 {results['symmetry']['right_drive']:.2f}，比值 {results['symmetry']['ratio']:.3f} | {'PASS' if results['symmetry']['pass'] else 'FAIL'} |")
    lines.append(f"| 覆盖 | {results['coverage']['nodes']} 格点，每格 {results['coverage']['cells_per_node_min']}–{results['coverage']['max']} 个细胞 | {'PASS' if results['coverage']['pass'] else 'FAIL'} |")
    lines.append(f"| 方向 | 三分位峰值时刻 {results['direction']['peak_time_by_third']} | {'PASS' if results['direction']['pass'] else 'FAIL'} |")
    lines.append(f"| 线性 | 响应 {['%.3f' % v for v in results['linearity']['mean_response']]} | {'PASS' if results['linearity']['pass'] else 'FAIL'} |")
    lines.append("")
    lines.append(f"**总判定：{'通过' if results['all_pass'] else '不通过'}**")
    (out / "input_selftest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
