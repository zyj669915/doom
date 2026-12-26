"""R40 间接通路审计：preDN 是由 DNa02 入边来源筛出的神经元集合（见 r40_circuits.py）。

要回答三件事：
  1. MBON -> preDN 到底有多少条边、涉及哪些 preDN 神经元、它们是什么类型；
  2. MBON 到 DNa02 是否存在 preDN 中转的二跳路径，以及不经过 preDN 的直连是否真的为 0；
  3. 把 MBON -> preDN 的增益整体放大，读出 y 在 4 / 8 / 12 个神经步的窗口里能不能动
     （二跳要额外延迟，短窗口可能看不到，这就是"不同神经时间窗口"的检验）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_visual_target import read_graph, DEFAULT_ROOT  # noqa: E402
from r37_brain import ColourConnectome  # noqa: E402
from r40_edges import locate, sha  # noqa: E402
from r40_train import Model  # noqa: E402


def structure():
    graph, manifest = read_graph(DEFAULT_ROOT)
    types = np.asarray(manifest['strings']['type'])[graph['neuron_type']].astype(str)
    sup = np.asarray(manifest['strings']['superclass'])[graph['neuron_superclass']].astype(str)
    net = ColourConnectome()
    W = net.W
    dna = np.flatnonzero(np.char.startswith(types, 'DNa02'))
    pre = np.unique(W[dna].indices)
    pre = pre[pre >= 0]
    mbon = np.flatnonzero(np.char.startswith(types, 'MBON'))
    kc = np.flatnonzero(np.char.startswith(types, 'KCg-d'))
    # 边计数
    def count(rows, cols):
        return int(W[rows][:, cols].nnz)
    # 二跳：MBON -> preDN -> DNa02 的路径数
    pre_to_dna = 0
    pred_edges = []
    for p in pre:
        outs = dna[W[dna][:, [p]].nonzero()[0]]
        if np.isin(dna, outs).any():
            pre_to_dna += 1
            pred_edges.append((int(p), types[p], int(len(np.intersect1d(outs, dna)))))
    mbon_in = {int(p): int(np.isin(W[p].indices, mbon).sum()) for p in pre}
    return dict(types=types, sup=sup, net=net, W=W, dna=dna, pre=pre, mbon=mbon, kc=kc,
                pre_to_dna=pre_to_dna, pred_edges=pred_edges, mbon_in=mbon_in, count=count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/r40/paths.json'))
    p.add_argument('--base', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--data', type=Path, default=Path('runs/r40/v3/dev.npz'))
    p.add_argument('--edges', type=Path, default=Path('runs/r40/edges'))
    p.add_argument('--samples', type=int, default=30)
    a = p.parse_args()
    s = structure()
    W, types, pre, mbon, dna = s['W'], s['types'], s['pre'], s['mbon'], s['dna']
    n_mbon_pre = s['count'](pre, mbon)
    doc = dict(dna_neurons=int(len(dna)), dna_names=[types[i] for i in dna.tolist()],
               predn_neurons=int(len(pre)),
               predn_types=dict(sorted({t: int((types[pre] == t).sum()) for t in set(types[pre])}.items())),
               mbons_touching_predn=int(len(np.unique(W[pre][:,mbon].indices))),
               predn_receiving_mbon=int(sum(v>0 for v in s['mbon_in'].values())),
               edges_mbon_to_predn=n_mbon_pre,
               edges_mbon_to_dna02=s['count'](dna, mbon),
               edges_kcgd_to_dna02=s['count'](dna, s['kc']),
               predn_neurons_projecting_to_dna02=len(s['pred_edges']),
               edges_predn_to_dna02=int(sum(e[2] for e in s['pred_edges'])),
               two_hop_paths_mbon_predn_dna02=int(sum(
                   s['mbon_in'][int(e[0])] * e[2] for e in s['pred_edges'])),
               detail=[dict(source=int(e[0]), type=e[1], edges_to_dna02=e[2],
                            mbon_inputs=s['mbon_in'][int(e[0])]) for e in s['pred_edges']],
               manifest=sha(DEFAULT_ROOT / 'compiled/manifest.json'))
    print(json.dumps({k: v for k, v in doc.items() if k != 'detail'}, ensure_ascii=False, indent=1), flush=True)

    # 导出 MBON -> preDN 边集（只含已有突触）
    out = a.edges
    out.mkdir(parents=True, exist_ok=True)
    pos, tar, src, orig = locate(W, pre, mbon)
    np.savez_compressed(out / 'edges=mbon-predn.npz', source=src, target=tar, original=orig, pos=pos)
    (out / 'edges=mbon-predn.json').write_text(json.dumps(dict(
        selector='MBON -> preDN(DNa02 入边来源)', edges=int(len(pos)),
        source_neurons=int(len(np.unique(src))), target_neurons=int(len(np.unique(tar))),
        original_sum=float(orig.sum()), original_min=float(orig.min()), original_max=float(orig.max()),
        edges_sha256=sha(out / 'edges=mbon-predn.npz')), indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(edges_mbon_to_predn=int(len(pos)), unique_targets=int(len(np.unique(tar)))), ensure_ascii=False), flush=True)

    # 时间窗口可达性：只放大 MBON->preDN 的增益，在 4/8/12 步窗口看 y 的变化
    data = dict(np.load(a.data))
    data['rgb'] = np.clip(data['rgb'], 0, 1)
    rng = np.random.default_rng(7)
    ids = []
    for c in ('left', 'right', 'empty'):
        pool = np.flatnonzero(data['cls'] == c)
        ids.append(rng.choice(pool, min(a.samples // 3, len(pool)), replace=False))
    ids = np.concatenate(ids)
    rgb, mask, proxy4 = data['rgb'][ids], data['mask'][ids], data['proxy'][:, :, ids]
    res = {}
    for tag in ('mbon-predn', 'to-dna02'):
        path = a.edges / f'edges={tag}.npz'
        if not path.exists():
            continue
        model = Model(a.base, path)
        for T in (4, 8, 12):
            from r37_brain import contrast_input
            rt=model.rt
            g=np.repeat(rt.grey,len(rgb),axis=1);neutral=rt.grey.copy()
            lum=contrast_input(rgb,mask);proxy=[]
            for _ in range(T):
                g=rt._advance(g,lum)
                neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
                proxy.append(np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1))
            proxy=np.stack(proxy)
            y0 = model.forward(rgb, mask, proxy, jac=False)[0]
            model.u = np.full(model.E, float(np.log(4)), np.float32)
            model.u = np.clip(model.u, np.log(0.04 / model.g0), np.log(6.0 / model.g0))
            model.apply()
            y1 = model.forward(rgb, mask, proxy, jac=False)[0]
            model.u = np.zeros(model.E, np.float32)
            model.apply()
            d = y1 - y0
            res[f'{tag}|T{T}'] = dict(gain_x4_rms=float(np.sqrt(np.mean(d ** 2))),
                                      span=float(np.std(y0)),
                                      ratio_to_span=float(np.sqrt(np.mean(d ** 2)) / (np.std(y0) + 1e-12)),
                                      max_abs=float(np.abs(d).max()))
            print(json.dumps({f'{tag}|T{T}': res[f'{tag}|T{T}']}, ensure_ascii=False), flush=True)
    doc['reach_by_window'] = res
    a.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
