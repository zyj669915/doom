"""R22：按直接突触贡献筛选类型，成批重放原始和双向扰动的主网。"""
import argparse
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from probe_visual_target import (ColourConnectome, GradedT4T5Runtime, DEFAULT_ROOT,
                                 contrast_input, read_graph, read_json, write_json)
from probe_static_position import stimuli, arena, FOV
from r18_acceptance import NEURAL_SUBSTEPS


def screen(net, data, cases):
    graph, meta = read_graph(DEFAULT_ROOT)
    src, dst = data['ids_central'], data['ids_DNa02']
    names = np.asarray(meta['strings']['type'])[graph['neuron_type'][src]]
    w = net.W[dst][:, src].toarray().astype(float)
    direct = np.flatnonzero(w.any(axis=0))
    # 正号为左转：左 DNa02 减右 DNa02。按成对差异选组，不使用房间背景。
    rows = {(c['background'], c['angle']): i for i, c in enumerate(cases)}
    pairs = [(rows[b, a], rows[b, -a]) for b in ('flat', 'texture') for a in (10, 20, 30)]
    diff = np.stack([data['central'][l] - data['central'][r] for l, r in pairs])
    ranking = []
    for name in sorted(set(names[direct]) - {''}):
        j = direct[names[direct] == name]
        v = diff[:, j] @ (w[0, j] - w[1, j])
        if np.all(v > 0) or np.all(v < 0):
            ranking.append(dict(name=str(name), mean=float(v.mean()), edges=int(np.count_nonzero(w[:, j]))))
    ranking.sort(key=lambda x: -abs(x['mean']))
    signs = np.zeros(net.n, dtype=np.float32)
    for group in ranking[:8]:
        signs[src[names == group['name']]] = np.sign(group['mean'])
    delta = csr_matrix(net.W[dst].multiply(signs))
    delta.eliminate_zeros()
    info = dict(sources=len(direct), edges=int(np.count_nonzero(w)), selected=ranking[:8],
                selected_edges=int(delta.nnz), consistent_types=len(ranking))
    return delta, info


def simulate(net, rt, dst, delta, rgb, mask, steps):
    # 三组共用相同的视觉输入，主网状态独立，扰动只施加于两行已有突触。
    gains = np.array([0., .1, -.1], dtype=np.float32)
    factors = np.repeat(gains, len(rgb))[None, :]
    h = net.state(factors.size)
    drive = np.tile(net.drive(rgb, visible=mask), (1, len(gains)))
    lum = contrast_input(rgb, mask)
    g, neutral = np.repeat(rt.grey, len(rgb), axis=1), rt.grey.copy()
    for _ in range(steps):
        g = rt._advance(g, lum)
        neutral = rt._advance(neutral, np.full_like(lum[:1], .5))
        proxy = np.clip((np.maximum(g[rt.gidx], 0) - np.maximum(neutral[rt.gidx], 0)) * rt.scale, -1, 1)
        proxy = np.tile(proxy, (1, len(gains)))
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx] = proxy
            z = net.W @ h
            z[dst] += factors * (delta @ h)
            h = (1 - net.alpha) * h + net.alpha * np.tanh(z + drive)
    return h[dst].T.reshape(len(gains), len(rgb), 2)


def run(root):
    paths = [root / tag for tag in ('held40', 'initial')]
    reports = [read_json(p / 'report.json') for p in paths]
    a, b = [np.load(p / 'states.npz', allow_pickle=False) for p in paths]
    net = ColourConnectome()
    rt = GradedT4T5Runtime(net)
    dst = a['ids_DNa02']
    np.testing.assert_array_equal(dst, np.r_[rt.base.indices['left'], rt.base.indices['right']])
    delta, info = screen(net, a, reports[0]['cases'])
    print(info, flush=True)
    selected = [i for i, c in enumerate(reports[1]['cases']) if c['background'] == 'room'
                and c['angle'] in (None, 0, -15, 15, -25, 25)]
    frames = list(stimuli())
    inputs = [arena.project_views(net.directions, [(frames[i][1], np.array([0,0,0,0,0,FOV]))], 0) for i in selected]
    rgb, mask = map(np.stack, zip(*inputs))
    np.testing.assert_array_equal(rgb.reshape(len(rgb), -1), b['retina'][selected])
    out = simulate(net, rt, dst, delta, rgb, mask, reports[1]['steps'])
    np.testing.assert_allclose(out[0], b['DNa02'][selected], rtol=1e-4, atol=1e-9)
    scores = (out[:, :, 0].astype(float) - out[:, :, 1]) * 1e6
    rows = [dict(angle=frames[i][0]['angle'], baseline=float(v[0]), aligned=float(v[1]), reverse=float(v[2]))
            for i, v in zip(selected, scores.T)]
    print(rows)
    return dict(status='COMPLETE', screen=info, screen_steps=reports[0]['steps'], replay_steps=reports[1]['steps'],
                background='room', unit='1e-6 DNa02 left minus right; positive means left',
                aligned='1 + 0.1 * sign(screen mean); reverse uses opposite sign', rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=Path('runs/r21-static'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'report.json', run(args.root))
