"""R40 阶段一：导出蘑菇体 KCg-d -> MBON 的 1865 条已有突触。

只导出原图中真实存在的边，并记录它们在 CSR 数据区的行内位置，供后续只改这
一集合的增益。另提供冻结边核验：与父权重逐元素比对，确认集合外的边不变、
CSR 结构不变、符号不变。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_visual_target import read_graph, DEFAULT_ROOT  # noqa: E402
from r37_brain import ColourConnectome  # noqa: E402

TYPE_PREFIX = 'KCg-d'
TARGET_PREFIX = 'MBON'
EXPECTED = 1865

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def locate(W, rows, cols):
    """返回 (row_pos, target, source, original) 四个数组，row_pos 指向 W.data。"""
    keep_row, keep_pos, keep_src = [], [], []
    for r in rows:
        start, stop = W.indptr[r], W.indptr[r + 1]
        block = W.indices[start:stop]
        hit = np.isin(block, cols)
        if not hit.any():
            continue
        keep_row.append(np.full(int(hit.sum()), r, np.int32))
        keep_pos.append(start + np.flatnonzero(hit))
        keep_src.append(block[hit])
    if not keep_row:
        empty = np.zeros(0, np.int32)
        return empty, empty, empty, np.zeros(0, np.float32)
    pos = np.concatenate(keep_pos).astype(np.int32)
    tar = np.concatenate(keep_row).astype(np.int32)
    src = np.concatenate(keep_src).astype(np.int32)
    return pos, tar, src, W.data[pos].astype(np.float32)


def build(out, source_prefix=TYPE_PREFIX, target_prefix=TARGET_PREFIX, expected=EXPECTED, tag=''):
    graph, manifest = read_graph(DEFAULT_ROOT)
    types = np.asarray(manifest['strings']['type'])[graph['neuron_type']]
    body = np.asarray(graph['neuron_body_id'])
    net = ColourConnectome()
    assert np.array_equal(net.body_ids, body), '注释顺序与 body_id 不一致'
    types_s = types.astype(str)
    all_neurons = np.arange(len(types_s))
    kc = all_neurons if source_prefix == '*' else np.flatnonzero(
        np.logical_or.reduce([np.char.startswith(types_s, p) for p in source_prefix.split(',')]))
    mb = all_neurons if target_prefix == '*' else np.flatnonzero(
        np.logical_or.reduce([np.char.startswith(types_s, p) for p in target_prefix.split(',')]))
    assert len(kc) and len(mb)
    pos, tar, src, orig = locate(net.W, mb, kc)
    if expected is not None and len(pos) != expected:
        raise ValueError(f'边数为 {len(pos)}，预期 {expected}')
    if not np.all(orig != 0) or not np.isfinite(orig).all():
        raise ValueError('存在零或非有限的原始权重')
    if len(np.unique(np.stack([tar, src]).T, axis=0)) != len(pos):
        raise ValueError('同一神经元对出现重复边')
    name = f'edges{tag}.npz'
    np.savez_compressed(out / name, source=src, target=tar, original=orig, pos=pos)
    doc = dict(prefix_source=source_prefix, prefix_target=target_prefix,
               edges=int(len(pos)), source_neurons=int(len(kc)), target_neurons=int(len(mb)),
               original_sum=float(orig.sum()), original_min=float(orig.min()), original_max=float(orig.max()),
               maps_of_neurons=dict(source=int(len(np.unique(src))), target=int(len(np.unique(tar)))),
               graph_manifest=sha(DEFAULT_ROOT / 'compiled/manifest.json'),
               edges_sha256=sha(out / name))
    (out / f'edges{tag}.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(doc, ensure_ascii=False), flush=True)
    return doc


def verify(edges, parent):
    from neural_static_fit import init
    net, rt, dst, raw = init(Path(parent))
    z = np.load(edges, allow_pickle=False)
    src, tar, orig, pos = z['source'], z['target'], z['original'], z['pos']
    np.testing.assert_allclose(raw.data[pos], orig, rtol=0, atol=0)
    with np.load(parent, allow_pickle=False) as p:
        pairs = set(zip(p['target'].tolist(), p['source'].tolist()))
    overlap = [k for k, v in enumerate(zip(tar.tolist(), src.tolist())) if v in pairs]
    if overlap:
        raise ValueError(f'候选边与父权重已有 {len(overlap)} 条重叠，祖先合并会重复')
    assert net.W.nnz == raw.nnz and np.array_equal(net.W.indptr, raw.indptr) and np.array_equal(net.W.indices, raw.indices)
    assert np.all(net.W.data * raw.data > 0)
    changed = net.W.data != raw.data
    if not np.all(np.isin(np.flatnonzero(changed), pos)):
        raise ValueError('父权重改动了候选集合以外的边')
    print(json.dumps(dict(parent=str(parent), edges=len(pos), overlap=len(overlap),
                          parent_changed=int(changed.sum()), frozen_outside=int((~np.isin(np.arange(raw.nnz), pos) & changed).sum())),
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/r40/edges'))
    p.add_argument('--source', default=TYPE_PREFIX, help='源类型前缀，逗号分隔')
    p.add_argument('--target', default=TARGET_PREFIX, help='目标类型前缀，逗号分隔')
    p.add_argument('--tag', default='')
    p.add_argument('--escape', action='store_true', help='不校验预期边数')
    p.add_argument('--verify', type=Path, help='父权重，用于冻结边核验')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.verify:
        verify(a.out / f'edges{a.tag}.npz', a.verify)
    else:
        build(a.out, a.source, a.target, None if a.escape else (EXPECTED if a.tag == '' else None), a.tag)
