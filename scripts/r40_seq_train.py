"""R40 时序训练：逐帧推进视觉与全脑状态，四组匹配对照只改"时间结构"。

四组（同一批窗口、同一帧源、同一复眼模型，只有帧的时序不同）：
  static4  末帧重复 4 次（与旧静态测定等价）
  seq4     真实连续 4 帧
  seq8     真实连续 8 帧
  shuf4    末 4 帧中的前三帧置换，末帧固定（同局内打乱，不引入窗口外的帧）

视觉状态（光转导 g 与中性对照 blank）跨帧延续；每帧各自算 drive 并按 5 个内步推进全脑。
读出仍取既有 DNa02 左右差；y 按 4/T 归一，与 4 步静态测定的量程可比。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_static_fit import init, Batch  # noqa: E402
from static_enemy import SCALE, save_npz  # noqa: E402
from neural_guard import check  # noqa: E402
from r37_brain import contrast_input  # noqa: E402
from r40_train import (Model, Pool, policy, reward_of, metrics, load_edges,  # noqa: E402
                       SLOPES, TEMP, LOW, HIGH, MAX_STEP, sha)

MODES = ('static4', 'seq4', 'seq8', 'shuf4')


class Temporal(Model):
    def forward_frames(self, rgb, mask, jac=True, trace=False):
        """rgb: (T,B,1771,3) float32；返回 y（已按 4/T 归一）。"""
        net, rt, dst = self.net, self.rt, self.dst
        W = Batch(net.W)
        T, B = rgb.shape[0], rgb.shape[1]
        h = net.state(B)
        g = np.repeat(rt.grey, B, axis=1)
        blank = rt.grey.copy()
        hist, slopes, turns = [], [], []
        el = np.zeros((self.E, B), np.float32) if trace else None
        for t in range(T):
            lum = contrast_input(rgb[t], mask)
            g = rt._advance(g, lum)
            blank = rt._advance(blank, np.full_like(lum[:1], .5))
            pr = np.clip((np.maximum(g[rt.gidx], 0) - np.maximum(blank[rt.gidx], 0)) * rt.scale, -1, 1)
            drive = net.drive(rgb[t], visible=mask)
            for _ in range(5):
                h[rt.ridx] = pr
                if jac or trace: hs = h[self.src]
                z = np.tanh(W @ h + drive)
                if jac: slopes.append(1 - z * z)
                h_next = (1 - net.alpha) * h + net.alpha * z
                if trace:
                    el *= 0.9
                    el += hs * (h_next[self.tar] - h[self.tar])
                if jac: hist.append(hs)
                h = h_next
            turns.append((h[dst[0]] - h[dst[1]]) * 15 / SCALE)
        act = np.stack(turns)
        y = np.clip(act, -15, 15).sum(0) * (4.0 / T)
        self.last = h
        if not jac:
            return y, None, el
        v = np.zeros((net.n, B), np.float32)
        piece = np.zeros((self.E, B), np.float32)
        for j in range(len(hist) - 1, -1, -1):
            if j % 5 == 4:
                v[dst] += np.array([[15.], [-15.]]) / SCALE * (4.0/T) * (np.abs(act[j//5])<15)
            q = net.alpha * slopes[j] * v
            piece += q[self.tar] * hist[j] * self.orig[:, None]
            v = (1 - net.alpha) * v + self.WT @ q
            v[rt.ridx] = 0
        assert np.isfinite(piece).all()
        return y, piece, el


def offsets(mode, start=0, seed=104729):
    if mode=='seq8': return np.arange(8)
    if mode=='static4': return np.full(4,7)
    if mode=='seq4': return np.arange(4,8)
    if mode!='shuf4': raise ValueError(mode)
    return np.array([(4,6,5,7),(5,4,6,7),(5,6,4,7),(6,4,5,7),(6,5,4,7)][(int(start)+seed)%5])


class Frames:
    """按窗口读逐帧复眼投影；只读窗口内的帧。"""

    def __init__(self, seqdir, doc, mode):
        if doc.get('protocol')!='r41-endpoint': raise ValueError('Rebuild old R40 labels before use')
        self.dir = Path(seqdir) / 'f'
        self.names = [e['name'] for e in doc['episodes']]
        self.mode = mode
        self.cache = {}
        self.mask = None

    def ep(self, stem):
        if stem not in self.cache:
            z = np.load(self.dir / f'{self.names[stem]}.npz')
            self.cache[stem] = z['rgb']
            if self.mask is None:
                self.mask = z['mask']
        return self.cache[stem]

    def visible(self, B):
        return np.tile(self.mask, (B, 1))

    def window(self, ids, stem, start, L, seed=0):
        T = dict(static4=4, seq4=4, seq8=8, shuf4=4)[self.mode]
        assert L==8
        out = np.empty((T, len(ids), 1771, 3), np.float32)
        for b, (st, ofs) in enumerate(zip(stem, start)):
            table = self.ep(int(st))
            idx = int(ofs) + offsets(self.mode,ofs)
            if idx.max() >= table.shape[0]:
                raise ValueError('窗口越界')
            out[:, b] = table[idx] if table.dtype==np.float32 else table[idx].astype(np.float32)/255.0
        return out


def build_batch(fr, seq, ids, seed):
    return fr.window(ids, seq['stem'][ids], seq['start'][ids], 8, seed)


def predict(model, fr, seq, mode, block=24):
    ys = []
    for i in range(0, len(seq['start']), block):
        sl = slice(i, i + block)
        ids = np.arange(len(seq['start']))[sl]
        rgb = build_batch(fr, seq, ids, 104729)
        ys.append(model.forward_frames(rgb, fr.visible(rgb.shape[1]), jac=False)[0])
    return np.concatenate(ys)


def run(mode, arm, out, base, ancestors, edges, seqdir, seed, rounds, batches, per_class, lr, pretrain, eval_every=1):
    out.mkdir(parents=True, exist_ok=False)
    doc = json.loads((Path(seqdir) / 'seq.json').read_text(encoding='utf-8'))
    train = dict(np.load(Path(seqdir) / 'train.npz'))
    dev = dict(np.load(Path(seqdir) / 'dev.npz'))
    fr = Frames(seqdir, doc, mode)
    fr_dev = Frames(seqdir, doc, mode)
    rng = np.random.default_rng(seed)
    pool = Pool(train, np.random.default_rng(seed), per_class)
    batch = 4*per_class
    if batch != per_class * 4:
        raise ValueError(f'批大小 {batch} != {per_class * 4}')
    model = Temporal(base, edges)
    cfg = dict(mode=mode, arm=arm, seed=seed, rounds=rounds, batches=batches, batch=batch,
               presentations_per_round=batches * batch, per_class=per_class,
               class_counts={c: int(len(pool.index[c])) for c in pool.classes},
               lr=lr, base=str(base), ancestors=str(ancestors), edges=str(edges), seq=str(seqdir),
               edges_sha256=sha(edges), seq_train_sha256=sha(Path(seqdir) / 'train.npz'),
               parameterisation='g=g0*exp(u)', clip_gain=[LOW, HIGH], max_du=MAX_STEP,
               pretrain_rounds=pretrain, readout='DNa02 L-R *, y=4/T*sum(clip(turn))',
               visual_state='per-frame phototransduction (g, blank) carried across window',
               label_frame='window 最后一帧')
    (out / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
    m = np.zeros(model.E, np.float32)
    v = np.zeros(model.E, np.float32)
    beta1, beta2, eps = .9, .999, 1e-8
    step, baseline, filled = 0, 0.0, 0
    history = []
    for rnd in range(rounds):
        if rnd==pretrain:
            m.fill(0); v.fill(0); step=0; baseline=0.0
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        for b in range(batches):
            ids = pool.batch()
            assert len(ids)==batch
            filled += len(ids)
            rgb = build_batch(fr, train, ids, seed)
            y, jac, el = model.forward_frames(rgb, fr.visible(rgb.shape[1]), trace=(arm == 'L'))
            target = train['action'][ids].astype(np.int64)
            pi = policy(y)
            supervised = arm == 'A' or (arm in ('C', 'D', 'L') and rnd < pretrain)
            md = 'supervised' if supervised else ('local' if arm == 'L' else 'reward')
            if supervised:
                gdir = (SLOPES[target] - pi @ SLOPES) / TEMP
            else:
                choice = (rng.random(len(y))[:, None] > pi.cumsum(1)).sum(1)
                rew = reward_of(choice, target)
                delta = rew - baseline
                if arm == 'D':
                    delta = rng.permutation(delta)
                gdir = delta * (SLOPES[choice] - pi @ SLOPES) / TEMP
                baseline = .95 * baseline + .05 * float(rew.mean())
            gain = model.gain()
            gy = jac * gain[:, None]
            grad = gy @ gdir.astype(np.float32) / len(y)
            if md == 'local':
                grad = (el * delta[None, :]).mean(1)
                ref = float(np.sqrt(np.mean((gy @ gdir / len(y)) ** 2)) + 1e-12)
                grad = grad / (float(np.sqrt(np.mean(grad ** 2))) + 1e-12) * ref
            step += 1
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad * grad
            mh = m / (1 - beta1 ** step)
            vh = v / (1 - beta2 ** step)
            du = np.clip((lr * mh / (np.sqrt(vh) + eps)).astype(np.float32), -MAX_STEP, MAX_STEP)
            model.u = np.clip(model.u + du, np.log(LOW / model.g0), np.log(HIGH / model.g0))
            model.apply()
            if b % 4 == 0:
                print(json.dumps(dict(round=rnd, batch=b, mode=md,
                                      grad_rms=round(float(np.sqrt(np.mean(grad ** 2))), 6),
                                      grad_nonzero=int((grad != 0).sum()),
                                      gain=[round(float(gain.min()), 3), round(float(gain.max()), 3)],
                                      u_max=round(float(np.abs(model.u).max()), 4),
                                      y_nonempty=round(float(y[train['cls'][ids] != 'empty'].mean()), 3)),
                              ensure_ascii=False), flush=True)
        wall, cpu = time.perf_counter() - t0, time.process_time() - cpu0
        do_eval = (eval_every and (rnd % eval_every == 0 or rnd == rounds - 1))
        mdev = None
        if do_eval:
            ytr = predict(model, fr, train, mode) if rnd==rounds-1 else None
            ydev = predict(model, fr_dev, dev, mode)
            mt, mdev = (metrics(ytr, train) if ytr is not None else None), metrics(ydev, dev)
        history.append(dict(round=rnd, wall_seconds=wall, cpu_seconds=cpu, presentations=filled,
                            batch_size=batch, train=mt if do_eval else None, dev=mdev,
                            gain=dict(min=float(model.gain().min()), max=float(model.gain().max()),
                                      changed=int((model.u != 0).sum()))))
        (out / 'history.jsonl').write_text('\n'.join(json.dumps(h, ensure_ascii=False) for h in history), encoding='utf-8')
        overlap, total = save_model_npz(model, ancestors, out / f'epoch_{rnd:02d}.npz')
        np.savez(out / f'resume_{rnd:02d}.npz', u=model.u, m=m, v=v, step=step, baseline=baseline)
        if do_eval:
            print(json.dumps(dict(round=rnd, dev_eff=mdev['effective'], dev_dir=mdev['direction'],
                                  dev_empty=mdev['empty_turn'], macro=round(mdev['macro'], 4),
                                  wall=round(wall, 1)), ensure_ascii=False), flush=True)
            np.savez(out / f'dev_y_{rnd:02d}.npz', y=ydev)
        else:
            print(json.dumps(dict(round=rnd, wall=round(wall, 1), evaluated=False), ensure_ascii=False), flush=True)
    return history


def save_model_npz(model, ancestors, out):
    with np.load(ancestors, allow_pickle=False) as z:
        keys = list(zip(z['target'].tolist(), z['source'].tolist()))
        a_orig, a_gain = z['original'], z['gain']
    keep = {k: (o, g) for k, o, g in zip(keys, a_orig, a_gain)}
    overlap = 0
    for t, s, o, g in zip(model.tar.tolist(), model.src.tolist(), model.orig.tolist(), model.gain().tolist()):
        if (t, s) in keep:
            overlap += 1
        keep[(t, s)] = (o, g)
    tar = np.array([k[0] for k in keep], np.int32)
    src = np.array([k[1] for k in keep], np.int32)
    orig = np.array([v[0] for v in keep.values()], np.float32)
    gain = np.array([v[1] for v in keep.values()], np.float32)
    save_npz(out, source=src, target=tar, original=orig, gain=gain)
    check(out)
    return overlap, len(keep)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--arm', choices=['A', 'B', 'C', 'D', 'L'], default='A')
    p.add_argument('--base', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--ancestors', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--edges', type=Path, default=Path('runs/r40/edges/edges=to-dna02.npz'))
    p.add_argument('--seq', type=Path, default=Path('runs/r41/panel'))
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--batches', type=int, default=16)
    p.add_argument('--per-class', type=int, default=8)
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--pretrain', type=int, default=4)
    p.add_argument('--eval-every', type=int, default=1)
    a = p.parse_args()
    run(a.mode, a.arm, a.out, a.base, a.ancestors, a.edges, a.seq, a.seed, a.rounds,
        a.batches, a.per_class, a.lr, a.pretrain, a.eval_every)
