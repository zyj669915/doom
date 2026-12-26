"""R40 阶段一训练：只动 KCg-d -> MBON 的 1865 条已有突触增益。

参数化：g = g0 * exp(u)，u 初值 0，最终增益裁剪到 [0.04, 6]，每次更新 |Δu| <= 0.03。
读出固定为既有 DNa02 左右差与 SCALE，四个名义转向值各自裁剪到 [-15,15] 后求和。
推理只用 rgb/mask 与神经状态；标签只在动作锁定后进入反馈。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_static_fit import init, Batch  # noqa: E402
from static_enemy import SCALE, save_npz  # noqa: E402
from neural_guard import check  # noqa: E402

SLOPES = np.array([-1., 0., 1.], np.float32)   # 右 / 停 / 左
STOP_LOGIT = 0.8
TEMP = 1.2
LOW, HIGH = 0.04, 6.0
MAX_STEP = 0.03
BLOCK = 40


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_edges(path):
    z = np.load(path, allow_pickle=False)
    return (z['pos'].astype(np.int64), z['target'].astype(np.int32),
            z['source'].astype(np.int32), z['original'].astype(np.float32))


class Model:
    def __init__(self, base, edges_path):
        self.net, self.rt, self.dst, self.raw = init(Path(base))
        self.pos, self.tar, self.src, self.orig = load_edges(edges_path)
        self.E = len(self.pos)
        self.g0 = (self.net.W.data[self.pos] / self.raw.data[self.pos]).astype(np.float32)
        self.u = np.zeros(self.E, np.float32)
        self.apply()

    def gain(self):
        return self.g0 * np.exp(self.u)

    def apply(self):
        self.net.W.data[self.pos] = self.raw.data[self.pos] * self.gain()
        self.WT = Batch(self.net.W.T.tocsr())

    def forward(self, rgb, mask, proxy, jac=True, trace=False):
        net, rt, dst = self.net, self.rt, self.dst
        W = Batch(net.W)
        B = len(rgb)
        h = net.state(B)
        drive = net.drive(rgb, visible=mask)
        hist, slopes, turns = [], [], []
        el = np.zeros((self.E, B), np.float32) if trace else None
        for t in range(len(proxy)):
            pr = proxy[t]
            for j in range(5):
                h[rt.ridx] = pr
                hs = h[self.src].astype(np.float32)
                z = np.tanh(W @ h + drive)
                slopes.append(1 - z * z)
                h_next = (1 - net.alpha) * h + net.alpha * z
                if trace:
                    el *= 0.9
                    el += hs * (h_next[self.tar] - h[self.tar])
                hist.append(hs)
                h = h_next
            turns.append((h[dst[0]] - h[dst[1]]) * 15 / SCALE)
        act = np.stack(turns)
        y = np.clip(act, -15, 15).sum(0)
        self.last = h
        if not jac:
            return y, None, el
        v = np.zeros((net.n, B), np.float32)
        piece = np.zeros((self.E, B), np.float32)
        for j in range(len(hist) - 1, -1, -1):
            if j % 5 == 4:
                v[dst] += np.array([[15.], [-15.]]) / SCALE
            q = net.alpha * slopes[j] * v
            piece += q[self.tar] * hist[j] * self.orig[:, None]
            v = (1 - net.alpha) * v + self.WT @ q
            v[rt.ridx] = 0
        saturated = (np.abs(act) >= 15).any(0)
        if saturated.any():
            piece[:, saturated] = 0
        return y, piece, el

    def predict(self, data):
        ys = []
        for ids in range(0, len(data['rgb']), BLOCK):
            sl = slice(ids, ids + BLOCK)
            ys.append(self.forward(data['rgb'][sl], data['mask'][sl], data['proxy'][:, :, sl], jac=False)[0])
        return np.concatenate(ys)


def policy(y):
    return softmax((y[:, None] * SLOPES + np.array([0., STOP_LOGIT, 0.])) / TEMP, axis=1)


def reward_of(choice, target):
    hit = choice == target
    return np.where(hit, 1.0, np.where(choice == 1, -0.5, -1.0))


class Pool:
    def __init__(self, data, rng, per_class=8):
        self.rng = rng
        self.per = per_class
        self.classes = ('left', 'right', 'center', 'empty')
        self.index = {c: np.flatnonzero(data['cls'] == c) for c in self.classes}
        for c, v in self.index.items():
            if len(v) == 0:
                raise ValueError(f'缺少类别 {c}')
        self.order = {c: rng.permutation(v) for c, v in self.index.items()}
        self.cursor = {c: 0 for c in self.classes}

    def batch(self):
        ids = []
        self.shortfall = {}
        for c in self.classes:
            n = self.per
            v = self.index[c]
            if len(v) < n:
                # 类内样本不足以填满一批时，带放回补齐，保证批大小与配置一致（32 张）。
                ids.append(self.rng.choice(v, n, replace=True))
                self.shortfall[c] = int(n - len(v))
                continue
            if self.cursor[c] + n > len(self.order[c]):
                self.order[c] = self.rng.permutation(v)
                self.cursor[c] = 0
            ids.append(self.order[c][self.cursor[c]:self.cursor[c] + n])
            self.cursor[c] += n
        return np.concatenate(ids)


def metrics(y, data):
    lab = data['cls']
    bear = data['bearing']
    side = (lab == 'left') | (lab == 'right')
    left = lab == 'left'
    empty = lab == 'empty'
    center = lab == 'center'
    sign_ok = np.sign(y[side]) * np.sign(bear[side]) > 0
    eff = sign_ok & (np.abs(y[side]) >= .8)
    eff_full = np.zeros(len(y), bool)
    eff_full[side] = eff
    out = dict(n=int(len(y)), side=int(side.sum()),
               direction=dict(hit=int(sign_ok.sum()), n=int(side.sum())),
               effective=dict(hit=int(eff.sum()), n=int(side.sum())),
               left_eff=dict(hit=int(eff_full[left].sum()), n=int(left.sum())),
               right_eff=dict(hit=int(eff_full[lab == 'right'].sum()), n=int((lab == 'right').sum())),
               empty_turn=dict(hit=int((np.abs(y[empty]) >= .8).sum()), n=int(empty.sum())),
               center_turn=dict(hit=int((np.abs(y[center]) >= .8).sum()), n=int(center.sum())) if center.any() else None)
    if side.any():
        out['corr'] = float(np.corrcoef(y[side], bear[side])[0, 1])
    rates = [eff_full[left].mean() if left.any() else np.nan,
             eff_full[lab == 'right'].mean() if (lab == 'right').any() else np.nan,
             (np.abs(y[empty]) < .8).mean() if empty.any() else np.nan]
    if center.any():
        rates.append((np.abs(y[center]) < .8).mean())
    out['macro'] = float(np.nanmean(rates))
    return out


def save_model(model, ancestors, out):
    """祖先条目原样保留；本阶段边集若与祖先重叠，以本阶段最终增益覆盖（同一条突触只有一份）。"""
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


def run_arm(base, ancestors, edges, data_dir, out, arm, seed, rounds, batches, per_class, lr, pretrain):
    out.mkdir(parents=True, exist_ok=False)
    model = Model(base, edges)
    train = dict(np.load(Path(data_dir) / 'train.npz'))
    dev = dict(np.load(Path(data_dir) / 'dev.npz'))
    train['rgb'] = np.clip(train['rgb'], 0, 1)
    dev['rgb'] = np.clip(dev['rgb'], 0, 1)
    rng = np.random.default_rng(seed)
    pool = Pool(train, rng, per_class)
    batch_size = len(pool.batch())
    if batch_size != per_class * 4:
        raise ValueError(f'批大小 {batch_size} 与配置 {per_class * 4} 不一致')
    cfg = dict(arm=arm, seed=seed, rounds=rounds, batches=batches,
               presentations_per_round=batches * batch_size, batch=batch_size,
               per_class=per_class, class_counts={c: int(len(pool.index[c])) for c in pool.classes},
               lr=lr,
               base=str(base), ancestors=str(ancestors), edges=str(edges), data=str(data_dir),
               parameterisation='g=g0*exp(u)', clip_gain=[LOW, HIGH], max_du=MAX_STEP,
               pretrain_rounds=pretrain, edges_sha256=sha(edges), data_sha256=sha(Path(data_dir) / 'train.npz'))
    (out / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
    m = np.zeros(model.E, np.float32)
    v = np.zeros(model.E, np.float32)
    beta1, beta2, eps = .9, .999, 1e-8
    step, baseline, filled = 0, 0.0, 0
    history = []
    for rnd in range(rounds):
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        for b in range(batches):
            ids = pool.batch()
            filled += len(ids)
            rgb, mask = train['rgb'][ids], train['mask'][ids]
            proxy = train['proxy'][:, :, ids]
            y, jac, el = model.forward(rgb, mask, proxy, trace=(arm == 'L'))
            target = train['action'][ids].astype(np.int64)
            pi = policy(y)
            supervised = arm == 'A' or (arm in ('C', 'D', 'L') and rnd < pretrain)
            mode = 'supervised' if supervised else ('local' if arm == 'L' else 'reward')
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
            if mode == 'local':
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
                kc = float(np.abs(model.last[model.src]).mean())
                mb = float(np.abs(model.last[model.tar]).mean())
                kc_std = float(np.abs(model.last[model.src]).std(axis=1).mean())
                print(json.dumps(dict(round=rnd, batch=b, mode=mode,
                                      kc_abs=round(kc, 5), kc_std=round(kc_std, 5), mbon_abs=round(mb, 5),
                                      grad_rms=round(float(np.sqrt(np.mean(grad ** 2))), 6),
                                      grad_nonzero=int((grad != 0).sum()),
                                      gain=[round(float(gain.min()), 3), round(float(gain.max()), 3)],
                                      u_max=round(float(np.abs(model.u).max()), 4),
                                      y_side=round(float(y[train['cls'][ids] != 'empty'].mean()), 3)),
                                  ensure_ascii=False), flush=True)
        wall, cpu = time.perf_counter() - t0, time.process_time() - cpu0
        mt, md = metrics(model.predict(train), train), metrics(model.predict(dev), dev)
        greedy = float(np.mean(np.abs(SLOPES[policy(y).argmax(1)] - y)))
        history.append(dict(round=rnd, wall_seconds=wall, cpu_seconds=cpu, presentations=filled,
                            batch_size=batch_size, class_counts=cfg['class_counts'],
                            train=mt, dev=md, greedy_residual=greedy,
                            gain=dict(min=float(model.gain().min()), max=float(model.gain().max()),
                                      changed=int((model.u != 0).sum())),
                            at_bound=float(np.mean((model.gain() <= LOW + 1e-6) | (model.gain() >= HIGH - 1e-6)))))
        (out / 'history.jsonl').write_text('\n'.join(json.dumps(h, ensure_ascii=False) for h in history), encoding='utf-8')
        overlap, total = save_model(model, ancestors, out / f'epoch_{rnd:02d}.npz')
        history[-1]['checkpoint'] = dict(overlap_with_ancestors=overlap, entries=total)
        np.savez(out / f'resume_{rnd:02d}.npz', u=model.u, m=m, v=v, step=step, baseline=baseline,
                 cursor=np.array([pool.cursor[c] for c in pool.classes]),
                 order=np.concatenate([pool.order[c] for c in pool.classes]))
        print(json.dumps(dict(round=rnd, dev_eff=md['effective'], dev_dir=md['direction'],
                              dev_empty=md['empty_turn'], dev_center=md['center_turn'],
                              macro=round(md['macro'], 4), wall=round(wall, 1)), ensure_ascii=False), flush=True)
    return history


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--base', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--ancestors', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--edges', type=Path, default=Path('runs/r40/edges/edges.npz'))
    p.add_argument('--data', type=Path, default=Path('runs/r40/data'))
    p.add_argument('--arm', choices=['A', 'B', 'C', 'D', 'L'], default='A')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--batches', type=int, default=16)
    p.add_argument('--per-class', type=int, default=8)
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--pretrain', type=int, default=4)
    a = p.parse_args()
    run_arm(a.base, a.ancestors, a.edges, a.data, a.out, a.arm, a.seed, a.rounds, a.batches,
            a.per_class, a.lr, a.pretrain)
