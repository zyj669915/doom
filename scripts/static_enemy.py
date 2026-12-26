"""Single-camera static enemy experiment. Only scoring and training use geometry."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
from PIL import Image
from probe_visual_target import (ColourConnectome, EXPERIMENTS, arena, read_json,
                                 await_closed_engine, visible_vizdoom_processes, contrast_input)
from probe_static_position import groups
from static_turn_runtime import StaticTurnRuntime, apply_checkpoint
from train_static_refinement import save_json, save_npz, load_npz, fit_increment
from r18_acceptance import NEURAL_SUBSTEPS

SCALE = read_json(EXPERIMENTS/'r20_turn_benchmark.json')['calibrated_turn_scale']


@contextmanager
def scene(path, enemy, panel=False):
    lock = EXPERIMENTS/'r17_vizdoom_run.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        if visible_vizdoom_processes():
            raise RuntimeError('ViZDoom already running')
        layout = arena.Layout('enemy', 2525, 0, target=panel, dormant_enemy=enemy)
        game = arena.Arena(layout, path)
        try:
            yield game
        finally:
            game.close()
            await_closed_engine()
    finally:
        lock.unlink()


def capture(out):
    frames, angles = [], []
    for enemy in (None, (208, 0)):
        with scene(out/str(len(frames)), enemy) as game:
            for angle in ([0] if enemy is None else [0, *[s*i for i in (2,4,6,8,10,12,15,18,21,24) for s in (-1,1)]]):
                game.turn_to(-angle, tol=.05)
                game.settle()
                frame = game.frame()
                Image.fromarray(frame).save(out/f'{len(frames)}.png')
                frames.append(frame)
                angles.append(float(arena.wrap(-game.pose()[2])))
                print(angle, angles[-1], frame.min(), frame.max())
                fov = game.camera()[5]
    save_npz(out/'data.npz', frames=frames, angles=angles, fov=fov)



def project(net, frame, fov):
    return arena.project_views(net.directions, [(frame, np.array([0,0,0,0,0,fov]))], 0)


def features(net, rt, dst, w, rgb, mask, steps):
    # Retain the leaky integration of both outputs. Freeze upstream feedback.
    h = net.state(len(rgb))
    drive = net.drive(rgb, visible=mask)
    lum = contrast_input(rgb, mask)
    g = np.repeat(rt.grey, len(rgb), axis=1)
    neutral = rt.grey.copy()
    jac = np.zeros((len(rgb), len(w.data)))
    hist = []
    for _ in range(steps):
        g = rt._advance(g, lum)
        neutral = rt._advance(neutral, np.full_like(lum[:1], .5))
        proxy = np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx] = proxy
            z = np.tanh(net.W @ h + drive)
            jac *= 1 - net.alpha
            jac += net.alpha * (1-z[dst[w.row]]**2).T * h[w.col].T * w.data * (1-2*w.row) / SCALE
            h = (1-net.alpha)*h + net.alpha*z
        hist.append(((h[dst[0]]-h[dst[1]])/SCALE, jac.copy()))
    return hist


def train(out, data, steps):
    net = ColourConnectome()
    rt = StaticTurnRuntime(net, SCALE)
    ids = groups(net, rt)
    dst = ids['DNa02']
    w = net.W[dst].tocoo()
    keep = np.isin(w.col, np.r_[ids['central'], ids['VP']])
    from scipy.sparse import coo_matrix
    w = coo_matrix((w.data[keep], (w.row[keep],w.col[keep])), shape=w.shape)
    with np.load(data) as z:
        rgb, mask = map(np.stack, zip(*(project(net,f,z['fov']) for f in z['frames'])))
        angles = z['angles'].round().astype(int)
    cases = [dict(background='plain', angle=int(a) if i else None,
                  split='held' if abs(a) in (6,12,21) else 'train') for i,a in enumerate(angles)]
    print('edges', len(w.data), 'alpha',net.alpha)
    parts = []
    for i in range(0,len(rgb),6):
        parts.append(features(net,rt,dst,w,rgb[i:i+6],mask[i:i+6],steps))
        print('batch',i)
    turns, jacobians, samples = [], [], []
    for t in range(steps):
        if t+1 not in (1,2,3,4,5,8,12,steps):
            continue
        turn,jac = [np.concatenate(v) for v in zip(*(part[t] for part in parts))]
        turns.append(turn)
        jacobians.append(jac)
        for c in cases:
            # fit_increment divides by 60. Limit speed demands away from center.
            a = c['angle']
            samples.append(dict(c, background=str(t+1), angle=None if a is None else
                                float(8*np.tanh(a/8))))
        save_npz(out/f'features{t+1}.npz', turn=turn, jac=jac)
        gain, info = fit_increment(jac,turn,np.ones(len(w.data)),cases,pair_weight=.2,ridge=1e-10)
        print(t+1, 'baseline', turn.round(3), 'fit',np.round(info['proxy_turn'],3))
        save_npz(out/f'edges{t+1}.npz', target=dst[w.row], source=w.col, original=w.data,gain=gain)
        save_json(out/f'fit{t+1}.json',dict(cases=cases,baseline=turn.tolist(),fit=info))
    gain, info = fit_increment(np.concatenate(jacobians), np.concatenate(turns),
                               np.ones(len(w.data)), samples, center_weight=80,
                               pair_weight=.5, ridge=1e-9)
    save_npz(out/'joint.npz', target=dst[w.row], source=w.col, original=w.data,gain=gain)
    save_json(out/'joint.json',dict(cases=cases, samples=samples, fit=info,
                                   approximation='Frozen upstream, retained output leak'))



def refine(out, data):
    """Emphasize late small-angle corrections using the same training set."""
    base = load_npz(data/'joint.npz')
    meta = read_json(data/'joint.json')
    cases = meta['cases']
    samples, turns, jac = [], [], []
    for step in (1,2,3,4,5,8,12,16):
        frozen = load_npz(data/f'features{step}.npz')
        for i,c in enumerate(cases):
            a = c['angle']
            for k in range(12 if abs(a or 0)==2 and step>=4 else 1):
                samples.append(dict(c,background=f'{step}-{k}', angle=None if a is None
                                    else float(8*np.tanh(a/8))))
                turns.append(frozen['turn'][i])
                jac.append(frozen['jac'][i])
    base['gain'], info = fit_increment(np.stack(jac),np.array(turns),np.ones(len(base['gain'])),
                                       samples,center_weight=120,pair_weight=1,ridge=1e-9)
    save_npz(out/'fine.npz',**base)
    save_json(out/'fit.json',dict(samples=samples,fit=info))


def replay(out, checkpoint, data):
    """Independent fixed-image trials, no actuator or camera movement."""
    net = ColourConnectome()
    apply_checkpoint(net,checkpoint)
    rt = StaticTurnRuntime(net,SCALE)
    frames = load_npz(data)
    rows = []
    for i, (frame, angle) in enumerate(zip(frames['frames'], frames['angles'])):
        if i and round(abs(angle)) not in (0,6,12,21):
            continue
        rgb, mask = project(net,frame,frames['fov'])
        rt.reset()
        turns = [rt.step(rgb,mask)['turn'] for _ in range(8)]
        rows.append(dict(angle=float(angle) if i else None,turns=turns))
        print(i,angle,np.round(turns,4))
    save_json(out/'report.json',dict(checkpoint=str(checkpoint),rows=rows))


def diagnose(out, checkpoint):
    """Same R24 weights and fixed pose, cross target appearance with camera coverage."""
    net = ColourConnectome()
    apply_checkpoint(net,checkpoint)
    rt = StaticTurnRuntime(net,SCALE)
    rows = []
    for name, enemy in [('panel',None), ('enemy',(208,0))]:
        with scene(out/name,enemy,panel=name=='panel') as game:
            for angle in (-12,0,12):
                game.turn_to(-angle,tol=.05)
                game.settle()
                initial = float(arena.wrap(-game.pose()[2]))
                single = project(net,game.frame(),game.camera()[5])
                rgb, stats = arena.sweep(game,net.directions)
                for view, (x, mask) in [('front',single),('sweep',(rgb,np.asarray(stats['visible_mask'],bool)))]:
                    rt.reset()
                    turns = [rt.step(x,mask)['turn'] for _ in range(8)]
                    rows.append(dict(target=name,view=view,error=initial,turns=turns))
                    print(name,view,initial,np.round(turns,3))
                    save_json(out/'report.json',dict(checkpoint=str(checkpoint),rows=rows))


def test(out, checkpoint, steps, distance, reset, starts):
    net = ColourConnectome()
    if checkpoint:
        apply_checkpoint(net,checkpoint)
    rt = StaticTurnRuntime(net,SCALE)
    trials = []
    for enemy, trial_angles in [((48+distance,0), starts), (None,[0])]:
        with scene(out/str(len(trials)),enemy) as game:
            for start in trial_angles:
                game.turn_to(-start,tol=.05)
                game.settle()
                game.pending_yaw = 0.
                rt.reset()
                rows = []
                for i in range(steps):
                    frame = game.frame()
                    rgb, mask = project(net,frame,game.camera()[5])
                    if reset:
                        rt.reset()
                    for _ in range(reset or 1):
                        turn = rt.step(rgb,mask)['turn']
                    before = game.pose()[2]
                    game.act(np.array([turn,0]))
                    after = game.pose()[2]
                    rows.append(dict(step=i, error_before=float(arena.wrap(-before)),
                                     error_after=float(arena.wrap(-after)),turn=turn,
                                     dyaw=float(arena.wrap(after-before))))
                errors = [r['error_after'] for r in rows]
                held = len(rows)>=5 and max(map(abs,errors[-5:]))<=2
                trials.append(dict(enemy=enemy,start=start,rows=rows,held=held))
                print(enemy,start,held,np.round(errors,2))
                save_json(out/'report.json',dict(checkpoint=str(checkpoint),reset=reset,trials=trials,
                          steps=steps,starts=starts,distance=distance,complete=len(trials)==len(starts)+1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['capture','train','refine','test','diagnose','replay'])
    p.add_argument('out', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--steps', type=int)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--distance',type=int,default=160)
    p.add_argument('--starts',type=int,nargs='+',default=[-12,12,0,-6,6,-21,21])
    p.add_argument('--reset',type=int,default=0)
    args = p.parse_args()
    if args.mode in ('train','refine','replay') and not args.data:
        p.error('missing --data')
    if args.mode in ('diagnose','replay') and not args.checkpoint:
        p.error('missing --checkpoint')
    if args.steps is None:
        args.steps = 16 if args.mode=='train' else 40
    if args.steps < 1 or args.reset < 0 or not 64 <= args.distance <= 300:
        p.error('Require positive steps, nonnegative reset and distance 64..300')
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == 'capture':
        capture(args.out)
    elif args.mode == 'train':
        train(args.out,args.data,args.steps)

    elif args.mode == 'replay':
        replay(args.out,args.checkpoint,args.data)
    elif args.mode == 'refine':
        refine(args.out,args.data)
    elif args.mode == 'diagnose':
        diagnose(args.out,args.checkpoint)
    else:
        test(args.out,args.checkpoint,args.steps,args.distance,args.reset,args.starts)
