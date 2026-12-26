"""R30 closed-loop acceptance. Score the post-action world bearing, never feed it to the policy."""
from pathlib import Path
import argparse
import numpy as np
from tracker import Tracker,Sensor,read_json,save_npz,save_json
from tracking_world import arena,world,truth,ROSTER
from tracking_cases import act,suite


def assess(rows,case):
    names=[key for key in rows[0]['before']['actors'] if key!='R30Friend']
    if len(names)!=int(bool(case['kind']))+int(bool(case.get('second'))):
        raise ValueError('Missing actor')
    if case.get('ally','blue') and 'R30Friend' not in rows[0]['before']['actors']:
        raise ValueError('Missing friend')
    false_lock=locks=friend_lock=0
    target=None
    switches=0
    first=None
    for i,r in enumerate(rows):
        a=r['before']['actors']
        pick=r['decision']['pick']
        if not pick:
            continue
        locks+=1
        dist={k:abs(arena.wrap(pick['bearing']-o['error'])) for k,o in a.items()}
        nearest=min(dist,key=dist.get) if dist else None
        if nearest=='R30Friend' and dist[nearest]<10:
            friend_lock+=1
        if nearest not in names or dist[nearest]>6:
            false_lock+=1
        elif target is None:
            target=nearest
            first=i+1
        elif nearest!=target:
            switches+=1
    report=dict(locks=locks,false_lock=false_lock,friend_lock=friend_lock,first_lock=first,
                target=target,switches=switches)
    if not names:
        return dict(report,passed=locks==0)
    if target is None:
        return dict(report,passed=False)
    errors=np.abs([r['after']['actors'][target]['error'] for r in rows])
    acquired=next((i+1 for i,r in enumerate(rows) if i+1>=first and errors[i]<=2 and r['decision']['pick']),None)
    start=(acquired or len(rows))-1
    held=errors[start:]
    ratio=float(np.mean(held<=3))
    visible=float(np.mean([r['decision']['mode']=='track' for r in rows[start:]]))
    arc=np.array([r['after']['actors'][target]['bearing'] for r in rows])
    excursion=float(np.ptp(arc))
    limit=40 if abs(case.get('yaw',0))>60 else 12
    passed=(acquired is not None and acquired<=limit and ratio>=.90 and max(errors[-5:])<=2
            and visible>=.90 and not (false_lock or friend_lock or switches) and excursion>=10)
    return dict(report,passed=bool(passed),acquired=acquired,ratio=ratio,tracked=visible,
                last5=float(max(errors[-5:])),mean=float(held.mean()),excursion=excursion)


def run(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    sensor=Sensor()
    if args.parallel:
        from track_cpu import parallelize
        parallelize(sensor)
    policy=read_json(args.policy)
    cases=suite()
    for name in args.cases or cases:
        dest=out/name
        if (dest/'report.json').exists():
            assert read_json(dest/'report.json')['policy']==policy
            continue
        opts=cases[name].copy()
        steps=opts.pop('steps')
        ctrl=Tracker(sensor,policy)
        frames=[]
        rows=[]
        dyaw=0.
        with world(dest,**opts) as g:
            assert abs(g.camera()[5]-120)<1
            for _ in range(steps):
                frames.append(g.frame())
                decision=ctrl.step(frames[-1],dyaw)
                before=truth(g)
                act(g,decision['command'])
                after=truth(g)
                dyaw=float(arena.wrap(after['yaw']-before['yaw']))
                rows.append(dict(before=before,after=after,decision=decision,dyaw=dyaw))
            frames.append(g.frame())
        summary=assess(rows,cases[name])
        save_npz(dest/'frames.npz',frames=frames)
        save_json(dest/'report.json',dict(case=cases[name],policy=policy,summary=summary,rows=rows))
        print(name,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--policy',type=Path,default=Path('runs/r30-fit/policy.json'))
    p.add_argument('--cases',nargs='+',choices=suite())
    p.add_argument('--parallel',action='store_true')
    run(p.parse_args())

