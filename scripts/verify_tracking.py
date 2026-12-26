"""Verify all R30 trajectories and produce an aggregate only for an audited run."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from track_exam import suite,assess,read_json,save_json
from tracker import VISION,BRAIN,feature,load_npz


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(folder):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    policy=None
    tables={}
    error=[]
    locks=correct=actions=misses=0
    negatives=[]
    for name,case in suite().items():
        source=folder/name
        doc=read_json(source/'report.json')
        if policy is None:
            policy=doc['policy']
        assert doc['policy']==policy and doc['case']==case
        rows=doc['rows']
        frames=load_npz(source/'frames.npz')['frames']
        assert frames.shape==(len(rows)+1,240,320,3) and len(rows)==case['steps']
        assert frames.dtype==np.uint8
        result=assess(rows,case)
        assert doc['summary']==result
        tables[name]=result
        target=result['target']
        if target:
            assert (abs(rows[0]['before']['actors'][target]['error'])>60)==(name in ('scanLeft','scanRight'))
            ys=[r['after']['actors'][target]['y'] for r in rows]
            assert np.min(np.diff(ys))<0<np.max(np.diff(ys)),name
        else:
            negatives.append(name)
        for i,r in enumerate(rows):
            if i:
                assert rows[i-1]['after']==r['before']
            assert r['after']['tic']-r['before']['tic']>=5
            d=r['decision']
            assert np.isfinite(d['command']) and abs(d['command'])<=1
            assert (d['mode']=='track')==(d['pick'] is not None)
            if d['mode']=='track':
                v=feature(d['pick']['bearing'],d['velocity'],d['motor'])
                assert abs(float(np.clip(np.dot(policy['weights'],v),-11,11)/15)-d['command'])<1e-6
                locks+=1
                correct+=int(d['pick']['kind']==(case.get('second') if target=='R30Second' else case['kind']))
            if d['mode'] not in ('track','search'):
                assert d['command']==0
            if target and result['acquired'] and i+1>=result['acquired']:
                error.append(abs(r['after']['actors'][target]['error']))
                misses+=int(d['mode']!='track')
        actions+=len(rows)
    assert not any(not s['passed'] for s in tables.values())
    assert len(tables)==26 and len(negatives)==4
    e=np.array(error)
    info=dict(trials=len(tables),actions=actions,frames=actions+len(tables),locks=locks,
              correct_species=correct,tracked_steps=len(e),track_misses=misses,
              within3=int(sum(e<=3)),within2=int(sum(e<=2)),mean=float(e.mean()),
              p95=float(np.percentile(e,95)),peak=float(max(e)),
              max_final5=max(s.get('last5',0) for s in tables.values()),
              false_locks=sum(s['false_lock'] for s in tables.values()),
              friend_locks=sum(s['friend_lock'] for s in tables.values()))
    paths=[BRAIN,VISION/'vision.npz',Path(policy['contrast'])]
    info['hashes']={str(p):digest(p) for p in paths}
    save_json(folder/'verified.json',dict(stats=info,cases=tables,policy=policy,
        reports={k:digest(folder/k/'report.json') for k in tables}))
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    verify(p.parse_args().folder)
