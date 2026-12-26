"""扩大原图覆盖、训练内地图类别平衡及父权重正则；不使用开发标签优化。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','6')
import json,time,traceback,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from r41_fast import Fast,Kernel
from r46_probe import prepare
from r44_vision import checked
from r55_real_enemy import frames,targets,metrics,digest
PARENT=Path('runs/r54/sup.npz')
EDGES=Path('runs/r55-real-enemy-attempt2/edges.npz')
OUT=Path('runs/r55-generalize-v1')
ROUNDS=12
REG=.001

def emit(stage,**kw):
    r=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),**kw)
    print(json.dumps(r,ensure_ascii=False),flush=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (OUT/'status.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')

def batches(tag,n):
    for i in range(0,n,32):
        with np.load(OUT/f'{tag}_{i//32}.npz',allow_pickle=False) as z:
            yield (z['a'],z['b'],z['mask'])

def pred(m,tag,n):
    return np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in batches(tag,n)])

def cache(m,rows,tag):
    if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
    assert len(rows)%32==0
    for i in range(0,len(rows),32):
        a,b,mask=prepare(m,frames(rows[i:i+32]))
        np.savez(OUT/f'{tag}_{i//32}.npz',a=a,b=b,mask=mask)
        emit('sensory_cached',split=tag,batch=i//32)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    tr=json.loads(Path('runs/r48/train.json').read_text(encoding='utf-8'))
    dv=json.loads(Path('runs/r48/dev.json').read_text(encoding='utf-8'))
    for key in ['m','path','hash']:assert not {r[key] for r in tr}&{r[key] for r in dv}
    assert len({r['hash'] for r in tr+dv})==len(tr)+len(dv)
    side=[r for r in tr if r['cls']=='side']
    assert tr[:len(side)]==side
    assert all(side[i]['bearing']>0 and side[i+1]['bearing']<0 for i in range(0,len(side),2))
    # 每类同权；类内各地图同权；避免640张侧图淹没64张负例。
    counts=Counter((r['cls'],r['m']) for r in tr)
    maps={c:len({r['m'] for r in tr if r['cls']==c}) for c in ['side','center','empty']}
    w=np.array([1/(3*maps[r['cls']]*counts[r['cls'],r['m']]) for r in tr])
    assert np.isclose(w.sum(),1.)
    t=targets(tr)*1.55
    shuffle=t.copy()
    flips=np.tile([1.,-1.],len(side)//4)
    flips=np.random.default_rng(5502).permutation(flips)
    shuffle[:len(side)]*=np.repeat(flips,2)
    np.savez(OUT/'offline_targets.npz',supervised=t,shuffle=shuffle,weights=w)
    (OUT/'split.json').write_text(json.dumps(dict(train=tr,dev=dv,notice='完整历史开发集，非新盲测；不参与优化'),ensure_ascii=False),encoding='utf-8')
    emit('started',pid=os.getpid(),train_n=len(tr),dev_n=len(dv),rounds=ROUNDS,regularization=REG,relative_bounds=[.5,2.],trust_step=.1,parent_sha256=digest(PARENT),edges_sha256=digest(EDGES),notice='覆盖/平衡/正则联合修订，不能单独归因；两组同算法同上限')
    m=Fast(PARENT,EDGES)
    cache(m,tr,'train');cache(m,dv,'dev')
    fy=pred(m,'train',len(tr));fd=pred(m,'dev',len(dv))
    np.save(OUT/'frozen_train.npy',fy);np.save(OUT/'frozen_dev.npy',fd)
    results={'frozen':dict(train=metrics(fy,tr),dev=metrics(fd,dv))}
    oldsplit=json.loads(Path('runs/r55-real-enemy-attempt2/split.json').read_text(encoding='utf-8'))
    dev_index={r['hash']:i for i,r in enumerate(dv)}
    ix=[dev_index[r['hash']] for r in oldsplit['dev']]
    results['frozen']['original_dev_subset']=metrics(fd[ix],oldsplit['dev'])
    del m
    for arm,target in [('sup',t),('shuffle',shuffle)]:
        m=Fast(PARENT,EDGES)
        lo=np.maximum(np.log(.5),np.minimum(0.,np.log(.040001/m.g0)))
        hi=np.minimum(np.log(2.),np.maximum(0.,np.log(5.99999/m.g0)))
        assert (lo<=0).all() and (hi>=0).all()
        history=[]
        for epoch in range(1,ROUNDS+1):
            yy=[];jj=[]
            for c in batches('train',len(tr)):
                y,j,_=m.calc(c,np.arange(32),jac=True)
                yy.append(y);jj.append((j*m.gain()[:,None]).T)
            y=np.concatenate(yy).astype(float);j=np.vstack(jj).astype(float)
            old=m.u.copy();res=y-target
            loss=float(w@(res**2)+REG*(old@old))
            assert np.isfinite(j).all() and np.isfinite(loss)
            def objective(d):
                r=res+j@d;u=old+d
                return .5*(w@(r*r)+REG*(u@u)),j.T@(w*r)+REG*u
            lower=np.maximum(-.1,lo-old);upper=np.minimum(.1,hi-old)
            fit=minimize(objective,np.zeros(m.E),jac=True,method='L-BFGS-B',bounds=list(zip(lower,upper)),options=dict(maxiter=200,ftol=1e-11))
            accepted=False;trials=[]
            for scale in [1.,.5,.25,.125]:
                m.u=np.clip(old+scale*fit.x,lo,hi).astype('f');m.apply()
                actual=pred(m,'train',len(tr))
                after=float(w@((actual-target)**2)+REG*(m.u@m.u))
                trials.append(dict(scale=scale,objective=after))
                if np.isfinite(after) and after<loss-1e-7:
                    accepted=True;break
            if not accepted:m.u=old;m.apply();actual=y;after=loss
            rec=dict(epoch=epoch,objective_before=loss,objective_after=after,weighted_mse=float(w@((actual-target)**2)),accepted=accepted,trials=trials,train=metrics(actual,tr))
            history.append(rec);emit('training_round',arm=arm,**rec)
            if not accepted:break
        audit=checked(m,PARENT,OUT/f'{arm}.npz',m.u.copy())
        (OUT/f'{arm}_history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
        del m
        m=Fast(OUT/f'{arm}.npz',EDGES)
        ty=pred(m,'train',len(tr));dy=pred(m,'dev',len(dv))
        np.save(OUT/f'{arm}_train.npy',ty);np.save(OUT/f'{arm}_dev.npy',dy)
        results[arm]=dict(train=metrics(ty,tr),dev=metrics(dy,dv),original_dev_subset=metrics(dy[ix],oldsplit['dev']),audit=audit,rounds=len(history))
        (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('full_brain_evaluation',arm=arm,**results[arm]);del m
    emit('completed',results=results,notice='单种子、历史开发地图、非独立盲测；无闭环或射击验收')

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():emit('failed',traceback=traceback.format_exc())
        raise
