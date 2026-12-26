"""真实怪物原图脑内训练：原有边正增益、冻结与乱标签对照、全脑复算。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','6')
import json,time,hashlib,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from r41_fast import Fast,Kernel
from r46_probe import prepare
from r44_vision import checked

OUT=Path('runs/r55-real-enemy-attempt2')
PARENT=Path('runs/r54/sup.npz')
START=time.time()

def emit(stage,**kw):
    rec=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),elapsed=round(time.time()-START,1),**kw)
    text=json.dumps(rec,ensure_ascii=False)
    print(text,flush=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(text+'\n')
    (OUT/'status.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def choose(rows,pairs,negative,rng):
    side=[r for r in rows if r['cls']=='side']
    assert len(side)%2==0
    paired=[side[i:i+2] for i in range(0,len(side),2)]
    assert all(p[0]['bearing']>0 and p[1]['bearing']<0 for p in paired)
    # 先随机打散，再轮流跨地图选对，避免只取清单开头。
    order=rng.permutation(len(paired));groups={}
    for i in order:groups.setdefault(paired[i][0]['m'],[]).append(paired[i])
    selected=[]
    while len(selected)<pairs:
        for m in sorted(groups):
            if groups[m] and len(selected)<pairs:selected.append(groups[m].pop())
    result=[r for p in selected for r in p]
    for cls in ['center','empty']:
        pool=[r for r in rows if r['cls']==cls]
        result.extend(pool[i] for i in rng.permutation(len(pool))[:negative])
    return result

def targets(rows):return np.array([np.sign(r['bearing']) if r['cls']=='side' else 0 for r in rows])

def metrics(y,rows):
    t=targets(rows);a=np.where(abs(y)>=.8,np.sign(y),0);s=t!=0
    result=dict(n=len(y),correct=int(sum(a==t)),side=int(sum(s)),direction=int(sum(y[s]*t[s]>0)),effective=int(sum(a[s]==t[s])),wrong=int(sum(a[s]==-t[s])))
    for name,mask in [('left',t>0),('right',t<0),('center',np.array([r['cls']=='center' for r in rows])),('empty',np.array([r['cls']=='empty' for r in rows]))]:
        result[name]=dict(n=int(sum(mask)),correct=int(sum(a[mask]==t[mask])),turn=int(sum(a[mask]!=0)))
    result['both']=int(sum((a[s][::2]==1)&(a[s][1::2]==-1)))
    return result

def frames(rows):
    ims=[]
    for r in rows:
        # 历史 rgb 缓存是复眼投影而非原始截图；必须从录像取原始 RGB。
        with np.load(Path(r['path']).with_suffix('.npz'),allow_pickle=False) as z:im=z['frames'][r['idx']]
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['hash']
        assert im.shape==(240,320,3)
        ims.append(im)
    return ims

def cache(m,rows,tag):
    caches=[]
    if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
    for i in range(0,len(rows),32):
        a,b,mask=prepare(m,frames(rows[i:i+32]))
        np.savez(OUT/f'{tag}_sensory_{i//32}.npz',a=a,b=b,mask=mask)
        caches.append((a,b,mask))
        emit('sensory_cached',split=tag,batch=i//32)
    return caches

def predict(m,caches):
    return np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in caches])

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    emit('started',pid=os.getpid(),parent=str(PARENT),parent_sha256=digest(PARENT),task='无提示真实怪物静态定向；不含射击或动态记忆')
    rng=np.random.default_rng(5501)
    tr,dv=[choose(json.loads(Path(f'runs/r48/{tag}.json').read_text()),n,n,rng) for tag,n in [('train',16),('dev',8)]]
    assert len(tr)==64 and len(dv)==32
    for key in ['m','path','hash']:assert not {r[key] for r in tr}&{r[key] for r in dv}
    assert len({r['hash'] for r in tr+dv})==96
    (OUT/'split.json').write_text(json.dumps(dict(train=tr,dev=dv,seed=5501,notice='历史开发地图子集，不是新盲测'),ensure_ascii=False,indent=2),encoding='utf-8')
    # 合并既有视觉候选边与运动入边；索引/原始符号全部由既有载入审计复核。
    eds=[dict(np.load(p,allow_pickle=False)) for p in ['runs/r48/quota_edges.npz','runs/r40/edges/edges=to-dna02.npz']]
    keys=['pos','target','source','original']
    merged={k:np.concatenate([e[k] for e in eds]) for k in keys}
    _,ix=np.unique(merged['pos'],return_index=True);ix=np.sort(ix)
    np.savez(OUT/'edges.npz',**{k:v[ix] for k,v in merged.items()})
    emit('loading_full_brain',edges=len(ix))
    m=Fast(PARENT,OUT/'edges.npz')
    assert np.shares_memory(m.W.W.data,m.net.W.data)
    assert (m.g0>0).all()
    emit('brain_loaded',edges=m.E,upstream=int(sum(~np.isin(m.tar,m.dst))))
    dc=cache(m,dv,'dev');base=predict(m,dc)
    np.save(OUT/'frozen_dev.npy',base)
    results={'frozen':dict(dev=metrics(base,dv))}
    emit('frozen_baseline',**results['frozen'])
    tc=cache(m,tr,'train');ys=[];js=[]
    for i,c in enumerate(tc):
        y,j,_=m.calc(c,np.arange(32),jac=True)
        ys.append(y);js.append((j*m.g0[:,None]).T)
        np.savez(OUT/f'train_jac_{i}.npz',y=y,j=js[-1])
        emit('train_full_recurrent_gradient',batch=i)
    y=np.concatenate(ys).astype(float);x=np.vstack(js).astype(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # 有限差分核验当前父权重处的完整递归导数，而非仅末端局部迹。
    direction=np.sign(x[0]).astype('f');eps=.001
    m.u=eps*direction;m.apply();plus=m.calc(tc[0],np.arange(32),jac=False)[0]
    m.u=-eps*direction;m.apply();minus=m.calc(tc[0],np.arange(32),jac=False)[0]
    m.u=np.zeros(m.E,'f');m.apply()
    fd=(plus-minus)/(2*eps);expected=x[:32]@direction
    rel=float(np.linalg.norm(fd-expected)/(np.linalg.norm(expected)+1e-8))
    emit('gradient_check',relative_error=rel)
    assert rel<.05
    results['frozen']['train']=metrics(y,tr)
    t=targets(tr)*1.55
    shuffled=t.copy();shuffled[:32]*=np.repeat(np.random.default_rng(5501).permutation(np.tile([1,-1],8)),2)
    np.savez(OUT/'offline_targets.npz',supervised=t,shuffle=shuffled)
    # 两组固定同一优化预算/边界，不通过开发集挑选超参数。
    for name,target in [('sup',t),('shuffle',shuffled)]:
        def objective(v):
            r=y+x@v-target
            return .5*(r@r+1.2*(v@v)),x.T@r+1.2*v
        fit=minimize(objective,np.zeros(m.E),jac=True,method='L-BFGS-B',bounds=[(-.35,.45)]*m.E,options=dict(maxiter=250,ftol=1e-10))
        u=np.log1p(fit.x).astype('f')
        audit=checked(m,PARENT,OUT/(name+'.npz'),u)
        emit('checkpoint_saved',arm=name,audit=audit,optimizer_success=bool(fit.success),iterations=int(fit.nit),optimizer_message=str(fit.message))
        # 使用独立新建网络重载已保存检查点，所有成绩来自完整脑网。
        del m
        m=Fast(OUT/(name+'.npz'),OUT/'edges.npz')
        train_y=predict(m,tc);dev_y=predict(m,dc)
        np.save(OUT/(name+'_train.npy'),train_y);np.save(OUT/(name+'_dev.npy'),dev_y)
        results[name]=dict(train=metrics(train_y,tr),dev=metrics(dev_y,dv),audit=audit,relative_gain_bounds=[float(np.exp(u).min()),float(np.exp(u).max())])
        (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('full_brain_evaluation',arm=name,**results[name])
        del m
        m=Fast(PARENT,OUT/'edges.npz')
    emit('completed',results=results,scope='真实原图静态开发实验；未进行动态闭环和射击；历史开发集，不是盲测')

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():emit('failed',traceback=traceback.format_exc())
        raise
