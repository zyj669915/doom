"""Bounded train-response grouped existing-edge positive-gain pilot."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','6')
import json,time,traceback,hashlib
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
import vizdoom as v
from r41_fast import Fast,Kernel
from r46_probe import prepare
from r55_real_enemy import frames,metrics,targets,digest
from r44_vision import save_model_npz,apply_checkpoint
from types import SimpleNamespace

def checked(m,p,path,u):
    """Strict candidate-edge audit; report gain reconstruction roundoff separately."""
    m.u=u;m.apply();overlap,_=save_model_npz(m,p,path)
    def reload(q):
        obj=SimpleNamespace(W=m.raw.copy());apply_checkpoint(obj,q)
        assert np.array_equal(obj.W.indices,m.raw.indices)
        assert np.array_equal(obj.W.indptr,m.raw.indptr)
        assert (obj.W.data*m.raw.data>0).all()
        return obj.W.data
    actual=reload(path);parent=reload(p)
    np.testing.assert_allclose(actual,m.net.W.data,atol=0,rtol=2e-6)
    diff=np.flatnonzero(actual!=parent)
    assert np.isin(diff,m.pos).all(), 'Checkpoint changed a noncandidate edge'
    inactive=diff[~np.isin(diff,m.pos[u!=0])]
    if len(inactive):
        np.testing.assert_allclose(actual[inactive],parent[inactive],atol=0,rtol=2e-6)
    return dict(changed=len(diff),overlap=overlap,updated_gain_edges=int(sum(u!=0)),
        inactive_gain_roundoff_edges=len(inactive),inactive_gain_roundoff_max_abs=float(np.max(abs(actual[inactive]-parent[inactive]))) if len(inactive) else 0.)

OUT=Path('runs/r55-pathway-pilot-v3')
SRC=Path('runs/r55-real-enemy-attempt2')
PARENT=Path('runs/r54/sup.npz')
EDGES=SRC/'edges.npz'
START=time.monotonic(); BUDGET=1800; ROUNDS=4; REG=.002
# Existing shared ACTIVE file is preserved; auto-mode denied overwriting it.
ACTIVE=OUT/'ACTIVE.txt'
def save(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def emit(stage,**kw):
    r=dict(stage=stage,pid=os.getpid(),elapsed=round(time.monotonic()-START,3),**kw)
    print(json.dumps(r,ensure_ascii=False),flush=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    save('status.json',r)
def budget():
    if time.monotonic()-START>BUDGET:raise TimeoutError('1800 second budget')
def predict(m,caches):
    return np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in caches])
def jacobian(m,caches):
    ys=[];js=[]
    for i,c in enumerate(caches):
        budget();t=time.monotonic();y,j,_=m.calc(c,np.arange(32),jac=True)
        ys.append(y);js.append((j*m.gain()[:,None]).T)
        emit('jacobian_batch',batch=i,seconds=round(time.monotonic()-t,3))
    return np.concatenate(ys).astype(float),np.vstack(js).astype(float)
def caching(m,rows,tag):
    if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
    result=[]
    for i in range(0,len(rows),32):
        budget();c=prepare(m,frames(rows[i:i+32]));result.append(c)
        np.savez(OUT/f'{tag}_sensory_{i//32}.npz',a=c[0],b=c[1],mask=c[2])
    return result

def group_edges(m,j):
    # Unsupervised response shapes computed ONLY from train RGB Jacobian, not targets or dev.
    centered=j-j.mean(axis=0,keepdims=True)
    norms=np.linalg.norm(centered,axis=0)
    features=(centered/np.maximum(norms,1e-12)).T
    ids=np.full(m.E,-1,int);meta=[];offset=0
    strata=[('positive_readout',m.tar==m.dst[0],12),('negative_readout',m.tar==m.dst[1],12),('upstream_candidates',~np.isin(m.tar,m.dst),24)]
    for name,mask,k in strata:
        ix=np.flatnonzero(mask)
        centers,labels=kmeans2(features[ix],k,iter=30,minit='++',seed=5508)
        for label in np.unique(labels):
            edge=ix[labels==label];ids[edge]=offset
            meta.append(dict(id=offset,stratum=name,edges=len(edge),source_neurons=len(np.unique(m.src[edge])),
                train_centered_response_norm_mean=float(norms[edge].mean())))
            offset+=1
    assert (ids>=0).all()
    a=np.eye(offset)[ids]
    np.savez(OUT/'groups.npz',edge_group=ids,membership=a,train_full_jacobian=j,train_centered_norm=norms)
    save('groups.json',dict(rule='Within existing positive readout/negative readout/upstream strata, kmeans++ normalized mean-centered FULL train RGB response vectors; no target/dev use',seed=5508,groups=meta))
    return a

def live(checkpoint,arm):
    # RGB-only short native rollout; no object labels or ground-truth inputs.
    m=Fast(checkpoint,EDGES)
    if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
    pkg=Path(v.__file__).parent;root=OUT/('live_'+arm);root.mkdir()
    g=v.DoomGame();g.load_config(str(pkg/'scenarios/freedoom2.cfg'))
    g.set_doom_game_path(str(pkg/'freedoom2.wad'));g.set_doom_config_path(str((root/'native.ini').resolve()))
    g.set_window_visible(False);g.set_sound_enabled(False);g.set_screen_format(v.ScreenFormat.RGB24)
    g.set_labels_buffer_enabled(False);g.set_available_buttons([v.Button.TURN_LEFT_RIGHT_DELTA]);g.set_seed(371);g.init()
    records=[];images=[]
    try:
        for mp in [4,11,17,20]:
            g.set_doom_map('MAP%02d'%mp);g.set_seed(371);g.new_episode();g.make_action([0.],10)
            for step in range(4):
                budget();s=g.get_state()
                if s is None:break
                im=s.screen_buffer.copy();images.append(im)
                # Pad identical RGB to the verified 32-slot kernel; only first result is used.
                c=prepare(m,[im]*32);y=float(m.calc(c,np.arange(32),jac=False)[0][0])
                act=float(-2*np.sign(y)) if abs(y)>=.8 else 0.
                b={n:float(g.get_game_variable(getattr(v.GameVariable,n))) for n in ['ANGLE','CAMERA_ANGLE']}
                g.make_action([act],1)
                aft={n:float(g.get_game_variable(getattr(v.GameVariable,n))) for n in b}
                records.append(dict(map=mp,step=step,rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest(),y=y,delta_button=act,before=b,after=aft,
                    actual_yaw_delta=float((aft['ANGLE']-b['ANGLE']+180)%360-180)))
                save('live_'+arm+'.json',records)
    finally:g.close()
    np.savez_compressed(root/'rgb.npz',frames=np.stack(images))
    return dict(steps=len(records),left=sum(r['delta_button']<0 for r in records),right=sum(r['delta_button']>0 for r in records),stop=sum(r['delta_button']==0 for r in records),nonzero_actual_turns=sum(abs(r['actual_yaw_delta'])>1e-5 for r in records),scope='RGB-only native rollout and actuation; no enemy/stop correctness labels, no recognition success claim')

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    ACTIVE.write_text(f'R55共享通路训练试点 正在运行\nPID: {os.getpid()}\nOUT: {OUT.resolve()}\n脚本: {Path(__file__).resolve()}\n预算: 1800秒，监督/固定乱标签各最多4轮；历史开发非盲测\n旧任务与证据保留；控制检查及接口校准已完成。\n',encoding='utf-8')
    emit('started',budget_seconds=BUDGET,rounds=ROUNDS,parent_sha256=digest(PARENT),edges_sha256=digest(EDGES))
    split=json.loads((SRC/'split.json').read_text(encoding='utf-8'));tr,dv=split['train'],split['dev']
    assert len(tr)==64 and len(dv)==32
    for key in ['m','path','hash']:assert not {r[key] for r in tr}&{r[key] for r in dv}
    assert len({r['hash'] for r in tr+dv})==96
    save('split.json',dict(train=tr,dev=dv,notice='Historical developer set; not new blind exam; maps/recordings/hashes separated'))
    save('protocol.json',dict(rounds=ROUNDS,budget_seconds=BUDGET,grouping='48 requested train-response clusters in 3 existing target strata; no dev labels',relative_positive_gain_bounds=[.5,2.],log_step=.15,backtracking=[1.,.5,.25,.125],regularization=REG,threshold=.8,target_amplitude=1.55,live_warmup_stop_tics=10,live_delta='-2*sign(y) when abs(y)>=0.8',constraints='Existing edges only; no sign change; fixed RGB retina/dynamics/DNa02; truth offline only'))
    m=Fast(PARENT,EDGES);tc=caching(m,tr,'train');dc=caching(m,dv,'dev')
    y,j=jacobian(m,tc);a=group_edges(m,j);k=a.shape[1]
    # Check grouped full-recursion gradient before fitting.
    direction=np.random.default_rng(5510).choice([-1.,1.],k);edge_direction=a@direction;eps=.001
    m.u=(eps*edge_direction).astype('f');m.apply();plus=predict(m,tc)
    m.u=(-eps*edge_direction).astype('f');m.apply();minus=predict(m,tc)
    m.u=np.zeros(m.E,'f');m.apply()
    relative=float(np.linalg.norm((plus-minus)/(2*eps)-j@edge_direction)/(np.linalg.norm(j@edge_direction)+1e-9))
    emit('group_gradient_check',relative_error=relative,groups=k);assert relative<.05
    fy=predict(m,tc);fd=predict(m,dc)
    results={'frozen':dict(train=metrics(fy,tr),dev=metrics(fd,dv))}
    np.savez(OUT/'frozen_predictions.npz',train=fy,dev=fd)
    t=targets(tr)*1.55;sh=t.copy()
    side=np.flatnonzero(targets(tr)!=0);assert len(side)==32
    sh[side]*=np.repeat(np.random.default_rng(5511).permutation(np.tile([1.,-1.],8)),2)
    # Equal total weight for side, center and empty classes (32/16/16 samples).
    weights=np.array([1/(3*32) if r['cls']=='side' else 1/(3*16) for r in tr]);assert np.isclose(weights.sum(),1.)
    np.savez(OUT/'offline_targets.npz',supervised=t,shuffle=sh,weights=weights)
    del m
    for arm,target in [('sup',t),('shuffle',sh)]:
        budget();m=Fast(PARENT,EDGES);u=np.zeros(k);history=[]
        loedge=np.maximum(np.log(.5),np.minimum(0.,np.log(.040001/m.g0)))
        hiedge=np.minimum(np.log(2.),np.maximum(0.,np.log(5.99999/m.g0)))
        lo=np.array([loedge[a[:,i]!=0].max() for i in range(k)])
        hi=np.array([hiedge[a[:,i]!=0].min() for i in range(k)])
        for epoch in range(1,ROUNDS+1):
            budget();yy,jj=jacobian(m,tc);x=jj@a;res=yy-target
            loss=float(weights@(res**2)+REG*(u@u));old=u.copy()
            def obj(d):
                r=res+x@d;return .5*(weights@(r*r)+REG*((old+d)@(old+d))),x.T@(weights*r)+REG*(old+d)
            fit=minimize(obj,np.zeros(k),jac=True,method='L-BFGS-B',bounds=list(zip(np.maximum(-.15,lo-old),np.minimum(.15,hi-old))),options=dict(maxiter=150,ftol=1e-11))
            accepted=False;trials=[]
            for scale in [1.,.5,.25,.125]:
                budget();u=np.clip(old+scale*fit.x,lo,hi);m.u=(a@u).astype('f');m.apply()
                actual=predict(m,tc);after=float(weights@((actual-target)**2)+REG*(u@u))
                trials.append(dict(scale=scale,actual_objective=after))
                if np.isfinite(after) and after<loss-1e-7:accepted=True;break
            if not accepted:u=old;m.u=(a@u).astype('f');m.apply();actual=yy;after=loss
            audit=checked(m,PARENT,OUT/f'{arm}_epoch{epoch}.npz',m.u.copy())
            rec=dict(epoch=epoch,accepted=accepted,objective_before=loss,objective_after=after,trials=trials,train=metrics(actual,tr),audit=audit)
            history.append(rec);save(arm+'_history.json',history);np.save(OUT/f'{arm}_epoch{epoch}_groups.npy',u);emit('training_round',arm=arm,**rec)
            if not accepted:break
        audit=checked(m,PARENT,OUT/f'{arm}.npz',m.u.copy());before_reload=predict(m,tc);del m
        m=Fast(OUT/f'{arm}.npz',EDGES);ty=predict(m,tc);dy=predict(m,dc)
        reload_error=float(abs(ty-before_reload).max());assert reload_error<1e-4
        np.savez(OUT/f'{arm}_predictions.npz',train=ty,dev=dy)
        results[arm]=dict(train=metrics(ty,tr),dev=metrics(dy,dv),audit=audit,rounds=len(history),reload_max_abs_error=reload_error,own_label_weighted_mse=float(weights@((ty-target)**2)),true_label_weighted_mse=float(weights@((ty-t)**2)))
        save('metrics.json',results);emit('independent_reload_evaluation',arm=arm,**results[arm]);del m
    live_results={}
    for arm,checkpoint in [('frozen',PARENT),('sup',OUT/'sup.npz'),('shuffle',OUT/'shuffle.npz')]:
        budget();live_results[arm]=live(checkpoint,arm);save('live_summary.json',live_results);emit('live_complete',arm=arm,**live_results[arm])
    emit('completed',results=results,live=live_results,scope='Bounded grouped internal-edge training; historical static dev and unlabelled native RGB short rollouts only')
    ACTIVE.write_text(f'R55共享通路训练试点 已完成\nPID: {os.getpid()}（已结束）\nOUT: {OUT.resolve()}\n脚本: {Path(__file__).resolve()}\nmetrics.json: 监督/冻结/乱标签独立完整脑网评分\nlive_summary.json: 原地图10tic预热后RGB短闭环；非索敌正确性验收\n所有旧证据保留，未启动长训练。\n',encoding='utf-8')
if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():emit('failed',traceback=traceback.format_exc())
        ACTIVE.write_text(f'R55共享通路训练试点 已结束，异常详情见 {OUT.resolve()}/status.json\nPID: {os.getpid()}\n未启动后续训练。\n',encoding='utf-8')
        raise
