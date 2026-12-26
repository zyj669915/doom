"""训练集诊断与带完整脑网损失回溯的信赖域训练。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','6')
import json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from r41_fast import Fast
from r44_vision import checked
from r55_real_enemy import metrics,digest
from r55_iterative import load,predict,SRC,PARENT
OUT=Path('runs/r55-real-enemy-trust-v2')

def emit(stage,**kw):
    r=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),**kw)
    print(json.dumps(r,ensure_ascii=False),flush=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (OUT/'status.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    split=json.loads((SRC/'split.json').read_text(encoding='utf-8'));tr,dv=split['train'],split['dev']
    (OUT/'split.json').write_text(json.dumps(split,ensure_ascii=False,indent=2),encoding='utf-8')
    tc,dc=load('train',2),load('dev',1)
    labels=dict(np.load(SRC/'offline_targets.npz',allow_pickle=False))
    emit('started',pid=os.getpid(),parent_sha256=digest(PARENT),rounds=20,trust_log_step=.15,backtracking=[1.,.5,.25,.125],notice='只用训练损失接受更新；开发集仅最终一次评分；同算法同上限乱标签对照')
    results={'frozen':json.loads((SRC/'metrics.json').read_text(encoding='utf-8'))['frozen']}
    for arm,target in [('sup',labels['supervised']),('shuffle',labels['shuffle'])]:
        m=Fast(PARENT,SRC/'edges.npz')
        # 父模型已存在区间外增益，允许原值，禁止继续向区间外扩大。
        lo=np.maximum(np.log(.25),np.minimum(0.,np.log(.040001/m.g0)))
        hi=np.minimum(np.log(4.),np.maximum(0.,np.log(5.99999/m.g0)))
        assert np.isfinite(lo).all() and np.isfinite(hi).all()
        assert (lo<=0).all() and (hi>=0).all()
        emit('bounds_checked',arm=arm,parent_gain_min=float(m.g0.min()),parent_gain_max=float(m.g0.max()),inherited_outside_absolute=int(((m.g0<.040001)|(m.g0>5.99999)).sum()))
        y=predict(m,tc);initial=float(np.mean((y-target)**2));history=[]
        for epoch in range(1,21):
            yy=[];jj=[]
            for c in tc:
                a,j,_=m.calc(c,np.arange(32),jac=True)
                yy.append(a);jj.append((j*m.gain()[:,None]).T)
            y=np.concatenate(yy).astype(float);j=np.vstack(jj).astype(float)
            old=m.u.copy();res=y-target;loss=float(np.mean(res**2))
            assert np.isfinite(j).all() and np.isfinite(loss)
            # 近似子问题仅用于提议，必须经真实完整脑网损失下降验证。
            def objective(d):
                r=res+j@d
                return .5*(r@r+.05*(d@d)),j.T@r+.05*d
            lower=np.maximum(-.15,lo-old);upper=np.minimum(.15,hi-old)
            fit=minimize(objective,np.zeros(m.E),jac=True,method='L-BFGS-B',bounds=list(zip(lower,upper)),options=dict(maxiter=150,ftol=1e-10))
            accepted=False;trials=[]
            for scale in [1.,.5,.25,.125]:
                candidate=np.clip(old+scale*fit.x,lo,hi).astype('f')
                m.u=candidate;m.apply();actual=predict(m,tc)
                next_loss=float(np.mean((actual-target)**2));trials.append(dict(scale=scale,loss=next_loss))
                if np.isfinite(next_loss) and next_loss<loss-1e-7:
                    accepted=True;break
            if not accepted:m.u=old;m.apply();actual=y;next_loss=loss
            rec=dict(epoch=epoch,loss_before=loss,loss_after=next_loss,accepted=accepted,trials=trials,train=metrics(actual,tr))
            history.append(rec);emit('training_round',arm=arm,**rec)
            if not accepted:break
        audit=checked(m,PARENT,OUT/(arm+'.npz'),m.u.copy())
        (OUT/(arm+'_history.json')).write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('checkpoint_saved',arm=arm,audit=audit)
        del m
        m=Fast(OUT/(arm+'.npz'),SRC/'edges.npz');ty,dy=predict(m,tc),predict(m,dc)
        np.save(OUT/(arm+'_train.npy'),ty);np.save(OUT/(arm+'_dev.npy'),dy)
        results[arm]=dict(train=metrics(ty,tr),dev=metrics(dy,dv),audit=audit,initial_train_mse=initial,final_train_mse=float(np.mean((ty-target)**2)),rounds=len(history))
        (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('full_brain_evaluation',arm=arm,**results[arm]);del m
    emit('completed',results=results,scope='静态历史开发集，非盲测，无射击')

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():emit('failed',traceback=traceback.format_exc())
        raise
