"""真实原图迭代完整脑网梯度；固定轮数与匹配乱标签对照。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('NUMBA_NUM_THREADS','6')
import json,time,traceback
from pathlib import Path
import numpy as np
from r41_fast import Fast
from r44_vision import checked
from r55_real_enemy import metrics,targets,digest
SRC=Path('runs/r55-real-enemy-attempt2')
OUT=Path('runs/r55-real-enemy-iterative')
PARENT=Path('runs/r54/sup.npz')

def emit(stage,**kw):
    rec=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),**kw)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    (OUT/'status.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')

def load(tag,n):
    result=[]
    for i in range(n):
        with np.load(SRC/f'{tag}_sensory_{i}.npz',allow_pickle=False) as z:result.append((z['a'],z['b'],z['mask']))
    return result

def predict(m,cs):return np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in cs])

def main():
    OUT.mkdir(exist_ok=False,parents=True)
    split=json.loads((SRC/'split.json').read_text(encoding='utf-8'))
    (OUT/'split.json').write_text(json.dumps(split,ensure_ascii=False,indent=2),encoding='utf-8')
    tr,dv=split['train'],split['dev'];tc,dc=load('train',2),load('dev',1)
    labels=dict(np.load(SRC/'offline_targets.npz',allow_pickle=False))
    emit('started',pid=os.getpid(),rounds=12,learning_rate=.08,relative_gain_bounds=[.25,4.],parent_sha256=digest(PARENT),edges_sha256=digest(SRC/'edges.npz'),notice='训练内修订；复用历史开发集；不按开发结果选择轮次或参数')
    results={'frozen':json.loads((SRC/'metrics.json').read_text(encoding='utf-8'))['frozen']}
    for arm,target in [('sup',labels['supervised']),('shuffle',labels['shuffle'])]:
        m=Fast(PARENT,SRC/'edges.npz');v=np.zeros(m.E);w=np.zeros(m.E)
        # 优化器与边界完全匹配，负例监督两组保持相同。
        lo=np.maximum(np.log(.25),np.log(.040001/m.g0))
        hi=np.minimum(np.log(4.),np.log(5.99999/m.g0))
        for epoch in range(1,13):
            yy=[];jj=[]
            for c in tc:
                y,j,_=m.calc(c,np.arange(32),jac=True)
                yy.append(y);jj.append((j*m.gain()[:,None]).T)
            y=np.concatenate(yy).astype(float);j=np.vstack(jj).astype(float)
            assert np.isfinite(j).all() and np.isfinite(y).all()
            residual=y-target
            grad=j.T@residual/len(y)+.001*m.u
            v=.9*v+.1*grad;w=.999*w+.001*grad*grad
            u=np.clip(m.u-.08*(v/(1-.9**epoch))/(np.sqrt(w/(1-.999**epoch))+1e-8),lo,hi).astype('f')
            emit('training_round',arm=arm,epoch=epoch,pre_update_loss=float(np.mean(residual**2)),pre_update_train=metrics(y,tr),gradient_norm=float(np.linalg.norm(grad)))
            m.u=u;m.apply()
        audit=checked(m,PARENT,OUT/(arm+'.npz'),m.u.copy())
        np.savez(OUT/(arm+'_optimizer.npz'),u=m.u,v=v,w=w,rounds=12)
        emit('checkpoint_saved',arm=arm,audit=audit)
        del m
        m=Fast(OUT/(arm+'.npz'),SRC/'edges.npz')
        ty,dy=predict(m,tc),predict(m,dc)
        np.save(OUT/(arm+'_train.npy'),ty);np.save(OUT/(arm+'_dev.npy'),dy)
        results[arm]=dict(train=metrics(ty,tr),dev=metrics(dy,dv),audit=audit)
        (OUT/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('full_brain_evaluation',arm=arm,**results[arm]);del m
    emit('completed',results=results,scope='静态原图定向，非盲测，无闭环和射击')

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():emit('failed',traceback=traceback.format_exc())
        raise
