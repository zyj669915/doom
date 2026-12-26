"""Paired, fixed-budget static task. No object metadata in forward passes.
Policy score eligibility uses a frozen neural Jacobian, not a biochemical dopamine model.
"""
from r37_brain import *
from scipy.special import softmax
from scipy.linalg import cho_factor,cho_solve

def targets(rows):
    return np.array([{'right':0,'empty':1,'left':2}[r['kind']] for r in rows])
def metrics(rows,y):
    t=targets(rows)-1
    p=np.where(abs(y)>=.8,np.sign(y),0)
    side=t!=0;emp=t==0
    return dict(n=len(rows),left=int(sum(t>0)),right=int(sum(t<0)),empty=int(sum(emp)),
        sign=float(np.mean(t[side]*y[side]>0)),direct=float(np.mean(t[side]*p[side]>0)),
        left_hit=float(np.mean(p[t>0]>0)),right_hit=float(np.mean(p[t<0]<0)),
        false_turn=float(np.mean(p[emp]!=0)),mean_empty=float(abs(y[emp]).mean()),
        all_correct=float(np.mean(t==p)),corr=float(np.corrcoef(y[side],np.array([a['bearing'] for a in rows])[side])[0,1]))
def policy_updates(x,goal,method,seed,n,mat,factor,temp):
    rng=np.random.default_rng(seed)
    y=x.copy(); slopes=np.array([-1.,0.,1.])
    delta=np.zeros(mat.shape[1]);history=[]
    for step in range(n):
        prob=softmax((y[:,None]*slopes+np.array([0.,.8,0.]))/temp,axis=1)
        expected=prob@slopes
        if method=='reward':
            a=(rng.random(len(goal))[:,None]>prob.cumsum(1)).sum(1)
            reward=(a==goal).astype(float)
            grad=(slopes[a]-expected)*(reward-1./3)
        else:
            grad=slopes[goal]-expected
        # Identical damped natural projection for both teaching signals.
        d=mat.T@cho_solve(factor,grad)
        delta=np.clip(delta+.32*temp*d,-.25,.25)
        y=x+mat@delta
        history.append(float(np.mean(np.argmax(y[:,None]*slopes+np.array([0.,.8,0.]),axis=1)==goal)))
    return delta,history
def batch_forward(model,cache):
    a=[]
    for ids in blocks(len(cache['rgb'])):
        act,_=run(model,cache['rgb'][ids],cache['mask'][ids],cache['proxy'][:,:,ids])
        a.append(act)
    return np.concatenate(a,axis=1)
def compare(path,epochs=24):
    out=path/'arms';out.mkdir(exist_ok=False)
    split=read(path/'split.json')
    train=split['train'];dev=split['dev']
    z=np.load(path/'sensitivity.npz')
    mat=z['jac'].astype(float)
    base=z['turns'].sum(0).astype(float)
    goal=targets(train)
    temp=max(.8,float(np.median(abs(base))))
    K=mat@mat.T
    reg=max(.0001,.0003*np.median(np.diag(K)))
    factor=cho_factor(K+reg*np.eye(len(goal)))
    dump(out/'budget.json',dict(epochs=epochs,temp=temp,reg=float(reg),arms=['untrained','supervised','reward_11','reward_23','reward_47','shuffled'],n=len(train)))
    cache={k:dict(np.load(path/(k+'.npz'))) for k in ['train','dev']}
    result={}
    model=setup();net,rt,dst,raw=model
    for arm,seed in [('untrained',0),('supervised',0),('reward',11),('reward',23),('reward',47),('shuffled',111)]:
        name=arm if arm!='reward' else f'reward_{seed}'
        net.W=raw.copy()
        if arm!='untrained':
            before=time.perf_counter()
            labels=goal if arm!='shuffled' else np.random.default_rng(seed).permutation(goal)
            delta,hist=policy_updates(base,labels,arm,seed,epochs,mat,factor,temp)
            seconds=time.perf_counter()-before
            file=out/(name+'.npz')
            save_npz(file,source=z['source'],target=z['target'],original=z['original'],gain=(1+delta).astype(np.float32))
            check(file);apply_checkpoint(net,file)
            assert net.W.nnz==raw.nnz and np.all(net.W.data*raw.data>0)
            train_y=batch_forward(model,cache['train'])
        else:
            hist=[];seconds=0;train_y=z['turns']
        dev_y=batch_forward(model,cache['dev'])
        np.savez(out/(name+'_outputs.npz'),train=train_y,dev=dev_y)
        result[name]=dict(train=metrics(train,np.clip(train_y,-15,15).sum(0)),
            dev=metrics(dev,np.clip(dev_y,-15,15).sum(0)),local_train_curve=hist,
            update_seconds=seconds,max_step=float(max(abs(dev_y).max(),abs(train_y).max())))
        dump(out/'results.json',result)
        print(time.strftime('%T'),name,'train',result[name]['train']['all_correct'],'dev',result[name]['dev'],flush=True)
if __name__=='__main__':compare(Path(sys.argv[1]))
