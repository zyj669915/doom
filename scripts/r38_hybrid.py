"""Matched R37 experiment, first two supervised updates shared, third update reward-modulated."""
from r37_adapt import *
from hashlib import sha256
def experiment(path,out):
    out.mkdir(parents=True,exist_ok=False)
    model=setup();net,rt,dst,raw=model
    z=np.load(path/'sensitivity.npz')
    idx=z['idx'];tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    split=read(path/'split.json')
    train,dev=split['train'],split['dev']
    data={k:dict(np.load(path/(k+'.npz'))) for k in ('train','dev')}
    ref=dict(np.load(path/'adaptive/shared.npz'))
    g=ref['gain'].copy();t=ref['t'];A=ref['A']
    target=targets(train);slopes=np.array([-1.,0.,1.])
    opts=dict(budget=3,seeds=[11,23,47],pretrain=2,learning_rate=.95,limit=.15,reg=.0005,
              split=sha256((path/'split.json').read_bytes()).hexdigest())
    dump(out/'plan.json',opts)
    def update(t,A,g,seed=None):
        y=t.sum(0)
        pi=softmax((y[:,None]*slopes+np.array([0.,.8,0.]))/1.2,axis=1)
        center=pi@slopes
        if seed is None:direction=(slopes[target]-center)/1.2
        else:
            choice=(np.random.default_rng(seed).random(len(y))[:,None]>pi.cumsum(1)).sum(1)
            adv=(choice==target).astype(float)-1./3
            direction=(slopes[choice]-center)*adv/1.2
        step=fit(A,direction,np.ones(len(train)),g,.0005,.15,140)
        val=g.copy();val+=.95*step
        return val
    for i in range(2):
        g=update(t,A,g);net.W.data[idx]=raw.data[idx]*g
        t,A=refresh(model,data['train'],idx,tar)
        print('supervised',i+1,metrics(train,t.sum(0)),time.strftime('%T'),flush=True)
    result={}
    for seed in [None,*opts['seeds']]:
        name='supervised' if seed is None else 'hybrid_'+str(seed)
        gain=update(t,A,g,seed)
        if seed is None:
            np.testing.assert_allclose(gain,np.load(path/'adaptive/supervised.npz')['gain'],atol=.00005)
        p=out/(name+'.npz')
        save_npz(p,source=z['source'],target=z['target'],original=z['original'],gain=gain)
        check(p);net.W=raw.copy();apply_checkpoint(net,p)
        assert net.W.nnz==raw.nnz and np.array_equal(raw.indices,net.W.indices) and (raw.data*net.W.data>0).all()
        a=batch_forward(model,data['train']);b=batch_forward(model,data['dev'])
        if seed is None:np.testing.assert_allclose(b,np.load(path/'adaptive/supervised_outputs.npz')['dev'],atol=.0005)
        np.savez(out/(name+'_outputs.npz'),train=a,dev=b)
        result[name]=dict(train=metrics(train,a.clip(-15,15).sum(0)),dev=metrics(dev,b.clip(-15,15).sum(0)))
        dump(out/'result.json',result)
        print(name,result[name]['dev'],flush=True)
if __name__=='__main__':experiment(*map(Path,sys.argv[1:]))
