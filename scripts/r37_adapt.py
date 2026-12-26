"""Nonlinear relinearization check. Shared unlabeled calibration, then matched actor budgets."""
from r37_compare import *
from brake_fit import fit

def refresh(model,cache,idx,tar):
    mats=[];turn=[]
    for ids in blocks(len(cache['rgb'])):
        a,g=run(model,cache['rgb'][ids],cache['mask'][ids],cache['proxy'][:,:,ids],idx,tar)
        mats.append(g);turn.append(a)
    return np.concatenate(turn,axis=1),np.concatenate(mats)

def train(path,rounds,methods):
    model=setup();net,rt,dst,raw=model
    z=np.load(path/'sensitivity.npz'); idx=z['idx']
    tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    data=read(path/'split.json')
    train,dev=data['train'],data['dev']
    cache={k:dict(np.load(path/(k+'.npz'))) for k in ('train','dev')}
    out=path/'adaptive';out.mkdir(exist_ok=True)
    def set_gain(g):
        assert np.all((g>=.03999)&(g<=6.0001))
        net.W.data[idx]=raw.data[idx]*g
    def save(name,g):
        p=out/(name+'.npz')
        save_npz(p,source=z['source'],target=z['target'],original=z['original'],gain=g)
        check(p)
        net.W=raw.copy();apply_checkpoint(net,p)
        assert net.W.nnz==raw.nnz and (net.W.indices==raw.indices).all()
        assert (net.W.data*raw.data>0).all()
    def score(name,g,log):
        save(name,g)
        a=batch_forward(model,cache['train'])
        b=batch_forward(model,cache['dev'])
        np.savez(out/(name+'_outputs.npz'),train=a,dev=b)
        report=dict(train=metrics(train,np.clip(a,-15,15).sum(0)),dev=metrics(dev,np.clip(b,-15,15).sum(0)),
                    epochs=log,max_gain=float(g.max()),min_gain=float(g.min()),norm=float(np.linalg.norm(g-1)))
        dump(out/(name+'.json'),report)
        print(name,'train',report['train']['all_correct'],'dev',report['dev'],time.strftime('%T'),flush=True)
    ones=np.ones(len(train))
    if not (out/'shared.npz').exists():
        g=np.ones(len(idx),np.float32)
        t=z['turns'];A=z['jac']
        for i in range(2):
            y=t.sum(0)
            # No direction targets or ground-truth values here. Reduce common drift
            # while preserving a fraction of response differences across the inputs.
            step=fit(A,-y+.32*(y-y.mean()),ones,g,.001,.26,140)
            print('calibrate',i,np.percentile(y,[10,50,90]),np.linalg.norm(step),flush=True)
            g+=.94*step
            set_gain(g)
            t,A=refresh(model,cache['train'],idx,tar)
        score('calibrated',g,[])
        np.savez(out/'shared.npz',gain=g,t=t,A=A)
    ref=dict(np.load(out/'shared.npz'))
    slopes=np.array([-1.,0.,1.])
    for name in methods:
        if (out/(name+'.json')).exists():continue
        g=ref['gain'].copy();t=ref['t'];A=ref['A']
        set_gain(g)
        target=targets(train)
        kind=name.split('_')[0]
        rng=np.random.default_rng(int(name.split('_')[-1]) if '_' in name else 111)
        if kind=='shuffled':target=rng.permutation(target)
        log=[]
        for i in range(rounds):
            start=time.perf_counter()
            y=t.sum(0)
            temp=1.2
            pi=softmax((y[:,None]*slopes+np.array([0.,.8,0.]))/temp,axis=1)
            center=pi@slopes
            if kind=='reward':
                choice=(rng.random(len(y))[:,None]>pi.cumsum(1)).sum(1)
                advantage=(choice==target).astype(float)-1./3
                direction=(slopes[choice]-center)*advantage/temp
            elif kind in ['supervised','shuffled','balanced']:
                direction=(slopes[target]-center)/temp
            elif kind=='regress':
                direction=1.7*slopes[target]-y
            else:raise ValueError(kind)
            w=ones.copy()
            if kind=='balanced':
                # Within-map balancing. Zero-correlation cannot be obtained in a map with just one side.
                counts=collections.Counter((r['map'],r['kind']) for r in train)
                for k,r in enumerate(train):
                    m=r['map'];s=r['kind']
                    if s!='empty':
                        w[k]=min(counts[m,'left'],counts[m,'right'])/counts[m,s]
                w[target!=1]*=np.sum(target!=1)/np.sum(w[target!=1])
            change=fit(A,direction,np.maximum(w,.000001),g,.0005,.15,140)
            g+=.95*change
            set_gain(g)
            log.append(dict(before=metrics(train,y),seconds_update=time.perf_counter()-start,delta=float(np.linalg.norm(change))))
            print(name,i,'before',log[-1]['before']['all_correct'],'norm',log[-1]['delta'],time.strftime('%T'),flush=True)
            if i<rounds-1:t,A=refresh(model,cache['train'],idx,tar)
        score(name,g,log)
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])

