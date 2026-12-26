"""Exact full-brain S1a pilot. Share identical starting states across paired branches."""
from r40_seq_train import *
from static_enemy import apply_checkpoint
ROOT=Path('runs/r41')
BASE=Path('runs/r37/full4/adaptive/calibrated.npz')
EDGES=Path('runs/r40/edges/edges=to-dna02.npz')
def data(path):
    doc=json.loads((path/'seq.json').read_text())
    return doc,[dict(np.load(path/(s+'.npz'))) for s in ('train','dev')]
def test():
    assert np.array_equal(reward_of(np.array([2,1,0,0]),np.array([0,2,1,0])),[-1,-.5,-1,1])
    for mode in MODES:
        for s in range(8):
            q=offsets(mode,s)
            assert q[-1]==7 and q.min()>=0 and q.max()==7
            if mode=='shuf4':assert set(q)=={4,5,6,7} and sorted(q)!=list(q)
def batch(fr,x,ids):
    a=build_batch(fr,x,ids,104729)
    for i,k in enumerate(ids):
        f=fr.ep(int(x['stem'][k]))[int(x['start'][k])+7]
        np.testing.assert_array_equal(a[-1,i],f)
    return a,fr.visible(len(ids))
def validate(model,fr,x):
    a,m=batch(fr,x,np.arange(4))
    y,j,_=model.forward_frames(a,m)
    f=lambda:model.forward_frames(a,m,jac=False)[0]
    np.testing.assert_allclose(f(),y,atol=1e-5)
    old=model.u.copy()
    direction=np.sign(j[:,0]).astype('f')
    h=.001
    model.u=old+h*direction;model.apply();plus=f()
    model.u=old-h*direction;model.apply();minus=f()
    model.u=old;model.apply()
    pred=(j.T*model.gain())@direction
    fd=(plus-minus)/(2*h)
    err=float(np.linalg.norm(pred-fd)/(1e-7+np.linalg.norm(fd)))
    print('gradient',fr.mode,err,flush=True)
    assert err<.02
    return err
def checkpoint(model,out):
    save_model_npz(model,BASE,out)
    prev=model.net.W
    model.net.W=model.raw.copy()
    apply_checkpoint(model.net,out)
    assert np.array_equal(model.net.W.indices,prev.indices) and np.array_equal(model.net.W.indptr,prev.indptr)
    np.testing.assert_allclose(model.net.W.data,prev.data,atol=0,rtol=2e-6)
    assert np.all(model.net.W.data*model.raw.data>0)
    model.net.W=prev
def step(model,y,j,el,label,kind,seed=11):
    pi=policy(y)
    rng=np.random.default_rng(seed)
    if kind=='A':d=(SLOPES[label]-pi@SLOPES)/TEMP
    else:
        action=(rng.random(len(y))[:,None]>pi.cumsum(1)).sum(1)
        delta=reward_of(action,label)
        if kind=='D':delta=rng.permutation(delta)
        d=delta*(SLOPES[action]-pi@SLOPES)/TEMP
    grad=(el*delta).mean(1) if kind=='L' else (j*model.gain()[:,None])@d/len(y)
    rms=float(np.sqrt(np.mean(grad**2)))
    assert rms>0 and np.isfinite(rms)
    u=model.u+np.clip(.003*grad/rms,-.03,.03)
    return np.clip(u,np.log(LOW/model.g0),np.log(HIGH/model.g0)).astype('f')
def run(path,out,mode,full):
    test()
    doc,(train,dev)=data(path)
    model=Temporal(BASE,EDGES)
    fr=Frames(path,doc,mode)
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    ids=Pool(train,np.random.default_rng(11),8).batch()
    assert len(ids)==32
    res=dict(mode=mode,panel=sha(path/'seq.json'),base=sha(BASE),edges=sha(EDGES),seed=11,ids=ids.tolist(),scores={})
    if mode in ('seq8','static4'):res['gradient_error']=validate(model,fr,train)
    def score(name,u):
        model.u=u;model.apply()
        if name!='F1':checkpoint(model,out/(name+'.npz'))
        pred=predict(model,fr,dev,mode,block=32)
        np.save(out/(name+'.npy'),pred)
        rec=metrics(pred,dev);res['scores'][name]=rec
        res['seconds']=time.perf_counter()-start
        (out/'result.json').write_text(json.dumps(res,indent=1,allow_nan=False))
        print(mode,name,rec['direction'],rec['effective'],rec['empty_turn'],rec['center_turn'],round(res['seconds']),flush=True)
    score('F1',model.u)
    a,m=batch(fr,train,ids)
    y,j,e=model.forward_frames(a,m,trace=True)
    us={k:step(model,y,j,e,train['action'][ids],k) for k in ('A','B')}
    score('A',us['A'])
    if full:
        y,j,e=model.forward_frames(a,m,trace=True)
        branches={k:step(model,y,j,e,train['action'][ids],k) for k in ('A','C','D','L')}
        for k in branches:score(k if k!='A' else 'AA',branches[k])
        score('B',us['B'])
    (out/'complete').write_text('pilot only')
if __name__=='__main__':
    for mode in sys.argv[1:]:
        run(ROOT/'panel',ROOT/('pilot-'+mode),mode,mode=='seq4')

