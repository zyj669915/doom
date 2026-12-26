"""Development only. No reads of R38 test data. Further testing requires fresh maps."""
from r38_data import *

def expanded():
    out=Path('runs/r39/expanded')
    base=Path('runs/r37/full4')
    dev=read(base/'split.json')['dev']
    train=list(signals(TRAIN,Path('data/r38/train')))
    train.extend(r for r in signals(range(1,21),Path('data/r37')) if r['map'] not in DEV)
    unique={r['hash']:r for r in train}
    rows=select(sorted(unique.values(),key=lambda r:(r['map'],r['route'],r['t'])),1,28,200,18)
    assert not set(r['hash'] for r in dev)&set(unique)
    assert all(r['map'] not in DEV|set(TEST) for r in rows)
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists()
    dump(out/'split.json',dict(train=rows,dev=dev,radius=4))
    print('training',len(rows),time.strftime('%T'),flush=True)
    valid=dict(np.load(base/'dev.npz'))
    model=setup();net,rt,dst,raw=model
    x=inputs(model,rows,4)
    z=np.load(base/'sensitivity.npz')
    idx=z['idx'];tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    set_model(model,base/'adaptive/calibrated.npz')
    gain=np.load(base/'adaptive/calibrated.npz')['gain'].copy()
    target=targets(rows)-1
    results={}
    for epoch in range(4):
        t,A=refresh(model,x,idx,tar)
        print('epoch',epoch,'train before',score(rows,t),time.strftime('%T'),flush=True)
        # Bounded response targets for occupied frames, zero for empty frames.
        # Prioritize empty-frame errors to limit spurious turning.
        drive=np.clip(1.45*target-t.sum(0),-1.4,1.4)
        gain+=.85*fit(A,drive,np.where(target==0,2.,1.),gain,.05,.13,150)
        del A
        p=out/f'epoch{epoch+1}.npz'
        save_npz(p,source=z['source'],target=z['target'],original=z['original'],gain=gain)
        set_model(model,p)
        b=batch_forward(model,valid)
        np.save(out/f'dev{epoch+1}.npy',b)
        results[str(epoch+1)]=score(dev,b)
        print('dev',results[str(epoch+1)],flush=True)
        dump(out/'progress.json',results)
    dump(out/'result.json',dict(dev=results,train=score(rows,batch_forward(model,x))))
if __name__=='__main__':expanded()
