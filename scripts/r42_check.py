"""Independent replay via the original single-step runtime. Read only raw RGB inputs."""
from r42_cache import *
from r37_data import retina,sensor
from static_enemy import ColourConnectome,StaticTurnRuntime
def replay():
    f=R/'seed11'
    doc,(_,d)=data(P)
    n=ColourConnectome()
    raw=n.W.copy()
    M,valid=sensor(n.directions,4)
    inputs=[]
    for group in ['left','right','center','empty']:
        i=np.flatnonzero(d['cls']==group)[0]
        p=Path(doc['episodes'][d['stem'][i]]['path'])
        s=d['start'][i]
        samples=np.load(p.with_suffix('.npz'))['frames'][s+4:s+8]
        assert len(samples)==4
        inputs.append((i,[retina(M,valid,im) for im in samples]))
    results={}
    for tag in ['E_all495','Eoff_all495','Eshuffle_all495']:
        p=f/(tag+'.npz')
        check(p)
        n.W=raw.copy()
        apply_checkpoint(n,p)
        rt=StaticTurnRuntime(n,SCALE)
        y=np.load(f/(tag+'.npy'))
        results[tag]=[]
        for idx,images in inputs:
            rt.reset()
            u=sum(15*rt.step(img,valid)['turn'] for img in images)
            results[tag].append(float(u))
            assert abs(u-y[idx])<1e-5 and (abs(u)>=.8)==(abs(y[idx])>=.8)
        print(tag,results[tag],flush=True)
    (R/'replay.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':replay()
