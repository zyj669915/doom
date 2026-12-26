"""Raw RGB spot-replay and descriptive R46 panel. Do not treat overlap as unseen."""
from r48_train import *
from r37_data import sensor,retina
from static_enemy import ColourConnectome,StaticTurnRuntime,apply_checkpoint,SCALE
from neural_guard import check
import hashlib
def main():
    n=ColourConnectome();raw=n.W.copy()
    M,valid=sensor(n.directions,4)
    inputs=[]
    rows=records('dev')
    for group in [1,-1,'center','empty']:
        i=next(i for i,r in enumerate(rows) if (int(np.sign(r['bearing'])) if r['cls']=='side' else r['cls'])==group)
        r=rows[i]
        with np.load(Path(r['path']).with_suffix('.npz')) as z:image=z['frames'][r['idx']]
        assert hashlib.sha256(image).hexdigest()==r['hash']
        inputs.append((i,retina(M,valid,image)))
    prev=Path('runs/r46')
    tr=records('train')
    used={r['hash'] for r in tr}
    old=json.loads((prev/'cases.json').read_text())
    z=np.load(prev/'pairs.npz')
    c=z['a'],z['b'],z['mask']
    results=dict(overlap=sum(bool(used.intersection(r['hashes'])) for r in old))
    for tag in ['frozen','sup','dan']:
        p=BASE if tag=='frozen' else F/'verified'/(tag+'.npz')
        check(p)
        n.W=raw.copy()
        apply_checkpoint(n,p)
        rt=StaticTurnRuntime(n,SCALE)
        y=np.load(F/(tag+'.npy'))
        errs=[]
        for idx,img in inputs:
            rt.reset()
            u=sum(15*rt.step(img,valid)['turn'] for _ in range(4))
            errs.append(float(abs(u-y[idx])))
            assert errs[-1]<1e-5 and (abs(u)>=.8)==(abs(y[idx])>=.8)
        # Original R46 pairs are a descriptive check only.
        model=Fast(p,F/'sup_edges.npz')
        a=model.calc(c,np.arange(20),jac=False)[0]*np.tile([1,-1],10)
        results[tag]=dict(errors=errs,direction=int(sum(a>0)),effective=int(sum(a>=.8)),wrong=int(sum(a<=-.8)),both=int((a.reshape(10,2)>=.8).all(1).sum()))
        del model
    print(results);save(F/'replay.json',results)
if __name__=='__main__':main()
