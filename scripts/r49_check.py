"""Verify saved interventions against original runtime and frame hashes."""
from r49_fit import *
from static_enemy import StaticTurnRuntime,ColourConnectome
from r37_data import retina,sensor
import hashlib
def main():
    dv=records('dev');t=labels(dv)
    n=ColourConnectome();raw=n.W.copy();apply_checkpoint(n,PARENT)
    parent=n.W.copy()
    M,mask=sensor(n.directions,4)
    inputs={}
    for cls in ['left','right','empty','center']:
        i=next(i for i,r in enumerate(dv) if (('left' if t[i]>0 else 'right') if t[i] else r['cls'])==cls)
        r=dv[i]
        with np.load(Path(r['path']).with_suffix('.npz')) as z:a=z['frames'][r['idx']]
        assert hashlib.sha256(a).hexdigest()==r['hash']
        inputs[i]=retina(M,mask,a)
    result={}
    for k in ['endpoint','temporal','shuffle','relay_true','relay_random','relay_shuffle']:
        path=G/(k+'.npz')
        check(path)
        n.W=raw.copy();apply_checkpoint(n,path)
        assert np.array_equal(n.W.indices,parent.indices) and np.array_equal(n.W.indptr,parent.indptr)
        assert (n.W.data*raw.data>0).all()
        diff=np.flatnonzero(n.W.data!=parent.data)
        e=np.load(G/(k+'_edges.npz') if k.startswith('relay') else EDGE)
        assert np.isin(diff,e['pos']).all()
        y=np.load(G/(k+'_signals.npz'))['dev']
        rt=StaticTurnRuntime(n,SCALE);err=[]
        for i,img in inputs.items():
            rt.reset()
            a=np.array([rt.step(img,mask)['turn']*15 for _ in range(4)])
            err.append(float(abs(a-y[:,i]).max()))
            assert max(err)<1e-5 and (abs(a.sum())>=.8)==(abs(y[:,i].sum())>=.8)
        result[k]=dict(changed=len(diff),peak=max(err))
        print(k,result[k],flush=True)
    save(G/'verified.json',result)
if __name__=='__main__':main()
