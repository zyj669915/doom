"""Replay a deterministic sample from original RGB, with the existing per-frame runtime."""
from r37_brain import *
from r37_data import sensor,retina
import hashlib
from track_cpu import parallelize
from types import SimpleNamespace
from neural_guard import check

def verify(path):
    split=read(path/'split.json'); rows=split['dev']
    net=ColourConnectome()
    raw=net.W.copy()
    M,ok=sensor(net.directions,split['radius'])
    results={}
    for name in ['supervised','reward_11']:
        folder=path/'adaptive'
        p=folder/(name+'.npz')
        if not p.exists():continue
        check(p);net.W=raw.copy();apply_checkpoint(net,p)
        runtime=StaticTurnRuntime(net,SCALE)
        parallelize(SimpleNamespace(net=net,motor=runtime))
        expected=np.load(folder/(name+'_outputs.npz'))['dev']
        diffs=[]
        for kind in ['left','right','empty']:
            i=next(k for k,row in enumerate(rows) if row['kind']==kind)
            r=rows[i]
            img=np.load(Path('data/r37')/(r['source']+'.npz'))['frames'][r['index']]
            assert r['hash']==hashlib.sha256(img).hexdigest()
            x=retina(M,ok,img)
            runtime.reset()
            a=np.array([runtime.step(x,ok)['turn']*15 for _ in range(4)])
            diffs.append(float(abs(a-expected[:,i].clip(-15,15)).max()))
        print(name,diffs,flush=True)
        assert max(diffs)<.001
        results[name]=diffs
    dump(path/'rgb_check.json',results)
if __name__=='__main__':verify(Path(sys.argv[1]))
