"""T00/T03 replacement: run the actual named-only path with weight access forbidden."""
import hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import NamedRuntime,ColourConnectome,VISUAL_BASELINE


def run():
    original=np.load;seen=[]
    def guard(path,*args,**kwargs):
        name=str(path);seen.append(name)
        if 'readout.npz' in name:raise RuntimeError('Forbidden trained-readout access')
        return original(path,*args,**kwargs)
    with patch('numpy.load',side_effect=guard):
        net=ColourConnectome();n=len(net.directions);rgb=np.full((n,3),VISUAL_BASELINE,np.float32);mask=np.ones(n,bool);mask[:12]=False
        a=rgb.copy();a[:12]=1.;b=rgb.copy();b[:12]=0.
        report={}
        for mode in ('biological','bci'):
            rt=NamedRuntime(net,mode);ca=rt.step(a,mask);ha=rt.state.copy();rt.reset();cb=rt.step(b,mask)
            np.testing.assert_array_equal(ha,rt.state);assert ca==cb
            report[mode]=dict(indices={k:[int(net.body_ids[i]) for i in idx] for k,idx in rt.indices.items()},mask_invariance=True,blank_action=rt.action(cb).tolist(),state_sha256=hashlib.sha256(ha.tobytes()).hexdigest())
    result=dict(status='PASS',training_steps=0,trained_readout_accesses=0,mode_results=report,loads=seen)
    with (HERE/'runtime_audit.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':run()
