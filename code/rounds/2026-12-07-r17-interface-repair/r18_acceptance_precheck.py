"""Offline checks for the acceptance harness; never starts or simulates Doom."""
import tempfile
from pathlib import Path
import numpy as np
import r18_acceptance as a
import r18_acceptance_analyze


if __name__=='__main__':
    np.testing.assert_allclose(a.rotate(np.array([[1.,0.,0.]]),90),[[0.,-1.,0.]],atol=1e-7)
    with tempfile.TemporaryDirectory() as p:
        wad=a.stripe_map(a.arena.Layout('stripe',1818,0,target=False),Path(p))
        assert wad.read_bytes()[:4]==b'PWAD'
    n=a.ColourConnectome(); x=np.full((len(n.directions),3),.5,np.float32); m=np.ones(len(x),bool)
    groups=a.groups_for(n); hashes=[]
    print('groups',len(groups),'T4T5',len(groups['T4T5']),flush=True)
    for mode in a.MODES:
        for model in a.MODELS:
            r=a.runtime_for(n,model,mode,'normal'); hashes.append(a.state_hash(r.state)); c=r.step(x,m)
            assert np.isfinite(r.action(c)).all()
            print(model,mode,type(r).__name__,r.action(c),flush=True)
    assert len(set(hashes))==1
    for cond in ('silent_t4t5','cut_edges'):
        r=a.runtime_for(n,'graded-t4t5','biological',cond); c=r.step(x,m,connected=cond!='cut_edges')
        assert np.all(r.state[r.ridx]==0)
        if cond=='cut_edges': assert np.all(r.action(c)==0)
        print(cond,r.action(c),flush=True)
    print('OFFLINE runtime identity / shared main initial state / intervention PASS; no Doom run')
