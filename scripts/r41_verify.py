"""Independent checks of temporal inputs, structural invariants and output replay."""
from r41_pilot import *
from r40_paths import structure
from r40_seq import windows,episode_rows
from r37_data import sensor,retina
def audit():
    test()
    s=structure()
    w,p,d,m=s['W'],s['pre'],s['dna'],s['mbon']
    a=w[p][:,m];b=w[d][:,p]
    report=dict(direct=int(w[d][:,m].nnz),sources=len(np.unique(a.indices)),targets=len(s['pred_edges']),
        receiving_pre=len(set(a.nonzero()[0])),edges=a.nnz,out_edges=b.nnz,
        walks=int(sum(s['mbon_in'][row]*n for row,name,n in s['pred_edges'])))
    assert (report['walks'],report['targets'],report['sources'])==(563,1087,53)
    path=ROOT/'panel';doc,(train,dev)=data(path)
    for split in ['train','dev']:
        for w0 in doc['samples'][split]:
            rows=episode_rows(doc['episodes'][w0['stem']]['path'])
            r=rows[w0['start']+7]
            assert r['hash']==w0['hash']
            expected={'empty':'empty','center':'center','side':'left' if r['bearing']>0 else 'right'}[r['cls']]
            assert expected==w0['cls'] and w0['action']=={'right':0,'left':2,'center':1,'empty':1}[expected]
    report['labels']=len(train['stem'])+len(dev['stem'])
    p=ROOT/'campaign-turn/11-A/epoch1.npz'
    model=Temporal(p,EDGES)
    original=Temporal(BASE,EDGES)
    current=model.net.W
    assert np.array_equal(current.indices,original.net.W.indices)
    assert np.array_equal(current.indptr,original.net.W.indptr)
    changed=np.where(current.data!=original.net.W.data)[0]
    assert np.isin(changed,model.pos).all()
    report['changed']=len(changed)
    M,mask=sensor(model.net.directions,4)
    saved=np.load(p.parent/'output1.npy')
    errors=[]
    for kind in ('left','right','center','empty'):
        i=np.flatnonzero(dev['cls']==kind)[0]
        f=Path(doc['episodes'][dev['stem'][i]]['path'])
        frames=np.load(f.with_suffix('.npz'))['frames']
        model.rt.reset()
        y=0.
        for a in range(4,8):
            raw=frames[dev['start'][i]+a]
            y+=15*model.rt.step(retina(M,mask,raw),mask)['turn']
        errors.append(abs(float(y)-float(saved[i])))
    report['replay']=errors
    print(report,flush=True)
    assert max(errors)<.001
    (ROOT/'verification.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':audit()
