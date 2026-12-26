"""Offline only. Direction probes never persisted or fed into the network."""
from r49_trace import *
from r48_train import score,labels
def read(tag):
    meta=json.loads((G/'meta.json').read_text())
    idx=dict(np.load(G/'groups.npz'))
    store=[np.load(G/f'{tag}{i}.npz') for i in [5,6,0,1,2]]
    mask=np.load(F/'mask.npy')
    trids=np.load(G/'train_ids.npy')
    tr=records('train')
    dv=records('dev')
    data=[tr[i] for i in trids]+dv[:96]
    assert np.all(labels(data)==np.tile([1,-1],80))
    raw=np.stack([np.load(F/'rgb'/(r['hash']+'.npy'))[mask].ravel() for r in data])
    result={};null=[]
    flips=np.random.default_rng(4902).choice([-1.,1.],size=(32,1000))
    flips[:,0]=1
    def measure(k,x):
        x=x.astype(float)

        assert np.isfinite(x).all()
        diff=x[::2]-x[1::2]
        tr=diff[:32];dv=diff[32:]
        gram=tr@tr.T
        reg=.1*np.diag(gram).mean()
        assert reg>0
        pred=(dv@tr.T)@np.linalg.solve(gram+np.eye(len(gram))*reg,flips)
        hits=(pred>0).sum(0)
        var=x[64:].var(0).mean()
        result[k]=dict(pairs=int(hits[0]),rms=float(np.sqrt(np.mean(dv**2))),spread=float(np.sqrt(var)),
          p=float(np.mean(hits>=hits[0])),median=float(np.median(hits[1:])),features=x.shape[1])
        null.append(hits)
    measure('rgb',raw)
    sat=np.stack([z['sat'] for z in store[2:]]).mean(0)
    for i in steps:
        for j,k in enumerate(meta['groups']):
            if k=='motion':continue
            x=np.vstack([z[k+str(i)] for z in store])
            if k=='optic':x=x[:,~np.isin(idx[k],idx['eye'])]
            key=k+str(i)
            measure(key,x)
            if k=='eye':
                result[key]['clip']=float(np.mean([z['clip'][i-1] for z in store[2:]]))
            else:
                v=sat[i-1,j].copy()
                if k=='optic':
                    v=(v*len(idx[k])-sat[i-1,1]*len(idx['eye']))/(len(idx[k])-len(idx['eye']))
                result[key].update(saturated=float(v[0]),slope=float(v[1]))
            if k=='dn':
                d=x[64:,0]-x[64:,1]
                result[key].update(effective_sign=int(sum(d[::2]>d[1::2])),diff_std=float(d.std()),common_std=float(x[64:].mean(1).std()),corr=float(np.corrcoef(x[64:].T)[0,1]))
                measure('diff'+str(i),(x[:,0]-x[:,1])[:,None])
    for z in store:z.close()
    y=np.hstack([np.load(G/f'{tag}{i}.npz')['turn'] for i in range(5)])
    out={}
    for i in steps:
        a=y[:i].clip(-15,15).sum(0)*4/i
        out[str(i)]=dict(**score(a,dv),spread=float(a[:96].std()),bias=float(a[:96].mean()),clip=int(sum((abs(y[:i])>=15).ravel())),per_frame_std=float(y[i-1,:96].std()))
    np.save(G/(tag+'_null.npy'),np.array(null))
    save(G/(tag+'_probe.json'),result)
    save(G/(tag+'_times.json'),out)
    print(tag,'pairs',[(k,v['pairs']) for k,v in result.items()])
    print(tag,'direction,effective,wrong,spread',[(k,r['direction']['hit'],r['effective']['hit'],r['wrong'],r['spread']) for k,r in out.items()])
if __name__=='__main__':
    import sys
    for tag in sys.argv[1:]:read(tag)
    if all((G/(t+'_null.npy')).exists() for t in ['sup','frozen']):
        mx=np.vstack([np.load(G/(t+'_null.npy')) for t in ['sup','frozen']]).max(0)
        for tag in ['sup','frozen']:
            p=G/(tag+'_probe.json')
            a=json.loads(p.read_text())
            for v in a.values():v['family_p']=float(np.mean(mx>=v['pairs']))
            save(p,a)

