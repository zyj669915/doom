"""Offline layer recording. Each image starts a fresh state. No labels in forward."""
from r48_jac import *
from probe_visual_target import read_graph,DEFAULT_ROOT,contrast_input
from static_enemy import SCALE,apply_checkpoint
from r41_fast import Batch
G=Path('runs/r49')
steps=[1,2,4,8]
def groups(m):
    graph,manifest=read_graph(DEFAULT_ROOT)
    assert np.array_equal(m.net.body_ids,graph['neuron_body_id'])
    typ=np.array(manifest['strings']['type'])[graph['neuron_type']]
    sup=np.array(manifest['strings']['superclass'])[graph['neuron_superclass']]
    return dict(eye=m.rt.ridx,motion=np.flatnonzero(np.isin(typ,['T4a','T4b','T4c','T4d','T5a','T5b','T5c','T5d'])),
        optic=np.flatnonzero(sup=='ol_intrinsic'),projection=np.flatnonzero(sup=='visual_projection'),
        central=np.flatnonzero(sup=='cb_intrinsic'),pre=np.unique(m.raw[m.dst].indices),dn=np.array(m.dst))
def trace(m,a,mask,group):
    rt=m.rt;B=len(a)
    g=np.repeat(rt.grey,B,axis=1);blank=rt.grey.copy()
    vis=np.tile(mask,(B,1))
    lum=contrast_input(a,vis)
    drive=m.net.drive(a,visible=vis)
    h=m.net.state(B);alpha=m.net.alpha
    turns=[];output={};clip=[]
    sat=np.zeros((8,5,len(group),3))
    for i in range(8):
        g=rt._advance(g,lum);blank=rt._advance(blank,np.full_like(lum[:1],.5))
        raw=(np.maximum(g[rt.gidx],0)-np.maximum(blank[rt.gidx],0))*rt.scale
        p=np.clip(raw,-1,1)
        clip.append(float(np.mean(abs(raw)>=1)))
        for j in range(5):
            h[rt.ridx]=p
            z=np.tanh(m.W@h+drive)
            h=(1-alpha)*h+alpha*z
            if j==4:
                for q,(k,ix) in enumerate(group.items()):
                    v=z[ix]
                    sat[i,j,q]=[np.mean(abs(v)>=.95),np.mean(1-v*v),np.max(abs(v))]
                if i+1 in steps:
                    for k,ix in group.items():output[k+str(i+1)]=(p if k=='eye' else h[ix]).T.copy()
        turns.append((h[m.dst[0]]-h[m.dst[1]])*15/SCALE)
    return dict(**output,turn=np.stack(turns),sat=sat[:,4],clip=np.array(clip))
def main():
    verify()
    G.mkdir(exist_ok=True)
    m=Fast(BASE,F/'sup_edges.npz')
    group=groups(m)
    print({k:len(v) for k,v in group.items()},flush=True)
    assert all(len(v)>0 for v in group.values())
    np.savez(G/'groups.npz',**group)
    ids=np.random.default_rng(4901).choice(320,32,replace=False)
    ids=np.stack([2*ids,2*ids+1],1).ravel()
    np.save(G/'train_ids.npy',ids)
    meta=dict(alpha=float(m.net.alpha),scale=float(SCALE),groups={k:len(v) for k,v in group.items()},snapshots=steps)
    save(G/'meta.json',meta)
    for tag,p in [('sup',F/'verified/sup.npz'),('frozen',BASE)]:
        m.net.W=m.raw.copy();apply_checkpoint(m.net,p)
        m.W=type(m.W)(m.net.W)
        for i in range(7):
            dest=G/f'{tag}{i}.npz'
            if dest.exists():continue
            if i<5:
                z=np.load(F/f'batch/dev{i}.npz')
                a=z['a'];mask=z['mask']
            else:
                a=np.stack([np.load(F/'rgb'/(records('train')[j]['hash']+'.npy')) for j in ids[(i-5)*32:(i-4)*32]])
                mask=np.load(F/'mask.npy')
            result=trace(m,a,mask,group)
            if i<5:
                y=np.clip(result['turn'][:4],-15,15).sum(0)
                np.testing.assert_allclose(y,np.load(F/(tag+'.npy'))[i*32:i*32+32],atol=1e-5)
                np.testing.assert_allclose(result['eye4'],z['b'][3].T,atol=1e-6)
            tmp=dest.with_suffix('.part.npz')
            np.savez(tmp,**result);tmp.replace(dest)
            print(tag,i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main()
