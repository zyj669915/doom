from r44_action import *
from r41_pilot import BASE
from r37_brain import visual
from r37_data import sensor,retina
from r40_split import describe
from r46_collect import pair
from probe_visual_target import read_graph,DEFAULT_ROOT
from neural_static_fit import ColourConnectome
import hashlib
F=Path('runs/r46')
def cases():
    for v in json.loads(Path('runs/r45/pairs.json').read_text()).values():
        for p,i,j in v['pairs']:
            p=Path(p)
            yield p,json.loads(p.read_text())[i:j+1],np.load(p.with_suffix('.npz'))['frames'][[i,j]]
    for p in sorted(F.glob('*/m*.json')):
        yield p,json.loads(p.read_text()),np.load(p.with_suffix('.npz'))['frames']
def dataset():
    seen=set();info=[];imgs=[]
    for p,w,frames in cases():
        assert pair([w[0],w[-1]])==(0,1)
        assert not any(r['keys'] for r in w)
        assert np.ptp([r['camera'] for r in w],axis=0).max()<=1e-4
        if describe(w[0])['bearing']<0:frames=frames[::-1]
        hashes=[hashlib.sha256(a).hexdigest() for a in frames]
        if seen.intersection(hashes):continue
        seen.update(hashes)
        info.append(dict(path=str(p),map=w[0]['map'],route=w[0]['route'],monster=w[0]['objects'][0]['name'],hashes=hashes,
                         angles=[describe(r)['bearing'] for r in (w[0],w[-1])]))
        imgs.extend(frames)
    return info,imgs
def build():
    w=ColourConnectome().W;z=np.load(BASE)
    src,tar=z['source'],z['target']
    pos=np.array([w.indptr[i]+np.searchsorted(w.indices[w.indptr[i]:w.indptr[i+1]],j) for i,j in zip(tar,src)])
    assert np.array_equal(w.indices[pos],src) and np.array_equal(w.data[pos],z['original'])
    np.savez(F/'edges.npz',pos=pos,target=tar,source=src,original=z['original'])
def prepare(m,imgs):
    M,mask=sensor(m.net.directions,4)
    a=np.stack([retina(M,mask,r) for r in imgs])
    b=np.tile(mask,(len(a),1))
    return np.stack([a]*4),np.stack(visual(m.rt,a,b)),mask
def main():
    build()
    m=Fast(BASE,F/'edges.npz')
    d=F/'cache';d.mkdir(exist_ok=True)
    info,imgs=dataset()
    ids=[i for i,r in enumerate(info) if not (d/(r['hashes'][0]+'.npz')).exists()]
    print(len(info),len(ids),flush=True)
    for a in range(0,len(ids),16):
        part=ids[a:a+16]
        c=prepare(m,[imgs[2*i+j] for i in part for j in [0,1]])
        y,J,_=m.calc(c,np.arange(len(part)*2))
        for b,i in enumerate(part):
            t=2*b
            np.savez(d/(info[i]['hashes'][0]+'.npz'),hashes=info[i]['hashes'],y=y[t:t+2],j=J[:,t:t+2]*m.g0[:,None],h=m.last[:,t]-m.last[:,t+1])
        print('cached',len(part),flush=True)
    save(F/'cases.json',info)
if __name__=='__main__':main()
