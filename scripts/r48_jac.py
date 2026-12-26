from r46_probe import Fast,BASE,visual,sha,np,Path,json,verify,save
from r48_inventory import F
import time
def records(tag):return json.loads((F/(tag+'.json')).read_text())
def batchdata(m,records):
    a=np.stack([np.load(F/'rgb'/(r['hash']+'.npy')) for r in records])
    mask=np.load(F/'mask.npy')
    b=np.tile(mask,(len(a),1))
    return np.broadcast_to(a,(4,*a.shape)),np.stack(visual(m.rt,a,b)),mask
def main():
    verify()
    tr=records('train');dv=records('dev')
    assert len(tr)==704 and len(dv)==160
    assert len(set(r['hash'] for r in tr+dv))==864
    assert not set(r['m'] for r in tr)&set(r['m'] for r in dv)
    f=F/'batch';f.mkdir(exist_ok=True)
    config={str(p):sha(p) for p in [BASE,F/'edges.npz',F/'train.json',F/'dev.json',F/'mask.npy']}
    if (F/'config.json').exists():assert json.loads((F/'config.json').read_text())==config
    save(F/'config.json',config)
    m=Fast(BASE,F/'edges.npz')
    for tag,allrows in [('train',tr),('dev',dv)]:
        for i in range(0,len(allrows),32):
            p=f/(tag+str(i//32)+'.npz')
            if p.exists():continue
            c=batchdata(m,allrows[i:i+32])
            y,j,_=m.calc(c,np.arange(32),jac=tag=='train')
            if j is not None:
                info=dict(j=j.T*m.g0,h=m.last[m.src,::2].T-m.last[m.src,1::2].T)
            else:info=dict(a=c[0][0],b=c[1],mask=c[2])
            tmp=p.with_suffix('.partial.npz')
            np.savez(tmp,y=y,**info);tmp.replace(p)
            print(tag,i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main()
