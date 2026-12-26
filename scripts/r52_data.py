"""R52 static fixation, no external detector. Cache R37 sensory drives and local response."""
from r49_fit import Fast,BASE,PARENT,EDGE,Path,json,np,records,SCALE
from r46_probe import prepare
import sys,time,hashlib
D=Path('runs/r52')
def bg(split):return [r for r in records(split) if r['cls']=='empty']
def images(rows,kind,i):
    for n,r in enumerate(rows):
        cache=D/'frames'/(r['hash']+'.npy')
        if cache.exists():
            im=np.load(cache)
        else:
            with np.load(Path(r['path']).with_suffix('.npz')) as z:im=z['frames'][r['idx']]
            cache.parent.mkdir(exist_ok=True)
            tmp=cache.with_suffix('.tmp.npy')
            np.save(tmp,im);tmp.replace(cache)
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['hash']
        y,x=np.ogrid[:240,:320]
        dx=[46,58,70,82][(n+i)%4]
        for cx in [159.5-dx,159.5+dx,159.5,None]:
            a=im.copy()
            if cx is not None:
                region=(abs(x-cx)<14)&(abs(y-120)<68) if kind=='bar' else (x-cx)**2+(y-120)**2<=18**2
                a[region]=0 if kind in ('dark','bar') else 255
            yield a
def record(m,a,b,mask):
    net=m.net;k=net.alpha
    h=net.state(32);drive=net.drive(a,visible=np.tile(mask,(32,1)))
    coeff=np.where(m.tar==m.dst[0],1.,-1.)*net.W.data[m.pos]*(15/SCALE)
    tr=np.zeros((32,m.E));ys=[];js=[]
    for pr in b:
        for _ in range(5):
            h[m.rt.ridx]=pr
            z=np.tanh(m.W@h+drive)
            tr=(1-k)*tr+k*h[m.src].T*coeff*(1-z[m.tar].T**2)
            h=(1-k)*h+k*z
        ys.append((h[m.dst[0]]-h[m.dst[1]])*15/SCALE);js.append(tr)
    assert np.max(np.abs(ys))<15
    return dict(a=a,b=b,mask=mask,y=np.stack(ys),j=np.stack(js).astype('f'))
def main(kind):
    assert kind in ('white','dark','bar')
    d=D/kind;d.mkdir(parents=True,exist_ok=True)
    tr,dv=bg('train'),bg('dev')
    assert len(tr)==len(dv)==32 and not {r['m'] for r in tr}&{r['m'] for r in dv}
    assert len({r['hash'] for r in tr+dv})==64
    (d/'rows.json').write_text(json.dumps(tr+dv,indent=2))
    m=Fast(BASE,EDGE)
    assert m.E==1130 and np.isin(m.tar,m.dst).all()
    for i in range(8):
        p=d/f'b{i}.npz'
        if p.exists():continue
        imgs=list(images((tr+dv)[8*i:8*i+8],kind,i))
        a,b,mask=prepare(m,imgs)
        res=record(m,a[0],b,mask)
        tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**res);tmp.replace(p)
        print(kind,i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main(sys.argv[1])
