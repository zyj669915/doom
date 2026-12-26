"""Offline sensory overlay only. Never emits an action."""
import numpy as np

def overlay(rgb, point=None, radius=18):
    out=rgb.copy()
    if point is not None:
        x,y=point
        v,u=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
        out[(u-x)**2+(v-y)**2<=radius**2]=255
    return out

if __name__=='__main__':
    from r49_fit import Fast,PARENT,EDGE,records,replay,Path,json,check,apply_checkpoint,BASE
    from r46_probe import prepare
    d=Path('runs/r51');d.mkdir(exist_ok=True)
    rows=[r for r in records('dev') if r['cls']=='empty'][:8]
    imgs=[]
    points=[None,(96,120),(223,120),(159.5,120)]
    for r in rows:
        with np.load(Path(r['path']).with_suffix('.npz')) as z:
            rgb=z['frames'][r['idx']]
        imgs.extend(overlay(rgb,p) for p in points)
    m=Fast(PARENT,EDGE)
    a,b,mask=prepare(m,imgs)
    res=dict(rows=rows,points=points)
    for k,p in [('sup',PARENT),('base',BASE)]:
        check(p);m.net.W=m.raw.copy();apply_checkpoint(m.net,p)
        m.W=type(m.W)(m.net.W)
        t=replay(m,(a[0],b,mask))
        y=t.sum(0).reshape(-1,4)
        v=y[:,1:3]*[1,-1]
        stats=dict(order=int(sum(y[:,1]>y[:,2])),sign=int((v>0).sum()),effective=int((v>=.8).sum()),wrong=int((v<=-.8).sum()),both=int((v>=.8).all(1).sum()),empty=int(sum(abs(y[:,0])>=.8)),center=int(sum(abs(y[:,3])>=.8)))
        print(k,p,stats,y,flush=True)
        res[k]=dict(weights=str(p),stats=stats,y=y.tolist(),steps=t.tolist())
        (d/'spot.json').write_text(json.dumps(res,indent=2))
