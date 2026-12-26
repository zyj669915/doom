"""Offline frozen-brain replay. Use RGB head predictions only, never true_x."""
from r49_fit import Fast,PARENT,EDGE,records,replay,Path,json,check,apply_checkpoint,np
from r51_beacon import overlay
from r46_probe import prepare
d=Path('runs/r51')
rows=records('dev')
import time

m=Fast(PARENT,EDGE)
check(PARENT);m.net.W=m.raw.copy();apply_checkpoint(m.net,PARENT)
m.W=type(m.W)(m.net.W)
def evaluate(y):
    s=np.array([r['cls']=='side' for r in rows])
    v=y[s]*np.sign([r['bearing'] for r in rows if r['cls']=='side'])
    return dict(sign=int(sum(v>0)),effective=int(sum(v>=.8)),wrong=int(sum(v<=-.8)),
        **{k:int(sum(abs(y[[r['cls']==k for r in rows]])>=.8)) for k in ('empty','center')})
out={}
for mode in ('original','cue'):
    if mode=='cue':
        for attempt in range(240):
            if (d/'rgb.json').exists():break
            time.sleep(2)
        pred=json.loads((d/'rgb.json').read_text())
        assert [r['hash'] for r in rows]==[r['hash'] for r in pred]
    ys=[]
    for i in range(0,len(rows),32):
        if mode=='original':
            with np.load(f'runs/r48/batch/dev{i//32}.npz') as z:
                ys.extend(replay(m,(z['a'],z['b'],z['mask'])).sum(0).tolist())
            continue
        imgs=[]
        for r,p in zip(rows[i:i+32],pred[i:i+32]):
            with np.load(Path(r['path']).with_suffix('.npz')) as z:
                rgb=z['frames'][r['idx']]
            imgs.append(overlay(rgb,(p['x'],120) if mode=='cue' and p['p']>=.5 else None))
        a,b,mask=prepare(m,imgs)
        ys.extend(replay(m,(a[0],b,mask)).sum(0).tolist())
        print(mode,len(ys),flush=True)
    out[mode]=dict(stats=evaluate(np.array(ys)),y=ys)
    print(out[mode]['stats'],flush=True)
    (d/'replay.json').write_text(json.dumps(out,indent=2))

