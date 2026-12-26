from r49_fit import *
from r20_turn_runtime import AdaptiveTurnRuntime
from probe_visual_target import contrast_input
d=Path('code/rounds/2026-12-07-r17-interface-repair/r20_live_20261208-223621')
cases=[d/f'd{i}_s{j}_r20' for j in (30,120) for i in (1,-1)]
z=[np.load(p/'raw.npz') for p in cases]
rgb=np.stack([a['input_rgb'][:60] for a in z],axis=1).astype('f')
mask=np.stack([a['input_mask'][:60] for a in z],axis=1).astype(bool)
PARENT=Path('runs/r52/white/sup.npz')
m=Fast(PARENT,EDGE)
m.net.W=m.raw.copy();apply_checkpoint(m.net,PARENT)
W=Batch(m.net.W);rt=m.rt;blend=AdaptiveTurnRuntime(m.net,SCALE).reference_blend
rt.W=Batch(rt.W)
ref=rgb[0].copy()
g=np.repeat(rt.grey,8,axis=1);blank=rt.grey.copy()
h=m.net.state(8);raw=[]
for i,(a,b) in enumerate(zip(rgb,mask)):
    ref+=blend*(a-ref)
    ref[~b|~mask[max(i-1,0)]]=a[~b|~mask[max(i-1,0)]]
    x=np.vstack([a,ref]);v=np.vstack([b,b])
    lum=contrast_input(x,v)
    g=rt._advance(g,lum)
    blank=rt._advance(blank,np.full_like(lum[:1],.5))
    p=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(blank[rt.gidx],0))*rt.scale,-1,1)
    drive=m.net.drive(x,visible=v)
    for _ in range(5):
        h[rt.ridx]=p
        h=(1-m.net.alpha)*h+m.net.alpha*np.tanh(W@h+drive)
    raw.append((h[m.dst[0]]-h[m.dst[1]])/SCALE)
    if i%10==9:print(i,flush=True)
r=np.stack(raw)
out={}
for j,path in enumerate(cases):
    old=json.loads((path/'report.json').read_text())
    static=np.clip(r[:,j],-1,1)
    adapt=np.clip(r[:,j]-r[:,j+4],-1,1)
    out[path.name]=[old['movement_yaw'],float(static[:20].mean()),float(static[20:].mean()),float(adapt[20:].mean())]
print(out)
save(Path('runs/r52/white/stripes.json'),out)
np.save('runs/r52/white/stripes.npy',r)

