"""Separate hybrid experiment. Offline x labels for training/scoring only."""
from pathlib import Path
import json, numpy as np, torch
from torch import nn
from r51_beacon import overlay
D=Path('runs/r51')
def model():
    layers=[nn.AvgPool2d(2)]
    for a,b,s in [(3,12,2),(12,24,2),(24,32,1),(32,32,1),(32,32,1)]:
        layers.extend([nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
    return nn.Sequential(*layers,nn.Conv2d(32,1,1),nn.Flatten(1,2))

def features(images):
    return torch.tensor(np.asarray(images)).permute(0,3,1,2).float()/127.5-1

@torch.no_grad()
def locate(net,images):
    val,col=net.eval()(features(images)).amax(1).max(1)
    return (8*col+4).numpy(),val.sigmoid().numpy()

def marked_rgb(net,rgb):
    x,p=locate(net,[rgb])
    return overlay(rgb,(int(x[0]),120) if p[0]>=.5 else None)

def load(split):
    rows=json.loads(Path('runs/r48',split+'.json').read_text())
    frames=[None]*len(rows)
    for path in sorted(set(r['path'] for r in rows)):
        with np.load(Path(path).with_suffix('.npz')) as z:
            a=z['frames']
            for i,r in enumerate(rows):
                if r['path']==path:frames[i]=a[r['idx']]
    x=np.array([-999 if r['cls']=='empty' else 159.5-160*np.tan(np.radians(r['bearing'])) for r in rows])
    return rows,np.stack(frames),x

if __name__=='__main__':
    torch.manual_seed(51);torch.set_num_threads(6)
    tr,imgs,x=load('train')
    print('loaded',flush=True)
    net=model()
    optim=torch.optim.AdamW(net.parameters(),lr=.002)
    data=features(imgs)
    target=torch.tensor(np.exp(-.5*((x[:,None]-np.arange(4,320,8))/11)**2),dtype=torch.float)
    for epoch in range(12):
        for ids in torch.randperm(len(x)).split(32):
            a,t=data[ids],target[ids]
            if torch.rand(())<.5:a,t=a.flip(-1),t.flip(-1)
            y=net(a).amax(1)
            loss=nn.functional.binary_cross_entropy_with_logits(y,t,pos_weight=torch.tensor(4.))
            optim.zero_grad();loss.backward();optim.step()
        print(epoch,float(loss.detach()),flush=True)
    torch.save(net.state_dict(),D/'rgb.pt')
    dv,images,truth=load('dev')
    assert not set(r['m'] for r in tr)&set(r['m'] for r in dv)
    x,p=map(np.concatenate,zip(*(locate(net,b) for b in np.array_split(images,5))))
    out=[]
    for r,xx,pp,xt in zip(dv,x,p,truth):
        out.append(dict(hash=r['hash'],cls=r['cls'],x=int(xx),p=float(pp),true_x=float(xt)))
    (D/'rgb.json').write_text(json.dumps(out,indent=2))
    for k in ['side','empty','center']:
        s=np.array([r['cls']==k for r in dv])
        hit=s&(p>=.5)
        print(k,s.sum(),'detected',hit.sum(),'same side',(hit&((x-160)*(truth-159.5)>0)).sum(),'within16',(hit&(abs(x-truth)<=16)).sum())
