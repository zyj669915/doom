"""R28 static recognition. Scanned retinal windows, sparse visual synapses and exemplar readout."""
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from PIL import Image
from roster import ROSTER,ALLY
from static_enemy import ColourConnectome,load_npz,save_npz,save_json,read_json
F=160/np.tan(np.pi/3)
GRID=np.arange(65,255,2,dtype=np.float32)
ROOT=Path('runs')


def paths():
    net=ColourConnectome()
    d=net.directions
    visible=np.flatnonzero((d[:,0]>0)&(abs(d[:,1])<1.72*d[:,0])&(abs(d[:,2])<1.29*d[:,0]))
    # Retinotopic rescaling of local view; choose distinct existing visual targets.
    W=net.W.tocsc()
    used=set()
    rows=[]
    for col in visible:
        cells=net.inputs[net.input_col==col]
        if not len(cells):
            continue
        for channel in range(3):
            source=cells[channel%len(cells)]
            sl=slice(W.indptr[source],W.indptr[source+1])
            for j in np.argsort(-abs(W.data[sl])):
                target=W.indices[sl][j]
                if target not in used:
                    used.add(target)
                    rows.append((source,target,W.data[sl][j],col,channel))
                    break
    src,dst,w,col,ch=map(np.array,zip(*rows))
    dirs=d[col]
    return dict(source=src,target=dst,original=w,channel=ch,
                dx=-np.arctan2(dirs[:,1],dirs[:,0])*16,dy=-np.arctan2(dirs[:,2],dirs[:,0])*24)


def sense(frame,x,m):
    x=np.asarray(x,dtype=np.float32)[:,None]
    # Each point sees mean green/blue luminance, local detail, and spectral contrast.
    g,b=frame[:,:,1:].astype(np.float32).transpose(2,0,1)/255
    y=.65*g+.35*b
    fields=np.stack([gaussian_filter(y,.72)-.38, y-gaussian_filter(y,2),g-b])
    zoom=np.sqrt(1+((x-159.5)/F)**2)
    u=x+zoom*m['dx']
    v=120+zoom*(m['dy']+5)
    stim=map_coordinates(fields,[np.broadcast_to(m['channel'],u.shape),v,u],order=1,mode='nearest')
    return .75*np.tanh(5*stim)


def samples(roots,m):
    feats=[]
    labels=[]
    for root in roots:
        assert not read_json(root/'config.json').get('test',False)
        for k in [*ROSTER,ALLY,0]:
            z=load_npz(root/f'{k}.npz')
            for frame,angle in zip(z['frames'],z['angles']):
                x=159.5-F*np.tan(np.deg2rad(angle))
                if k==0:
                    if np.ptp(frame)==0:
                        if angle!=z['angles'][0]:
                            continue
                        centers=np.array([159.5])
                    else:
                        centers=GRID
                elif k in ROSTER:
                    centers=x+np.array([-1,0,1])
                else:
                    centers=np.r_[x+np.arange(-16,17,3),GRID[::8]]
                feats.append(sense(frame,centers,m))
                labels.extend([k]*len(centers))
    for folder in ('r26-exam','r27-gameB'):
        for key in ('boxL','boxR','empty','roomEmpty'):
            frame=np.asarray(Image.open(ROOT/folder/key/'000.png'))
            feats.append(sense(frame,GRID,m))
            labels.extend([0]*len(GRID))
    return np.concatenate(feats),np.array(labels)


def learn(x,labels,m):
    import torch
    import torch.nn.functional as fn
    torch.set_num_threads(4)
    torch.manual_seed(28)
    rng=np.random.default_rng(28)
    # Paired contrastive learning on the existing edges. No new connections.
    drive=torch.tensor(x*m['original'],dtype=torch.float32)
    logg=torch.zeros(drive.shape[1],requires_grad=True)
    opt=torch.optim.Adam([logg],lr=.055)
    classes=np.unique(labels)
    indices=[np.flatnonzero(labels==c) for c in classes]
    for step in range(220):
        idx=np.concatenate([rng.choice(i,8,replace=False) for i in indices])
        a=fn.normalize(torch.tanh(drive[idx]*logg.exp()),dim=1,eps=.025)
        sim=a@a.T
        t=torch.tensor(labels[idx])
        same=t[:,None]==t
        diag=torch.eye(len(t),dtype=torch.bool)
        hard=sim.masked_fill(same,-2).amax(1)
        good=sim.masked_fill(~same|diag,-2).amax(1)
        loss=fn.softplus(12*(hard-good+.12)).mean()+.012*(logg**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            logg.clamp_(np.log(.1),np.log(4))
    return np.clip(logg.detach().exp().numpy(),.1,4)


def encode(a,m):
    h=np.tanh(a*m['original']*m['gain'])
    return h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),.025)


def train(out,roots):
    out.mkdir(parents=True,exist_ok=False)
    m=paths()
    a,k=samples(roots,m)
    print('edges',a.shape,flush=True)
    m['gain']=learn(a,k,m)
    save_npz(out/'edges.npz',**{key:m[key] for key in ('gain','original','source','target')})
    save_npz(out/'vision.npz',**m,labels=k,bank=encode(a,m))
    save_json(out/'train.json',dict(roots=list(map(str,roots)),samples=len(k),edges=len(m['gain'])))


def scores(frame,m):
    h=encode(sense(frame,GRID,m),m)
    s=h@m['bank'].T
    classes=[*ROSTER,ALLY,0]
    return np.stack([np.max(s[:,m['labels']==c],axis=1) for c in classes],axis=1)


def predict(s):
    pos=s[:,:len(ROSTER)]
    neg=s[:,len(ROSTER):].max(1)
    margin=pos.max(1)-neg
    # A weak match to every negative is not evidence for a positive.
    # Limit the preference for edges of a large object over its center.
    i=np.argmax(pos.max(1)-.55*np.maximum(neg,.48))
    return dict(kind=int(list(ROSTER)[pos[i].argmax()]),x=float(GRID[i]),score=float(margin[i]),
                similarity=float(pos[i].max()),negative=float(neg[i]))


def evaluate(out,folder):
    m=load_npz(out/'vision.npz')
    rows=[]
    for k in [*ROSTER,ALLY,0]:
        z=load_npz(folder/f'{k}.npz')
        for j,(frame,angle) in enumerate(zip(z['frames'],z['angles'])):
            rows.append(dict(label=k,index=j,angle=float(angle),**predict(scores(frame,m))))
    save_json(out/(folder.name+'.json'),rows)
    for k in [*ROSTER,ALLY,0]:
        group=[r for r in rows if r['label']==k]
        print(k,sum(r['kind']==k for r in group),np.round([r['score'] for r in group],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--train',nargs='+',type=Path)
    p.add_argument('--eval',nargs='+',type=Path)
    args=p.parse_args()
    if args.train:
        train(args.out,args.train)
    for f in args.eval or []:
        evaluate(args.out,f)

