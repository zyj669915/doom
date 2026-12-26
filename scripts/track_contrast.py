"""Learn a local contrast profile for low-visibility objects and a negative margin for walls."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tracker import load_npz,read_json,save_npz,save_json,F,GRID,peaks


def profile(frame):
    y=frame[92:156,:,1:].mean(axis=2).astype(np.float32).reshape(16,4,320).mean(1)/255
    d=gaussian_filter1d(y,2,axis=1)-gaussian_filter1d(y,14,axis=1)
    ix=GRID.astype(int)[:,None]+np.arange(-20,21,2)[None,:]
    return d[:,ix].transpose(1,0,2).reshape(len(ix),-1)


def train(out):
    blocks=[]
    def add(frame,error=None):
        target=np.zeros(len(GRID))
        if error is not None:
            delta=GRID-159.5+F*np.tan(np.deg2rad(error))
            target=np.exp(-.5*(delta/6)**2)
        blocks.append((profile(frame),target))
    for folder in ['r28-172','r28-230']:
        for k in (58,0,9104):
            z=load_npz(Path('runs')/folder/f'{k}.npz')
            for a,f in zip(z['angles'],z['frames']):
                add(f,a if k==58 else None)
    for case in ('Spectre','blue'):
        root=Path('runs/r30-first')/case
        frames=load_npz(root/'frames.npz')['frames']
        for f,r in zip(frames,read_json(root/'report.json')['rows']):
            add(f,r['before']['actors'].get('R30Mover',{}).get('error'))
    for f in load_npz(Path('runs/r30-motion-train/motion.npz'))['frames'][-72:]:
        add(f)
    x,y=(np.concatenate(v) for v in zip(*blocks))
    w=np.linalg.solve(x.T@x+.15*np.eye(x.shape[1]),x.T@y)
    save_npz(out/'contrast.npz',w=w)
    for sl in [slice(0,31),slice(93,124),slice(186,222),slice(222,None)]:
        print(np.round(np.percentile([max(a@w) for a,b in blocks[sl]],[0,10,50,90,100]),3))
    cfg=read_json(out/'policy.json')
    cfg.update(contrast=str(out/'contrast.npz'),threshold=.09)
    save_json(out/'hybrid.json',cfg)


if __name__=='__main__':
    train(Path('runs/r30-fit'))
