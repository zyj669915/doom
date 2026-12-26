"""Reanalyse earlier data only. These diagnostic probes are never used in a policy."""
import numpy as np,json
from pathlib import Path
from r36_eval import arena
from controller import eye_directions, DEFAULT_ROOT
from r36_probe2 import ridge
def features(root,dirs):
    labels=[];xy=[];sensor=[];correct=[];head=[];width=[];diff=[];tiny=[]
    for p in sorted(root.glob('*.npz')):
        z=np.load(p)
        for f,c,m in zip(z['frames'],z['cams'],json.loads(p.with_suffix('.json').read_text())):
            mons=m['monsters']
            if not mons:continue
            extreme=max(mons,key=lambda d:abs(d['bearing']))
            biggest=max(mons,key=lambda d:d['w']*d['h'])
            labels.append(extreme['bearing'])
            diff.append(extreme['bearing']*biggest['bearing']<0)
            tiny.append(extreme['w']<6)
            width.append(min(biggest['h'],biggest['w']))
            rgb,mask=arena.project_views(dirs,[(f,c)],0)
            sensor.append(rgb.mean(1));head.append(mask.astype(float))
            fixed,_=arena.project_views(dirs,[(f,[0,0,0,0,0,c[5]])],0)
            correct.append(fixed.mean(1))
    return np.array(labels),[np.stack(q) for q in (head,sensor,correct)],dict(different_side=int(sum(diff)),label_width_below_6=int(sum(tiny)),median_short=float(np.median(width)),n=len(diff))
def main():
    dirs=eye_directions(DEFAULT_ROOT,1771)
    d=Path('data/r36')
    tr,x,a=features(d/'train',dirs)
    te,z,b=features(d/'test',dirs)
    r=dict(train=a,old_test=b)
    sub=abs(te)>3
    for name,f,g in zip(['mask_only','world','retinal'],x,z):
        # same row centering as old probe, only for this comparison
        p=ridge(f-f.mean(1,keepdims=True),tr,1e4)(g-g.mean(1,keepdims=True))
        r[name]=dict(acc=float(np.mean(p[sub]*te[sub]>0)),balanced=float(np.mean([np.mean(p[te*s>3]*s>0) for s in [-1,1]])))
    m=json.loads(Path('runs/r36-a/eval-test.json').read_text())
    rows=[j for path in sorted((d/'test').glob('*.json')) if path.with_suffix('.npz').exists() for j in json.loads(path.read_text())]
    p=np.array(m['turns'])[[bool(j['monsters']) for j in rows]]
    r['R36']=dict(acc=float(np.mean(p[sub]*te[sub]>0)),balanced=float(np.mean([np.mean(p[te*s>3]*s>0) for s in [-1,1]])),n=int(sum(sub)),constant=float(max(sum(te>3),sum(te< -3))/sum(sub)))
    f=np.load(d/'train/MAP01.npz')['frames'][0]
    def view(y,base):return arena.project_views(dirs,[(f,[0,0,0,y,0,90])],base)
    a,b=view(0,0);c,e=view(90,0);i,j=view(90,90)
    r['rotated_metadata']=dict(old_mask_changes=int(sum(b!=e)),old_rgb_changes=int(sum(np.any(a!=c,axis=1))),new_rgb_changes=int(sum(np.any(a!=i,axis=1))),visible_columns=int(sum(b)))
    print(r)
    Path('runs/r37').mkdir(exist_ok=True)
    Path('runs/r37/legacy.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
