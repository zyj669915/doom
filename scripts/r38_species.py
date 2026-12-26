"""Exploratory analysis of appearance shifts. Groups are not randomized."""
from r38_exam import *
def main():
    rows=read(R/'exam_split.json')['rows']
    t=targets(rows)-1
    names=np.array([r['name'] for r in rows])
    train=read(Path('runs/r37/full4/split.json'))['train']
    known=sorted({r['name'] for r in train if r['name']})
    seen=np.isin(names,known)
    groups={'represented':seen,'absent':(~seen)&(t!=0)}
    groups.update({n:names==n for n in sorted(set(names)-{''})})
    out={}
    for tag,ids in groups.items():
        n=int(sum(ids))
        if not n:continue
        v=dict(n=n,left=int(sum(t[ids]>0)),right=int(sum(t[ids]<0)),arms={})
        for k in ('supervised','hybrid','reward'):
            arms=[k] if k=='supervised' else [k+'_'+str(i) for i in SEEDS]
            s=np.stack([np.load(R/f'test_{a}.npy').clip(-15,15).sum(0)[ids]*t[ids] for a in arms])
            v['arms'][k]=dict(sign=float(np.mean(s>0)),direct=float(np.mean(s>=.8)))
        out[tag]=v
        if tag in ('represented','absent'):print(tag,v)
    dump(R/'species.json',dict(known=known,analysis=out))
if __name__=='__main__':main()
