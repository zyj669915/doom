"""Post-score diagnostics only. Never used in model fitting or selection."""
from r38_exam import *
from r37_data import eye_directions,DEFAULT_ROOT

def audit(rows):
    eyes=eye_directions(DEFAULT_ROOT,1771)
    M,valid=sensor(eyes,4)
    M0,_=sensor(eyes,0)
    assert M.shape==(1771,76800)
    samples=[]
    for src in sorted(set(r['source'] for r in rows)):
        with np.load(src) as z:
            masks=z['masks']
        for i,r in enumerate(rows):
            if r['source']!=src or r['kind']=='empty':continue
            label=(masks[r['index']]==r['value']).ravel().astype(np.float32)
            assert label.sum()==r['area']
            q=M@label
            samples.append(dict(i=i,peak=float(q.max()),center=float((M0@label).max()),
                                count=int((q>=.1).sum()),short=r['short'],name=r['name']))
    out=dict(active=int(valid.sum()),n=len(samples),samples=samples)
    if samples:
        out.update(monsters=dict(collections.Counter(x['name'] for x in samples)),
            median_short=float(np.median([x['short'] for x in samples])),
            center_hit=sum(x['center']>1e-7 for x in samples),
            field_hit=sum(x['peak']>1e-7 for x in samples),
            one_tenth=sum(x['count']>0 for x in samples),
            two_receptors=sum(x['count']>=2 for x in samples),
            median_count=float(np.median([x['count'] for x in samples])))
    return out

def main():
    for name,path,field in [('paired',R/'paired/split.json','train'),('exam',R/'exam_split.json','rows')]:
        if not path.exists():continue
        rows=read(path)[field]
        out=audit(rows)
        if name=='exam' and rows:
            t=targets(rows)-1
            val=np.load(R/('test_'+read(R/'frozen.json')['selected']+'.npy')).clip(-15,15).sum(0)
            for k in [0,1,2,4]:
                ids=[x['i'] for x in out['samples'] if x['count']>=k]
                y=t[ids]*val[ids]
                out['at_least_'+str(k)]=dict(n=len(ids),correct=int(sum(y>0)),effective=int(sum(y>=.8)))
        dump(R/(name+'_coverage.json'),out)
        print(name,{k:v for k,v in out.items() if k!='samples'})
if __name__=='__main__':main()
