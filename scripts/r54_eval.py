from r54_dan import *
from numba import njit
names=['frozen','sup','paired','unpaired']
def path(name):return P if name=='frozen' else Q/(name+'.npz')
@njit
def rowsum(out,h,ids,ptr,col,weights):
    for i in range(len(ids)):
        for b in range(32):
            v=np.float32(0)
            for k in range(ptr[i],ptr[i+1]):
                v+=weights[b//8,k]*h[col[k],b]
            out[ids[i],b]=v
class Panel:
    def __init__(self,m):
        ed=np.load(ED)
        self.ids=np.unique(np.r_[m.dst,ed['target']])
        self.w=m.W
        stack=[]
        for k in names:
            setbrain(m,path(k))
            stack.append(m.net.W[self.ids].data.copy())
        rows=m.net.W[self.ids]
        self.args=self.ids,rows.indptr,rows.indices,np.stack(stack)
        setbrain(m,P)
    def __matmul__(self,h):
        out=self.w@h
        rowsum(out,h,*self.args)
        return out
def assess(tag):
    d=Q/tag;meta=json.loads((d/'done.json').read_text())
    world=np.array(meta['world'])
    cases=meta['cases']
    zz=[np.load(d/f'{i}.npz') for i in range(25)]
    yaw=np.stack([z['yaw'] for z in zz],1)
    err=np.stack([z['err'] for z in zz],1)
    assert np.allclose(err,world-yaw)
    act=np.stack([z['act'] for z in zz[:-1]],1)
    out=np.stack([z['out'] for z in zz[:-1]],1)
    assert np.array_equal(act,np.where(abs(out)>=.8,-2*np.sign(out),0))
    assert np.max(abs(np.diff(yaw,axis=1)+act))<.012
    for z in zz:
        for im,shown,e,(_,j,_) in zip(z['raw'],z['frames'],z['err'],cases):
            assert np.array_equal(dot(im,160*np.tan(np.radians(e)) if j!=-2 and abs(e)<45 else None),shown)
    if tag=='dev':
        assert all(np.array_equal(zz[0]['raw'][:8],zz[0]['raw'][j:j+8]) for j in [8,16,24])
    rows=[]
    for i,(k,j,s) in enumerate(cases):
        motion=abs(err[i,1:17])
        ok=(motion<=3.5).sum()>=14 and motion.mean()<=2.5 and np.ptp(yaw[i,:17])>=np.ptp(world[i])*.5
        stop=abs(err[i,-5:]).max()<=2 and np.ptp(yaw[i,-5:])<.05
        rows.append(dict(map=k,profile=j,sign=s,mae=float(motion.mean()),within=int(sum(motion<=3.5)),end=float(err[i,-1]),track=bool(ok),stop=bool(stop),success=bool(ok and stop if s else abs(yaw[i]).max()<.05)))
    def summarize(rr):
        return dict(n=len(rr),mae=float(np.mean([r['mae'] for r in rr])),**{key:sum(r[key] for r in rr) for key in ['track','stop','success']})
    if tag=='dev':
        report={k:summarize(rows[8*i:8*i+8]) for i,k in enumerate(names)}
        best=max(['sup','paired'],key=lambda k:(report[k]['success'],-report[k]['mae']))
        report['winner']=best if report[best]['success']>=7 else None
    elif tag=='exam':
        report={str(j):summarize([r for r in rows if r['profile']==j]) for j in range(-2,3)}
        report['all']=summarize(rows[:24])
        report['passed']=report['all']['success']>=22 and all(report[str(j)]['success']>=(4 if j<0 else 7) for j in range(-2,3))
    else:report=summarize(rows)
    (d/'audit.json').write_text(json.dumps(rows,indent=2))
    (d/'score.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
def main(phase):
    if phase=='dev':
        waitfile(Q/'check.npz')
        m=Fast(P,EDGE);m.W=Panel(m)
        z=np.load(Q/'cache4.npz')
        yy=replay(m,(z['a'],z['b'],z['mask'])).sum(0)
        actual=np.load(Q/'check.npz')
        expected=np.concatenate([actual[k][8*i:8*i+8] for i,k in enumerate(names)])
        np.testing.assert_allclose(yy,expected,atol=1e-5)
        print('mixed vs single max',abs(yy-expected).max(),flush=True)
    else:
        assert phase=='exam'
        winner=json.loads((Q/'dev/score.json').read_text())['winner']
        assert winner in ('sup','paired')
        p=path(winner)
        m=Fast(P,EDGE);setbrain(m,p)
        (Q/'locked.json').write_text(json.dumps(dict(winner=winner,sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
    def brain(frames):return replay(m,encode(m,frames)).sum(0)
    run(phase,phase,brain)
    assess(phase)
if __name__=='__main__':main(sys.argv[1])
