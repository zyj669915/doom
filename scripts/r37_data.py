"""R37 stage one. Fixed sensor, raw RGB in. All metadata stays in the offline dataset."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.sparse import csr_matrix
from r36_eval import arena
from controller import DEFAULT_ROOT,eye_directions
ROOT=Path('runs/r37')
RAW=Path('data/r37')
def dump(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def sensor(dirs,radius,fov=90.):
    # Ego-centric projection. A square angular receptor is approximated by averaging the
    # bilinear RGB readings in a fixed pixel window, clipped at frame boundaries.
    focal=160/np.tan(np.deg2rad(fov/2))
    z=dirs[:,0].astype(float)
    u=159.5-focal*dirs[:,1].astype(float)/np.maximum(z,1e-9)
    v=119.5-focal*dirs[:,2].astype(float)/np.maximum(z,1e-9)
    ok=(z>0)&(u>=0)&(v>=0)&(u<=319)&(v<=239)
    ii=[];jj=[];ww=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            x=u+dx;y=v+dy
            k=np.flatnonzero(ok&(x>=0)&(x<=319)&(y>=0)&(y<=239))
            a=x[k].astype(int);b=y[k].astype(int)
            for i,wx in [(a,1-x[k]+a),(np.minimum(a+1,319),x[k]-a)]:
                for j,wy in [(b,1-y[k]+b),(np.minimum(b+1,239),y[k]-b)]:
                    ii.append(k);jj.append(i+320*j);ww.append(wx*wy)
    M=csr_matrix((np.concatenate(ww),(np.concatenate(ii),np.concatenate(jj))),shape=(len(z),320*240))
    M=M.multiply(1./np.maximum(1,np.asarray(M.sum(1)))).tocsr().astype(np.float32)
    M.eliminate_zeros()
    return M,ok

def retina(M,mask,image):
    out=(M@image.reshape(-1,3).astype(np.float32))/255.
    out[~mask]=arena.NEUTRAL_RGB
    return out.clip(0,1)

def describe(row):
    if not row['objects']:return dict(kind='empty',bearing=0.,name='',short=0,area=0,value=-1)
    obj=sorted(row['objects'],key=lambda z:-z['area'])
    o=obj[0]
    angle=lambda a:float(np.rad2deg(np.arctan((159.5-a['cx'])/160)))
    b=angle(o);size=min(o['w'],o['h'])
    conflict=any(angle(j)*b<0 and j['area']>=.25*o['area'] for j in obj[1:])
    kind='small' if size<12 else 'conflict' if conflict else 'middle' if abs(b)<=3 else 'left' if b>0 else 'right'
    return dict(kind=kind,bearing=b,name=o['name'],short=size,area=o['area'],value=o['value'])

def process(p,eyes):
    dest=ROOT/'cache'/p.stem
    if dest.with_suffix('.json').exists():return
    meta=read(p);r=[];rgb=[]
    with np.load(p.with_suffix('.npz')) as z:
        frames=z['frames'];masks=z['masks']
    for i,(row,f,m) in enumerate(zip(meta,frames,masks,strict=True)):
        assert row['fov']==90 and hashlib.sha256(f).hexdigest()==row['hash']
        obj=describe(row)
        rec=dict(**obj,source=p.stem,index=i,hash=row['hash'],map=row['map'],route=row['route'],t=row['t'])
        rgb.append([retina(M,valid,f) for M,valid in eyes])
        if i==0:
            a,b=arena.project_views(dirs,[(f,[0,0,0,0,0,90])],0)
            np.testing.assert_allclose(rgb[-1][0],a,atol=3e-5)
            np.testing.assert_array_equal(b,eyes[0][1])
        if obj['value']>=0:
            label=(m==obj['value']).ravel().astype(np.float32)
            peaks=[float((M@label).max()) for M,ok in eyes]
            rec.update(peak=peaks)
        r.append(rec)
    np.savez_compressed(dest.with_suffix('.npz'),rgb=rgb)
    dump(dest.with_suffix('.json'),r)
def gather(routes):
    rows=[];seen=set()
    for i in range(1,21):
        for j in routes:
            p=ROOT/'cache'/f'm{i:02d}-r{j}.json'
            for r in read(p):
                if r['hash'] in seen:continue
                seen.add(r['hash']);rows.append(r)
    return rows

def select(rows,start,stop,limit,spacing=24):
    groups={}
    for k in ['left','right','empty']:
        d={}
        for r in rows:
            if not start<=r['map']<=stop or r['kind']!=k:continue
            v=d.setdefault((r['map'],r['route']),[])
            if not v or r['t']-v[-1]['t']>=spacing:v.append(r)
        rng=np.random.default_rng(3701)
        for v in d.values():rng.shuffle(v)
        g=list(d);rng.shuffle(g)
        groups[k]=[d[j][i] for i in range(99) for j in g if len(d[j])>i]
    n=min(limit,*[len(v) for v in groups.values()])
    return [r for v in groups.values() for r in v[:n]]
def coverage(rows):
    d={}
    for title,lo,hi in [('tiny',0,8),('small',8,12),('visible',12,999)]:
        a=np.array([r['peak'] for r in rows if 'peak' in r and lo<=r['short']<hi])
        if len(a):d[title]=dict(n=len(a),any_hit=(a>1e-7).mean(0).tolist(),at_least_10pct=(a>=.1).mean(0).tolist(),median=np.median(a,0).tolist())
    return d
if __name__=='__main__':
    import time
    (ROOT/'cache').mkdir(parents=True,exist_ok=True)
    dirs=eye_directions(DEFAULT_ROOT,1771)
    eyes=[sensor(dirs,r) for r in (0,2,4,6)]
    np.save(ROOT/'mask.npy',eyes[0][1])
    count=int(sys.argv[1])
    for j in range(count):
        for i in range(1,21):
            p=RAW/f'm{i:02d}-r{j}.json'
            for _ in range(150):
                if p.exists():break
                time.sleep(2)
            process(p,eyes)
        rows=gather(range(j+1))
        result=dict(routes=j+1,unique=len(rows),coverage=coverage(rows),train=len(select(rows,1,16,999)),dev=len(select(rows,17,20,999)))
        print(result,flush=True)
        dump(ROOT/f'sample{j+1}.json',result)

