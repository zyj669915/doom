"""Cache training-only visual states from real frames. No target information in inference."""
from neural_static_fit import *
from live_aim import suite,N,ROSTER
BASE=Path('runs/r33-j/regular.npz')
SWEEP=Path('runs/r34-sweep')

def generate(dirs):
    if dirs[0]=='teacher':
        path=np.array([15,15,15,14,12,10,8,6,4,2,1]+[0]*11)
        for name,c in suite().items():
            z=load_npz(SWEEP/(name[:-1]+'.npz'))
            ang=np.sign(c['angle'])*(path if c['kind'] in ROSTER else np.full(len(path),15))
            ix=np.argmin(abs(z['angles'][:,None]-ang),axis=0)
            yield name,z['frames'][ix],ang
    else:
        for folder in dirs:
            for file in sorted(Path(folder).glob('*/report.json')):
                report=read_json(file)
                if report.get('brick'): continue
                frames=load_npz(file.parent/'frames.npz')['frames'][:-1]
                yield file.parent.name,frames,np.array([r['error'] for r in report['rows'][:-1]])

def precompute(folder,dirs):
    folder.mkdir(exist_ok=False)
    net,rt,dst,raw=init(BASE)
    batch=list(generate(dirs))
    names,frames,angles=zip(*batch)
    save_json(folder/'trials.json',dict(names=names,dirs=dirs))
    rt.W=Batch(rt.W)
    g=np.repeat(rt.grey,len(batch),axis=1)
    neutral=rt.grey.copy()
    inputs=[];masks=[];proxies=[]
    for i,step in enumerate(zip(*frames,strict=True)):
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in step)))
        lum=contrast_input(rgb,mask)
        g=rt._advance(g,lum)
        neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        inputs.append(rgb);masks.append(mask);proxies.append(proxy)
        if i%5==0:print(i,len(batch),time.strftime('%T'),flush=True)
    np.savez(folder/'visual.npz',rgb=inputs,mask=masks,proxy=proxies,error=np.array(angles).T)
    print('cached',folder,time.strftime('%T'))

if __name__=='__main__':
    precompute(Path(sys.argv[1]),sys.argv[2:])
