"""Build a library of failed in-game views and under-represented approach angles for training."""
from aim_exact import *

def cache(out,dirs):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(BASE);rt.W=Batch(rt.W)
    samples={}
    for folder in dirs:
        for path in sorted(folder.glob('*/report.json')):
            label=path.parent.name[:-1]
            if label not in ROSTER.values(): continue
            doc=read_json(path)
            if doc['summary']['passed']:continue
            arr=load_npz(path.parent/'frames.npz')['frames']
            for j,r in enumerate(doc['rows']):
                a=r['error']
                if abs(a)>15.5 or abs(a)<1.3:continue
                if abs(a)>3 and abs(r.get('command',0))>.045:continue
                samples.setdefault((label,arr[j].tobytes()),[]).append(a)
    for label in ['LostSoul','Zombieman','Revenant','Archvile','Spectre','ShotgunGuy']:
        z=load_npz(SWEEP/(label+'.npz'))
        for frame,a in zip(z['frames'],z['angles']):
            if a>5.2 and a<15 and abs(a-round(a))>.32:
                samples.setdefault((label,frame.tobytes()),[]).append(a)
    frames=[];labels=[]
    for (label,key),aa in samples.items():
        frames.append(np.frombuffer(key,np.uint8).reshape(240,320,3))
        labels.append([label,float(np.mean(aa))])
    save_json(out/'labels.json',labels)
    print('new views',len(labels),flush=True)
    for i in range(0,len(frames),64):
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames[i:i+64])))
        lum=contrast_input(rgb,mask);g=np.repeat(rt.grey,len(rgb),axis=1);neutral=rt.grey.copy()
        for _ in range(18):
            g=rt._advance(g,lum)
            neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        np.savez(out/f'{i}.npz',rgb=rgb,mask=mask,proxy=proxy)
        print(i,time.strftime('%T'),flush=True)
if __name__=='__main__':cache(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
