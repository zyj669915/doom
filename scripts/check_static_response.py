from neural_static_fit import *
from response_fit import run,report
from neural_recognition import cases

def exam(folder,paths):
    batch=list(cases(False))
    signs=np.array([np.sign(r['angle']) if r['enemy'] else 0 for f,r in batch])
    folder.mkdir(exist_ok=True)
    for path in paths:
        net,rt,dst,raw=init(path)
        if not (folder/'fixed.npz').exists():
            rgb,m,p=input_series(net,rt,[f for f,r in batch])
            save_npz(folder/'fixed.npz',rgb=rgb,mask=m,proxy=p)
        turns=run(net,rt,dst,load_npz(folder/'fixed.npz'))[0]
        y=15*np.clip(turns,-1,1).sum(0)
        summary=report(y,signs)
        print(path,summary,np.round(y,2),flush=True)
        save_json(folder/(path.parent.name+'-'+path.stem+'.json'),dict(summary=summary,model=str(path),yaw=y.tolist()))
if __name__=='__main__':
    exam(Path('runs/r33-eval'),list(map(Path,sys.argv[1:])))
