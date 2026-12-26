from retinal_training_set import *
from static_enemy import load_npz
from hashlib import sha256

def collect():
    out=Path('runs/r33-train-props')
    out.mkdir(exist_ok=False)
    used={sha256(f.tobytes()).digest() for f in load_npz(Path('runs/r28-172/0.npz'))['frames']}
    frames=[]; labels=[]
    for n,(kind,offset) in enumerate([(2035,-95),(2035,95),(2018,0),(2011,50)]):
        with stage(out/str(n),kind,238,offset=offset,room=True) as g:
            for a in [0]+[s*x for x in range(2,27,2) for s in (-1,1)]:
                g.turn_to(-a,tol=.05)
                g.settle()
                if abs(a) not in [2,4,10,18,20,26]: continue
                f=g.frame()
                if sha256(f.tobytes()).digest() in used: continue
                frames.append(f)
                labels.append(dict(kind='prop',angle=a,enemy=False,item=kind))
    print(len(labels))
    save_npz(out/'frames.npz',frames=frames)
    save_json(out/'labels.json',labels)

if __name__=='__main__': collect()
