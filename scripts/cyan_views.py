from retinal_training_set import *
from hashlib import sha256
from static_enemy import load_npz

def collect():
    root=Path('runs/r33-train-cyan')
    root.mkdir(exist_ok=False)
    excluded={sha256(f.tobytes()).digest() for f in load_npz(Path('runs/r29-test/frames.npz'))['frames']}
    frames=[]; labels=[]
    for d in (208,212,206,214,209,211):
        for b in (True,False):
            with uniform_stage(root/str(d*2+int(b)),d,0,b) as g:
                for angle in (0,-7,7,-15,15,-23,23):
                    g.turn_to(-angle,tol=.05)
                    g.settle()
                    if abs(angle)!=23: continue
                    f=g.frame()
                    if sha256(f.tobytes()).digest() in excluded: continue
                    frames.append(f)
                    labels.append(dict(kind='blue',angle=angle,enemy=False,brick=b,dist=d))
    print(len(labels))
    save_npz(root/'frames.npz',frames=frames)
    save_json(root/'labels.json',labels)

if __name__=='__main__': collect()
