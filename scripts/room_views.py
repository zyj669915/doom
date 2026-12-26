"""Sample negative training views at fractional camera angles."""
from retinal_training_set import *
from static_enemy import load_npz
from hashlib import sha256

def collect(close=False):
    out=Path('runs/r33-train-near' if close else 'runs/r33-train-room')
    out.mkdir(exist_ok=False)
    used={sha256(f.tobytes()).digest() for f in load_npz(Path('runs/r28-172/0.npz'))['frames']}
    frames=[]; labels=[]
    with stage(out/'blank',0,212,room=True) as g:
        for a in ([-2,2,-4,4,-10,10,-18,18,-20,20,-26,26] if close else range(-28,29,2)):
            for shift in ((-.06,.06,-.1,.1) if close else (-.18,.18,-.38,.38)):
                angle=a+shift
                g.turn_to(-angle,tol=.04)
                g.settle()
                f=g.frame()
                digest=sha256(f.tobytes()).digest()
                if digest in used: continue
                used.add(digest)
                frames.append(f)
                labels.append(dict(kind='empty',angle=angle,enemy=False))
    print(len(labels))
    save_npz(out/'frames.npz',frames=frames)
    save_json(out/'labels.json',labels)

if __name__=='__main__':
    collect('close' in sys.argv)
