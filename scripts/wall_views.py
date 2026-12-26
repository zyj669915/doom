from retinal_training_set import *
from static_enemy import load_npz
from hashlib import sha256
from unittest.mock import patch
from roster import arena

def collect():
    out=Path('runs/r33-train-walls')
    out.mkdir(exist_ok=False)
    used={sha256(f.tobytes()).digest() for f in load_npz(Path('runs/r28-172/0.npz'))['frames']}
    frames=[]; labels=[]
    original=arena.pack
    for width in (380,388,383,385):
        def build(entries,path):
            entries=list(entries)
            text=entries[1][1].decode()
            assert 'x=384.0;' in text
            entries[1]=('TEXTMAP',text.replace('x=384.0;',f'x={width}.0;').encode())
            original(entries,path)
        with patch.object(arena,'pack',build):
            with stage(out/str(width),0,212,room=True) as g:
                for a in [0]+[s*x for x in range(2,27,2) for s in (-1,1)]:
                    g.turn_to(-a,tol=.05)
                    g.settle()
                    if abs(a) not in [2,4,10,18,20,26]: continue
                    f=g.frame()
                    digest=sha256(f.tobytes()).digest()
                    if digest in used: continue
                    used.add(digest)
                    frames.append(f)
                    labels.append(dict(kind='empty',angle=a,enemy=False,width=width))
    print(len(labels))
    save_npz(out/'frames.npz',frames=frames)
    save_json(out/'labels.json',labels)

if __name__=='__main__': collect()
