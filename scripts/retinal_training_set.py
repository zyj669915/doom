"""Training images only. Render the same view with each actor or an empty wall."""
from pathlib import Path
from roster import ROSTER,ALLY,stage,save_json,save_npz
from team_uniform import uniform_stage
import sys

def capture(dist):
    root=Path('runs')/f'r33-train-{dist}'
    root.mkdir(exist_ok=False)
    frames=[]
    labels=[]
    for k in [*ROSTER,ALLY,0,-1]:
        path=root/str(k)
        case=uniform_stage(path,dist,0,True) if k==-1 else stage(path,k,dist,friend=k==ALLY,room=True)
        with case as game:
            if dist in (204,216):
                for a in (0,-7,7):
                    game.turn_to(-a,tol=.05)
                    game.settle()
            for a in (-15,15):
                game.turn_to(-a,tol=.05)
                game.settle()
                assert abs(game.camera()[5]-120)<.1
                frames.append(game.frame())
                labels.append(dict(kind=ROSTER.get(k,{0:'empty',ALLY:'marine',-1:'blue'}.get(k)),angle=a,enemy=k in ROSTER))
        print(dist,k,flush=True)
    save_npz(root/'frames.npz',frames=frames)
    save_json(root/'labels.json',labels)

if __name__=='__main__':
    for d in sys.argv[1:]: capture(int(d))
