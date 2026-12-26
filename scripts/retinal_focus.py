from retinal_training_set import *
def close():
    root=Path('runs/r33-train-focus')
    root.mkdir(exist_ok=False)
    frames=[]
    labels=[]
    for dist in (206,208,212,214):
        for k in (65,-1,ALLY,9,58):
            path=root/str(len(frames))
            case=uniform_stage(path,dist,0,True) if k==-1 else stage(path,k,dist,friend=k==ALLY,room=True)
            with case as game:
                for a in (0,-7,7,-15,15,-23,23):
                    game.turn_to(-a,tol=.05)
                    game.settle()
                    if k in ROSTER and abs(a)!=15: continue
                    frames.append(game.frame())
                    labels.append(dict(kind=ROSTER.get(k,'marine' if k==ALLY else 'blue'),angle=a,enemy=k in ROSTER,brick=True,dist=dist))
    save_npz(root/'frames.npz',frames=frames)
    save_json(root/'labels.json',labels)
if __name__=='__main__':
    close()
