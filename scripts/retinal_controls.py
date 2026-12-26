from retinal_training_set import *
def collect_neg():
    root=Path('runs/r33-train-sides')
    root.mkdir(exist_ok=False)
    frames=[]
    labels=[]
    for dist in (204,216):
        for brick in (True,False):
            for k in (0,ALLY,-1):
                path=root/str(len(frames))
                case=uniform_stage(path,dist,0,brick) if k==-1 else stage(path,k,dist,friend=k==ALLY,room=brick)
                with case as game:
                    for a in (0,-7,7,-15,15,-23,23):
                        game.turn_to(-a,tol=.05)
                        game.settle()
                        if abs(a)==15 and brick and k==0: continue
                        frames.append(game.frame())
                        labels.append(dict(kind={0:'empty',ALLY:'marine',-1:'blue'}[k],angle=a,enemy=False,brick=brick,dist=dist))
    save_npz(root/'frames.npz',frames=frames)
    save_json(root/'labels.json',labels)

if __name__=='__main__':
    collect_neg()
