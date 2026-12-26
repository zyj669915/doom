from aim_sweep import *
if __name__=='__main__':
    root=Path('runs/r34-centers')
    root.mkdir(exist_ok=True)
    for k,name in ROSTER.items():
        dest=root/(name+'.npz')
        if dest.exists():continue
        frames=[];angles=[]
        with stage(root/name,k,210) as game:
            for j in range(49):
                a=-2.4+((j*24)%49)*.1
                game.turn_to(-a,tol=.04)
                game.settle()
                frames.append(game.frame()); angles.append(float(arena.wrap(-game.pose()[2])))
        save_npz(dest,frames=frames,angles=angles)
        print(name,len({f.tobytes() for f in frames}),flush=True)
