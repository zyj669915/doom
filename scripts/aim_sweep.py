"""Record independent angular sweeps as training stimuli, with no inference code."""
from live_aim import *

def capture(folder,brick=False):
    folder.mkdir(parents=True,exist_ok=True)
    for k,name in [(0,'empty'),(3001,'DoomImp'),(-1,'blue'),(ALLY,'marine'),*list(ROSTER.items())[1:]]:
        dest=folder/(name+'.npz')
        if dest.exists():continue
        context=uniform_stage(folder/name,210,0,brick) if k==-1 else stage(folder/name,k,210,friend=k==ALLY,room=brick)
        frames=[];angles=[]
        with context as g:
            for a in [np.arange(-16,16.01,.5)[(j*32)%65] for j in range(65)]:
                g.turn_to(-a,tol=.04)
                g.settle()
                frames.append(g.frame())
                angles.append(float(arena.wrap(-g.pose()[2])))
            order=np.argsort(angles)
            angles=np.array(angles)[order]
            frames=np.array(frames)[order]
            assert np.max(abs(np.array(angles)-np.arange(-16,16.01,.5)))<.1
        save_npz(dest,frames=frames,angles=angles)
        print(name,flush=True)
if __name__=='__main__':
    capture(Path('runs/r34-sweep'))

