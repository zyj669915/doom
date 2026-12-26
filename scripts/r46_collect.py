"""Open loop natural encounters, filter only after episode."""
from r40_collect import *
from collections import Counter
from r40_split import describe
out=Path('runs/r46')
def pair(rows):
    found=[]
    for i,a in enumerate(rows):
        if a['keys'] or len(a['objects'])!=1:continue
        x=describe(a)
        if x['short']<24 or not 8<=abs(x['bearing'])<=30:continue
        for j in range(i+1,len(rows)):
            b=rows[j]
            if b['keys'] or np.max(abs(np.array(b['camera'])-a['camera']))>1e-4:break
            if len(b['objects'])!=1:continue
            if any(a['objects'][0][k]!=b['objects'][0][k] for k in ['id','name']):continue
            y=describe(b)
            if y['short']<24 or not 8<=abs(y['bearing'])<=30 or y['bearing']*x['bearing']>=0:continue
            if np.ptp([z['camera'] for z in rows[i:j+1]],axis=0).max()>1e-4:continue
            found.append((abs(x['bearing']+y['bearing'])+10*abs(np.log(x['short']/y['short'])),i,j))
    if found:return min(found)[1:]
def play(g,m,r):
    g.set_doom_map('MAP%02d'%m);g.new_episode()
    buttons=[b.name for b in g.get_available_buttons()]
    rows=[];frames=[]
    move=[12,8,18,0,24,15,10,6][r%8]
    for t in range(120):
        if g.is_episode_finished() or g.is_player_dead():break
        k=t-move
        keys=(['MOVE_FORWARD']+(['USE'] if t%6==0 else [])) if k<0 else ['ATTACK'] if k==0 else (['TURN_LEFT' if (r//8+r)%2 else 'TURN_RIGHT'] if (k-1)%18<1+(r//2)%3 else [])
        if keys:rows.append(dict(keys=keys));frames.append(None)
        else:
            s=g.get_state()
            if s is None:break
            objs=[]
            labs=[l for l in s.labels if l.object_category.lower()=='monster' and 0<l.value<255]
            for l in labs:
                yy,xx=np.where(s.labels_buffer==l.value)
                if len(xx):objs.append(dict(name=l.object_name,id=int(l.object_id),area=len(xx),cx=float(xx.min()+xx.max())/2,w=int(np.ptp(xx))+1,h=int(np.ptp(yy))+1))
            cam=[g.get_game_variable(getattr(v.GameVariable,'CAMERA_'+q)) for q in ['POSITION_X','POSITION_Y','POSITION_Z','ANGLE','PITCH']]
            rows.append(dict(keys=[],objects=objs,camera=cam,t=t*4,map=m,route=r))
            frames.append(s.screen_buffer.copy() if len(objs)==1 else None)
        g.make_action([int(b in keys) for b in buttons],4)
    return rows,frames
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    import sys
    batch=int(sys.argv[1]);seed=4610+batch
    d=out/str(seed);d.mkdir(exist_ok=True)
    g=open_game(d/'game.ini',seed)
    log=[]
    try:
        for r in range(12):
            for m in [1,2,14,15,9,10,12,23,26,27]:
                if (d/'pause').exists():sys.exit()
                rows,frames=play(g,m,r+batch*5)
                p=pair(rows);tag=f'm{m:02d}-{r}'
                if p:
                    i,j=p
                    np.savez(d/(tag+'.npz'),frames=[frames[i],frames[j]])
                    (d/(tag+'.json')).write_text(json.dumps(rows[i:j+1]))
                log.append([m,r,p])
                (d/'log.json').write_text(json.dumps(log))
            print(seed,r,Counter(a for a,b,c in log if c),flush=True)
    finally:g.close()
