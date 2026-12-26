from r46_collect import *
from r41_sweep import keys as sweep
from r41_hold import keys as hold
d=out/'target';d.mkdir(exist_ok=True)
log=[]
for seed in [4611,4612,4613,4614,4615,4616]:
    g=open_game(d/f'{seed}.ini',seed)
    try:
        for m,r,limit in [(14,25,210),(15,25,210),(2,12,216),(14,34,186),(15,27,480),(1,30,480),(15,33,480)]:
            if (d/'pause').exists():sys.exit()
            g.set_doom_map('MAP%02d'%m);g.new_episode()
            buttons=[b.name for b in g.get_available_buttons()]
            rows=[];frames=[];t=0
            key=hold if r==12 else sweep
            while t<limit and not g.is_episode_finished() and not g.is_player_dead():
                a=key(t,r)
                step=1
                while t+step<limit and key(t+step,r)==a and (a or step<3):step+=1
                if a:
                    rows.append(dict(keys=a));frames.append(None)
                else:
                    s=g.get_state()
                    if s is None:break
                    objects=[]
                    for l in s.labels:
                        if l.object_category.lower()!='monster' or not 0<l.value<255:continue
                        yy,xx=np.where(s.labels_buffer==l.value)
                        if len(xx):objects.append(dict(name=l.object_name,id=int(l.object_id),area=len(xx),cx=float(xx.min()+xx.max())/2,w=int(np.ptp(xx))+1,h=int(np.ptp(yy))+1))
                    cam=[g.get_game_variable(getattr(v.GameVariable,'CAMERA_'+q)) for q in ['POSITION_X','POSITION_Y','POSITION_Z','ANGLE','PITCH']]
                    rows.append(dict(keys=[],objects=objects,camera=cam,t=t,map=m,route=r))
                    frames.append(s.screen_buffer.copy() if len(objects)==1 else None)
                g.make_action([int(b in a) for b in buttons],step);t+=step
            p=pair(rows);tag=f'm{m:02d}-{r}-{seed}'
            if p:
                i,j=p
                np.savez(d/(tag+'.npz'),frames=[frames[i],frames[j]])
                (d/(tag+'.json')).write_text(json.dumps(rows[i:j+1]))
            log.append([tag,p])
            (d/'log.json').write_text(json.dumps(log))
            print(tag,p,flush=True)
    finally:g.close()
