"""Fixed input routes. No use of labels or distance for key choice."""
from r40_collect import *
from r40_split import describe
from r48_inventory import F
def main():
    out=F/'fresh';out.mkdir(exist_ok=True)
    g=open_game(out/'native.ini',4801)
    try:
        for r in range(3):
            for m in [2,10,14,15,24,26,27,1,9,12]:
                p=out/f'm{m:02d}-{r}'
                if p.with_suffix('.json').exists():continue
                g.set_doom_map('MAP%02d'%m);g.new_episode()
                buttons=[b.name for b in g.get_available_buttons()]
                frames=[];rows=[]
                for t in range(0,320,4):
                    if g.is_episode_finished() or g.is_player_dead():break
                    k=t//4
                    move=(7,14,1)[r]
                    a=['MOVE_FORWARD']+(['USE'] if k%5==0 else []) if k<move else ['ATTACK'] if k==move else ['TURN_LEFT' if r==0 else 'TURN_RIGHT'] if (k-move-1)%15<2 else []
                    s=g.get_state()
                    labs=[l for l in s.labels if l.object_category.lower()=='monster' and 0<l.value<255]
                    if len(labs)==1:
                        l=labs[0];yy,xx=np.where(s.labels_buffer==l.value)
                        if len(xx):
                            obj=dict(area=len(xx),cx=float(xx.min()+xx.max())/2,w=int(np.ptp(xx))+1,h=int(np.ptp(yy))+1,name=l.object_name)
                            x=describe(dict(objects=[obj]))
                            if x['cls'] in ('side','center'):
                                cam=[g.get_game_variable(getattr(v.GameVariable,'CAMERA_'+q)) for q in ['POSITION_X','POSITION_Y','POSITION_Z','ANGLE','PITCH']]
                                distance=float(np.hypot(l.object_position_x-cam[0],l.object_position_y-cam[1]))
                                im=s.screen_buffer.copy()
                                assert im.shape==(240,320,3) and g.get_game_variable(v.GameVariable.CAMERA_FOV)==90
                                rows.append(dict(path=str(p.with_suffix('.json')),idx=len(frames),hash=hashlib.sha256(im).hexdigest(),m=m,t=t,obj=int(l.object_id),distance=distance,camera=cam,keys=a,**x))
                                frames.append(im)
                    g.make_action([int(b in a) for b in buttons],4)
                np.savez(p.with_suffix('.npz'),frames=frames)
                p.with_suffix('.json').write_text(json.dumps(rows))
                print(m,r,len(rows),flush=True)
    finally:g.close()
if __name__=='__main__':main()
