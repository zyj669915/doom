"""Stock Freedoom, blind button schedules for data only. No console commands."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import vizdoom as v

pkg=Path(v.__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def open_game(root,labels):
    g=v.DoomGame()
    g.load_config(str(pkg/'scenarios'/'freedoom2.cfg'))
    g.set_doom_game_path(str(pkg/'freedoom2.wad'))
    g.set_doom_config_path(str((root/'native.ini').resolve()))
    g.set_window_visible(False)
    g.set_sound_enabled(False)
    g.set_screen_format(v.ScreenFormat.RGB24)
    g.set_labels_buffer_enabled(labels)
    g.set_seed(371)
    g.init()
    return g

def keys(t,route):
    sign='TURN_RIGHT' if route%2 else 'TURN_LEFT'
    other='TURN_LEFT' if route%2 else 'TURN_RIGHT'
    phase=t%160
    out=[]
    if route<2:
        if phase<44 or 87<=phase<119:out.append('MOVE_FORWARD')
        if 40<=phase<74:out.append(sign)
        if 120<=phase<155:out.append(other)
    elif route==2:
        out.append('TURN_LEFT' if t%180<90 else 'TURN_RIGHT')
    else:
        if phase<94:out.append('MOVE_FORWARD')
        if 94<=phase<123:out.append(sign)
        if phase>=123:out.append('MOVE_LEFT')
    if t%29<4:out.append('USE')
    if route in (1,3) and t%60<4:out.append('ATTACK')
    return out

def capture(g,m,route,steps,annotate):
    g.set_doom_map('MAP%02d'%m);g.new_episode()
    buttons=[b.name for b in g.get_available_buttons()]
    frames=[]; masks=[]; rows=[]
    for t in range(steps):
        if g.is_episode_finished() or g.is_player_dead():break
        if t%6==0:
            s=g.get_state()
            if s is None:break
            f=s.screen_buffer.copy();frames.append(f)
            if annotate:
                objects=[]
                for l in s.labels:
                    if l.object_category.lower()!='monster' or not (0<l.value<255):continue
                    yy,xx=np.where(s.labels_buffer==l.value)
                    if len(xx)==0:continue
                    objects.append(dict(name=l.object_name,id=int(l.object_id),value=int(l.value),area=len(xx),
                        w=int(np.ptp(xx))+1,h=int(np.ptp(yy))+1,cx=float((xx.min()+xx.max())/2),cy=float((yy.min()+yy.max())/2)))
                masks.append(s.labels_buffer.copy())
                rows.append(dict(map=m,route=route,t=t,fov=g.get_game_variable(v.GameVariable.CAMERA_FOV),
                    yaw=g.get_game_variable(v.GameVariable.CAMERA_ANGLE),objects=objects,hash=hashlib.sha256(f).hexdigest()))
        pressed=keys(t,route)
        g.make_action([int(b in pressed) for b in buttons],1)
    return frames,masks,rows

def collect(root,count):
    root.mkdir(exist_ok=True,parents=True)
    g=open_game(root,False)
    try:plain=capture(g,1,0,120,False)[0]
    finally:g.close()
    g=open_game(root,True)
    try:
        check=capture(g,1,0,120,True)[0]
        match=[np.array_equal(x,y) for x,y in zip(plain,check)]
        config=dict(version=v.__version__,wad=sha(pkg/'freedoom2.wad'),config=sha(pkg/'scenarios'/'freedoom2.cfg'),
            match=match,train=list(range(1,17)),dev=list(range(17,21)),routes=count)
        print(config,flush=True)
        (root/'manifest.json').write_text(json.dumps(config,indent=2))
        assert len(match)==len(plain)==len(check) and all(match)
        for r in range(count):
            for m in range(1,21):
                p=root/('m%02d-r%d'%(m,r))
                if p.with_suffix('.json').exists():continue
                f,mask,rows=capture(g,m,r,420,True)
                np.savez_compressed(p.with_suffix('.npz'),frames=f,masks=mask)
                p.with_suffix('.json').write_text(json.dumps(rows))
                print(m,r,len(f),sum(bool(z['objects']) for z in rows),sorted(set(z['fov'] for z in rows)),flush=True)
    finally:g.close()
if __name__=='__main__':collect(Path(sys.argv[1]),int(sys.argv[2]))
