from r53_data import *
from contextlib import ExitStack
Q=Path('runs/r54')
P=Q/'frozen/runs/r53/steady.npz'
def launch(slot,level,phase):
    pkg=Path(v.__file__).parent
    g=v.DoomGame()
    g.load_config(str(pkg/'scenarios/freedoom2.cfg'))
    g.set_doom_game_path(str(pkg/('freedoom1.wad' if level.startswith('E') else 'freedoom2.wad')))
    g.set_doom_map(level)
    g.set_doom_config_path(str((Q/(phase+str(slot)+'.ini')).resolve()))
    g.set_labels_buffer_enabled(False);g.set_window_visible(False);g.set_sound_enabled(False)
    g.set_screen_resolution(v.ScreenResolution.RES_320X240);g.set_screen_format(v.ScreenFormat.RGB24)
    g.set_available_buttons([v.Button.TURN_LEFT_RIGHT_DELTA]);g.set_seed(541);g.init()
    g.new_episode();g.make_action([0],10)
    assert g.get_doom_map().upper()==level and abs(g.get_game_variable(v.GameVariable.CAMERA_FOV)-90)<.1
    return g
def conditions(phase):
    if phase=='train':
        maps=['MAP%02d'%k for k in [1,2,3,5,6,7,8,9]]
        profiles=[[1]*16,[1.5]*8+[-1.5]*8]
    elif phase=='dev':
        maps=['MAP04','MAP11','MAP17','MAP20']
        profiles=[[1.25]*16,[1.4]*9+[-1.4]*7]
    elif phase=='exam':
        maps=['E1M1','E2M2','E3M3','E4M4']
        profiles=[[.8]*5+[1.5]*8+[1.1]*3,[1.5]*7+[-1.2]*9,
                  [1.35]*6+[-1.5]*5+[1.2]*5]
    else:raise ValueError(phase)
    cases=[(k,j,s) for k in maps for j in range(len(profiles)) for s in (1,-1)]
    if phase=='dev':cases=[(k,i%2,s) for i,k in enumerate(maps) for s in (1,-1)]*4
    if phase=='exam':cases.extend([(k,j,0) for k in maps for j in (-1,-2)])
    world=np.array([np.r_[0,np.cumsum(s*np.array(profiles[j])),np.full(8,s*sum(profiles[j]))] for _,j,s in cases])
    return cases,world
def run(phase,tag,brain):
    cases,world=conditions(phase)
    d=Q/tag;d.mkdir(exist_ok=True)
    assert not (d/'done.json').exists()
    with ExitStack() as stack:
        gs=[]
        for i,(level,j,s) in enumerate(cases):
            g=launch(i,level,tag);stack.callback(g.close);gs.append(g)
        def angles():return np.array([g.get_game_variable(v.GameVariable.ANGLE) for g in gs])
        ref=angles()
        for step in range(25):
            yaw=(angles()-ref+180)%360-180
            err=world[:,step]-yaw
            raw=np.stack([g.get_state().screen_buffer for g in gs])
            frames=np.stack([dot(im,160*np.tan(np.deg2rad(e)) if j!=-2 and abs(e)<45 else None) for im,e,(_,j,_) in zip(raw,err,cases)])
            data=dict(raw=raw,frames=frames,yaw=yaw,err=err)
            if step<24:
                out=brain(frames)
                act=np.where(abs(out)>=.8,-2*np.sign(out),0)
                data.update(out=out,act=act)
                for g,a in zip(gs,act):g.make_action([float(a)])
            np.savez(d/f'{step}.npz',**data)
            print(tag,step,round(float(abs(err).mean()),3),time.strftime('%H:%M:%S'),flush=True)
    (d/'done.json').write_text(json.dumps(dict(cases=cases,world=world.tolist())))
if __name__=='__main__':
    from r49_fit import replay
    m=Fast(P,EDGE)
    def frozen(images):
        c=encode(m,images)
        return replay(m,c).sum(0)
    run('train','roll',frozen)
