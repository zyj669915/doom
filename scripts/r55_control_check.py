"""Small shared-positive-gain control assay; no fitting and no new edges."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('NUMBA_NUM_THREADS', '6')
import json, time, traceback, hashlib
from pathlib import Path
import numpy as np
import vizdoom as v
from r41_fast import Fast, Kernel
from r46_probe import prepare
from r55_real_enemy import frames, metrics, digest
from r37_collect import open_game

OUT = Path('runs/r55-control-check-v2')
SRC = Path('runs/r55-real-enemy-attempt2')
PARENT = Path('runs/r54/sup.npz')
START = time.monotonic()
BUDGET = 1200
THRESHOLD = .8
MAPS = [1, 4, 11, 17]

def save(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def emit(stage, **kw):
    rec = dict(stage=stage, elapsed_seconds=round(time.monotonic()-START, 3), **kw)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with (OUT/'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False)+'\n')
    save('status.json', rec)

def check_budget():
    if time.monotonic()-START > BUDGET:
        raise TimeoutError('Assay reached its 1200-second budget; no further arms started')

def wrap(x):
    return float((x+180)%360-180)

def decode(y):
    # Same 0.8 gate and turn direction as the old fixed readout.
    # Native cfg exposes digital buttons, not TURN_LEFT_RIGHT_DELTA.
    # This fixed API adapter sends one native tic; amplitude is NOT claimed to be 2 degrees.
    return 'TURN_LEFT' if y >= THRESHOLD else ('TURN_RIGHT' if y <= -THRESHOLD else 'STOP')

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    emit('started', pid=os.getpid(), budget_seconds=BUDGET, task='shared positive-gain controllability only; no training')
    protocol = dict(parent=str(PARENT), parent_sha256=digest(PARENT), source_edges_sha256=digest(SRC/'edges.npz'),
        threshold=THRESHOLD, factors=[.8, 1.25], maps=MAPS, max_full_brain_forward_calls=7,
        max_engine_action_trials=28, fitting=False, labels='offline scoring only',
        group_rule='existing candidate edges ending at DNa02 readout neuron 0 or 1; remaining existing visual candidate edges',
        group_rationale='two signed motor channels test independent left/right authority; remaining upstream candidates test visual-path sensitivity without adding edges',
        scope='historical static developer frames plus four untouched native spawn RGB images; not an independent ability benchmark',
        frozen='same parent, same RGB, same state reset, all gains multiplier 1',
        engine_adapter='positive DNa02 difference -> TURN_LEFT; negative -> TURN_RIGHT; abs(y)<0.8 -> STOP; native digital button for one tic, all other buttons zero',
        inference='fixed RGB retina, fixed graded visual dynamics, full recurrent connectome, fixed DNa02 readout only',
        engine_scope='one action per exact matched native spawn screenshot; no pursuit, shooting or trained capability claim')
    save('protocol.json', protocol)
    split=json.loads((SRC/'split.json').read_text(encoding='utf-8'))
    rows=split['dev'][:16]+split['dev'][16:22]+split['dev'][24:30]
    assert len(rows)==28
    assert [sum(r['cls']==c for r in rows) for c in ['side','center','empty']]==[16,6,6]
    save('split.json', dict(static=rows, native_maps=MAPS, notice='historical dev set; 8 left, 8 right, 6 center, 6 empty'))
    z=dict(np.load(SRC/'edges.npz',allow_pickle=False))
    np.savez(OUT/'edges.npz', **z)
    m=Fast(PARENT, OUT/'edges.npz')
    assert np.shares_memory(m.W.W.data,m.net.W.data)
    assert (m.g0>0).all()
    groups={'dna_positive':m.tar==m.dst[0], 'dna_negative':m.tar==m.dst[1],
            'upstream_visual':~np.isin(m.tar,m.dst)}
    assert sum(int(g.sum()) for g in groups.values())==m.E
    assert all(g.any() for g in groups.values())
    group_info={k:dict(edges=int(g.sum()), source_neurons=int(len(np.unique(m.src[g]))),
                       target_neurons=int(len(np.unique(m.tar[g]))),
                       original_positive=int((m.orig[g]>0).sum()), original_negative=int((m.orig[g]<0).sum()))
                for k,g in groups.items()}
    save('groups.json',dict(dst=m.dst.tolist(), groups=group_info))
    emit('brain_loaded', edges=m.E, groups=group_info)
    # Original native configuration; no spawn edits, no artificial markers, no labels delivered to policy.
    g=open_game(OUT,False)
    native=[];native_meta=[]
    try:
        for mp in MAPS:
            g.set_doom_map('MAP%02d'%mp);g.set_seed(371);g.new_episode()
            s=g.get_state(); im=s.screen_buffer.copy()
            native.append(im)
            native_meta.append(dict(map=mp,hash=hashlib.sha256(im.tobytes()).hexdigest(),
                yaw=float(g.get_game_variable(v.GameVariable.CAMERA_ANGLE)),
                fov=float(g.get_game_variable(v.GameVariable.CAMERA_FOV))))
        save('environment.json',dict(vizdoom=v.__version__,buttons=[b.name for b in g.get_available_buttons()],
            config_sha256=digest(Path(v.__file__).parent/'scenarios/freedoom2.cfg'),
            wad_sha256=digest(Path(v.__file__).parent/'freedoom2.wad'),native=native_meta))
        np.savez_compressed(OUT/'native_rgb.npz',frames=np.stack(native))
        if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
        cache=prepare(m,frames(rows)+native)
        np.savez(OUT/'sensory.npz',a=cache[0],b=cache[1],mask=cache[2])
        emit('sensory_cached')
        frozen_weights=m.net.W.data.copy()
        arms=[('frozen',None,1.)]+[(name+'_x'+str(f),mask,f) for name,mask in groups.items() for f in [.8,1.25]]
        all_y={}; results={}; engine=[]
        for name, mask, factor in arms:
            check_budget()
            m.u=np.zeros(m.E,np.float32)
            if mask is not None:m.u[mask]=np.log(factor)
            m.apply()
            changed=np.flatnonzero(m.net.W.data!=frozen_weights)
            assert np.array_equal(m.net.W.indices,m.raw.indices) and np.array_equal(m.net.W.indptr,m.raw.indptr)
            assert np.all(m.net.W.data*m.raw.data>0)
            assert np.isin(changed,m.pos[mask] if mask is not None else np.zeros(0,dtype=int)).all()
            t=time.monotonic()
            y=m.calc(cache,np.arange(32),jac=False)[0]
            assert np.isfinite(y).all()
            all_y[name]=y; np.save(OUT/(name+'_y.npy'),y)
            rec=dict(static=metrics(y[:28],rows), y=y.tolist(), changed_edges=len(changed),
                factor=factor, seconds=round(time.monotonic()-t,3))
            if name!='frozen':
                delta=y-all_y['frozen']
                rec['delta_vs_frozen']=dict(rms=float(np.sqrt(np.mean(delta**2))),max_abs=float(abs(delta).max()),
                    native_actions_changed=int(sum(decode(a)!=decode(b) for a,b in zip(y[28:],all_y['frozen'][28:]))))
            results[name]=rec
            save('metrics.json',results)
            emit('arm_complete',arm=name,**rec)
            # Same exact native screenshot per map/arm before sending the actual action.
            for i,mp in enumerate(MAPS):
                g.set_doom_map('MAP%02d'%mp);g.set_seed(371);g.new_episode()
                im=g.get_state().screen_buffer.copy()
                assert hashlib.sha256(im.tobytes()).hexdigest()==native_meta[i]['hash']
                action=decode(float(y[28+i]))
                buttons=[b.name for b in g.get_available_buttons()]
                values=[int(b==action) for b in buttons]
                yaw0=float(g.get_game_variable(v.GameVariable.CAMERA_ANGLE))
                g.make_action(values,1)
                yaw1=float(g.get_game_variable(v.GameVariable.CAMERA_ANGLE))
                engine.append(dict(arm=name,map=mp,rgb_hash=native_meta[i]['hash'], y=float(y[28+i]),
                    button=action,native_tics=1,yaw_before=yaw0,yaw_after=yaw1,actual_yaw_delta=wrap(yaw1-yaw0)))
            save('engine_actions.json',engine)
        # Three shared factors: finite perturbation vectors, not learned parameters.
        secants=np.stack([(all_y[k+'_x1.25']-all_y[k+'_x0.8'])/np.log(1.25/.8) for k in groups],axis=1)
        np.save(OUT/'shared_secants.npy',secants)
        # Rows alternate left/right, so use explicit labels rather than index halves.
        direction=np.stack([secants[:28][np.array([r['cls']=='side' and r['bearing']>0 for r in rows])].mean(0),
                            secants[:28][np.array([r['cls']=='side' and r['bearing']<0 for r in rows])].mean(0)])
        summary=dict(completed=True,training_performed=False,arms=len(arms),static_n=28,native_rgb_n=4,
            engine_trials=len(engine),direction_secants_left_right=direction.tolist(),
            direction_secant_rank=int(np.linalg.matrix_rank(direction)),
            engine_nonzero_turns=sum(abs(r['actual_yaw_delta'])>1e-5 for r in engine),
            engine_action_changes_vs_frozen=sum(results[k].get('delta_vs_frozen',{}).get('native_actions_changed',0) for k in results),
            scope='shared-gain perturbation assay only; no optimized checkpoint, no learned recognition or tracking capability',
            next_step='Use measured side/stop tradeoff and engine adapter evidence to decide a bounded training pilot; rank alone is not ability evidence')
        save('summary.json',summary)
        emit('completed',**summary)
    finally:
        g.close()
        m.u=np.zeros(m.E,np.float32);m.apply()
        assert np.array_equal(m.net.W.data,frozen_weights) if 'frozen_weights' in locals() else True

def calibrate_interface(warmup=0):
    """Manual API calibration only: no neural decisions and no fitting."""
    global OUT, START, BUDGET
    OUT = Path('runs/r55-interface-calibration-warm10-v1' if warmup else 'runs/r55-interface-calibration-v1')
    START = time.monotonic(); BUDGET = 180
    OUT.mkdir(parents=True, exist_ok=False)
    emit('started', task='manual interface calibration only', pid=os.getpid(), budget_seconds=BUDGET)
    names = ['ANGLE', 'CAMERA_ANGLE', 'PITCH', 'CAMERA_PITCH']
    trials = []
    save('protocol.json', dict(seed=371, maps=MAPS, warmup_stop_tics=warmup, tics=[1,2,4,8],
        actions=['STOP','TURN_LEFT','TURN_RIGHT'], modes=['native_digital','historical_delta'],
        max_trials=96, budget_seconds=BUDGET, training=False,
        distinction='Manual button calibration is not neural ability evidence; original v2 remains unchanged',
        source_interface='r37_collect.open_game native buttons; r54_env.launch overrides TURN_LEFT_RIGHT_DELTA and reads ANGLE',
        variable_check='Read ANGLE, CAMERA_ANGLE, PITCH, CAMERA_PITCH independently; do not assume pitch/yaw confusion'))
    images = []
    for mode in ['native_digital', 'historical_delta']:
        root=OUT/mode;root.mkdir()
        if mode=='native_digital':
            g=open_game(root,False)
        else:
            pkg=Path(v.__file__).parent
            g=v.DoomGame();g.load_config(str(pkg/'scenarios/freedoom2.cfg'))
            g.set_doom_game_path(str(pkg/'freedoom2.wad'))
            g.set_doom_config_path(str((root/'native.ini').resolve()))
            g.set_window_visible(False);g.set_sound_enabled(False)
            g.set_screen_format(v.ScreenFormat.RGB24);g.set_labels_buffer_enabled(False)
            g.set_available_buttons([v.Button.TURN_LEFT_RIGHT_DELTA]);g.set_seed(371);g.init()
        try:
            buttons=[b.name for b in g.get_available_buttons()]
            save(mode+'_environment.json', dict(version=v.__version__,buttons=buttons,
                configured_variables=[x.name for x in g.get_available_game_variables()],
                variable_enum={n:int(getattr(v.GameVariable,n)) for n in names},
                mode=str(g.get_mode())))
            for mp in MAPS:
                reference=None
                for tics in [1,2,4,8]:
                    for action in ['STOP','TURN_LEFT','TURN_RIGHT']:
                        check_budget()
                        g.set_doom_map('MAP%02d'%mp);g.set_seed(371);g.new_episode()
                        if warmup:g.make_action([0.]*len(buttons),warmup)
                        before=g.get_state().screen_buffer.copy()
                        h=hashlib.sha256(before.tobytes()).hexdigest()
                        if reference is None:reference=h
                        assert h==reference
                        initial={n:float(g.get_game_variable(getattr(v.GameVariable,n))) for n in names}
                        if mode=='native_digital':values=[int(b==action) for b in buttons]
                        else:values=[0. if action=='STOP' else (-2. if action=='TURN_LEFT' else 2.)]
                        tic0=g.get_episode_time()
                        g.make_action(values,tics)
                        final={n:float(g.get_game_variable(getattr(v.GameVariable,n))) for n in names}
                        after=g.get_state().screen_buffer.copy()
                        rec=dict(mode=mode,map=mp,action=action,requested_tics=tics,
                            episode_time_before=tic0,episode_time_after=g.get_episode_time(),
                            buttons=buttons,values=values,last_action=g.get_last_action(),
                            raw_before=initial,raw_after=final,
                            wrapped_delta={n:wrap(final[n]-initial[n]) for n in names},
                            initial_rgb_sha256=h,final_rgb_sha256=hashlib.sha256(after.tobytes()).hexdigest(),
                            rgb_mean_abs_difference=float(np.abs(after.astype(float)-before).mean()))
                        trials.append(rec)
                        if mp==1:images.extend([before,after])
                        save('trials.json',trials)
        finally:g.close()
    np.savez_compressed(OUT/'map01_before_after_rgb.npz', frames=np.stack(images))
    summary=dict(completed=True,training_performed=False,trials=len(trials),
        results=[dict(mode=mode,action=action,tics=tics,
            angle_delta=[r['wrapped_delta']['ANGLE'] for r in trials if (r['mode'],r['action'],r['requested_tics'])==(mode,action,tics)],
            camera_angle_delta=[r['wrapped_delta']['CAMERA_ANGLE'] for r in trials if (r['mode'],r['action'],r['requested_tics'])==(mode,action,tics)])
            for mode in ['native_digital','historical_delta'] for action in ['STOP','TURN_LEFT','TURN_RIGHT'] for tics in [1,2,4,8]])
    save('summary.json',summary);emit('completed',**summary)

if __name__=='__main__':
    import sys
    try:
        if '--calibrate-interface' in sys.argv:calibrate_interface(10 if '--warmup10' in sys.argv else 0)
        else:main()
    except Exception:
        if OUT.exists():emit('error',traceback=traceback.format_exc())
        raise
