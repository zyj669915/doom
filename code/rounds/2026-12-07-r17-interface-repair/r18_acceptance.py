"""R18 frozen-model, noncombat acceptance; all movement is named-runtime output.

Optics: render a periodic wall in ViZDoom, save the actual calibrated camera
views, and reproject them at prescribed angular phases (open-loop optical
replay). Actions go to a real independent Arena, not the replay camera.
Behavior: fresh live panorama after each actual action. No learned readout.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time, os
from unittest.mock import patch
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import NamedRuntime, ColourConnectome, VISUAL_BASELINE, NEURAL_SUBSTEPS
from colour_controller import DEFAULT_ROOT, read_graph
from hybrid_runtime import GradedT4T5Runtime
from closed_loop import visible_vizdoom_processes, await_closed_engine
import arena
import named

DT, PERIOD = .05, 30.
MODELS = {'original': NamedRuntime, 'graded-t4t5': GradedT4T5Runtime}
MODES = ('biological', 'bci')


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def state_hash(h): return hashlib.sha256(np.ascontiguousarray(h).tobytes()).hexdigest()


def write_json(p, obj):
    def convert(value):
        if isinstance(value,np.generic): return value.item()
        if isinstance(value,np.ndarray): return value.tolist()
        raise TypeError(f'Unsupported report value: {type(value)}')
    p.write_text(json.dumps(obj, indent=2, allow_nan=False, default=convert), encoding='utf-8')


def rotate(rays, degrees):
    """Positive scene motion is left: sample world coordinates az - shift."""
    th = np.deg2rad(degrees); c, s = np.cos(th), np.sin(th)
    x,y,z = rays.T
    return np.column_stack((c*x+s*y, -s*x+c*y, z))


def stripe_map(layout, where):
    """Actual static Doom wall materials, 12 periods in azimuth; no actors."""
    where.mkdir(parents=True, exist_ok=True)
    n = 120; angles = -np.arange(n)*360/n
    radians = np.deg2rad(angles)
    lines=['namespace="ZDoom";']
    for x,y in zip(48+420*np.cos(radians),420*np.sin(radians)):
        lines.append(f'vertex {{x={x:.6f}; y={y:.6f};}}')
    textures = []
    for i, angle in enumerate(angles-180/n):
        name=f'R18{i:03d}'; v=int(round(96+70*np.sin(2*np.pi*angle/PERIOD)))
        textures.append((name,arena.texture((v,v,v))))
        lines.append(f'sidedef {{sector=0; texturemiddle="{name}";}}')
        lines.append(f'linedef {{v1={i}; v2={(i+1)%n}; sidefront={i}; blocking=true;}}')
    lines += ['sector {heightfloor=0; heightceiling=1024; texturefloor="R18BASE"; textureceiling="R18BASE"; lightlevel=255;}',
              'thing {x=48.0; y=0.0; angle=0; type=1; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}']
    p=where/(layout.name+'.wad')
    arena.pack([('MAP01',b''),('TEXTMAP','\n'.join(lines).encode()),('ENDMAP',b''),('TX_START',b''),
                ('R18BASE',arena.texture((96,96,96))),*textures,('TX_END',b'')],p)
    return p


def new_arena(layout, where, stripe=False):
    # Only replace the map factory during construction; never modify Arena.
    if stripe:
        with patch.object(arena,'make_map',stripe_map): return arena.Arena(layout,where)
    return arena.Arena(layout,where)


def capture_views(a):
    original=a.pose(); camera0=a.camera(); views=[]
    for pitch in (0.,-30.,50.):
        a.pitch_to(pitch,tol=.8)
        for offset in (0,60,120,180,240,300):
            a.turn_to(original[2]+offset,tol=.8)
            cam=a.camera(); cam[4]*=a.camera_pitch_sign
            views.append((a.frame(),cam))
    a.turn_to(original[2],tol=.8); a.pitch_to(original[3],tol=.8)
    end=a.pose()
    if (np.linalg.norm(end[:2]-original[:2])>1.5 or abs(arena.wrap(end[2]-original[2]))>1.5
            or abs(end[3]-original[3])>2.5 or max(np.linalg.norm(c[:3]-camera0[:3]) for _,c in views)>1.5):
        raise RuntimeError('Replay capture pose drift outside Arena tolerance')
    return views,original


def retinal_frame(views, pose, directions, shift):
    return arena.project_views(rotate(directions, shift),views,pose[2])


def phase_validation(views, pose, shifts):
    # Independently check measured phase on dense horizontal rays, not the fly
    # columns or motor outputs. A 30-degree fundamental has 12 cycles/turn.
    az=np.arange(720)*.5; rad=np.deg2rad(az)
    rays=np.column_stack((np.cos(rad),np.sin(rad),np.zeros_like(rad)))
    basis=np.exp(-2j*np.pi*az/PERIOD); coeff=[]
    for shift in shifts:
        rgb,mask=retinal_frame(views,pose,rays,shift)
        if not mask.all(): raise RuntimeError('Horizontal reference rays not fully observed')
        lum=rgb.mean(1); coeff.append(np.mean((lum-lum.mean())*basis))
    coeff=np.array(coeff); measured=-np.diff(np.unwrap(np.angle(coeff)))*PERIOD/(2*np.pi)
    wanted=np.diff(shifts)
    return dict(fundamental_min=float(np.min(abs(coeff))), measured_steps=measured.tolist(),
                expected_steps=wanted.tolist(), max_error=float(np.max(abs(measured-wanted))),
                pass_guard=bool(np.min(abs(coeff))>.01 and np.max(abs(wanted))<PERIOD/2
                                and np.max(abs(measured-wanted))<1.0
                                and np.all(np.sign(measured[np.abs(wanted)>0])==np.sign(wanted[np.abs(wanted)>0]))))


def groups_for(net):
    a,m=read_graph(DEFAULT_ROOT); typ=np.asarray(m['strings']['type'])[a['neuron_type']]
    side=np.asarray(m['strings']['side'])[a['neuron_side']]; sc=np.asarray(m['strings']['superclass'])[a['neuron_superclass']]
    groups={f'{t}_{s}':np.flatnonzero((typ==t)&(side==s)) for t in [f'T{k}{q}' for k in (4,5) for q in 'abcd'] for s in ('left','right')}
    groups['VP']=np.flatnonzero(sc=='visual_projection'); groups['DN']=np.asarray(net.dn)
    groups['T4T5']=np.unique(np.concatenate([v for k,v in groups.items() if k.startswith(('T4','T5'))]))
    for mode in MODES:
        groups.update({f'{mode}_{k}':v for k,v in named.resolve_mode(net,mode).items()})
    if not all(len(v) for v in groups.values()): raise RuntimeError('Empty activity group')
    return groups


def runtime_for(net, model, mode, condition):
    r=MODELS[model](net,mode)
    if type(r) is not MODELS[model]: raise RuntimeError('Wrong runtime type')
    if condition in ('silent_t4t5','cut_edges') and model=='graded-t4t5':
        # Experiment-only intervention: zero T4/T5 proxy at every substep;
        # cut_edges additionally removes both graph propagations, not either
        # source graph file. Preserve the same independently reset initial state.
        r.scale=0.
        if condition=='cut_edges': r.W=r.W.__class__(r.W.shape,dtype=r.W.dtype)
    return r


def trial(out, net, groups, model, mode, condition, layout, steps, replay=None):
    out.mkdir(parents=True,exist_ok=False); runtime=runtime_for(net,model,mode,condition)
    runtime.reset(); initial_hash=state_hash(runtime.state)
    initial_graded=state_hash(runtime.g) if model=='graded-t4t5' else None
    ids=np.unique(np.concatenate(list(groups.values()))); rows=[]; frames=[]; rgb_all=[]; mask_all=[]; actual_rgb=[]; actual_mask=[]; states=[]; graded=[]; graded_neutral=[]
    a=new_arena(layout,out/'maps',stripe=replay is not None)
    try:
        initial_pose=a.pose().tolist(); first=None
        for t in range(steps):
            scan_start=a.pose(); start_time=time.monotonic()
            if replay is None:
                rgb,stats=arena.sweep(a,net.directions); mask=np.asarray(stats['visible_mask'],bool)
            else:
                views,pose,shifts=replay; rgb,mask=retinal_frame(views,pose,net.directions,shifts[t]); stats=None
            actual_rgb.append(rgb.copy());actual_mask.append(mask.copy())
            if first is None: first=(rgb.copy(),mask.copy())
            if condition=='frozen': rgb,mask=first
            if condition=='blank': mask=np.zeros_like(mask)
            cmd=runtime.step(rgb,mask,connected=condition!='cut_edges',blank=condition=='blank')
            if model=='graded-t4t5':
                graded.append(runtime.g[runtime.gidx,0].copy()); graded_neutral.append(runtime.neutral_g[runtime.gidx,0].copy())
            u=runtime.action(cmd); submitted=np.zeros(2) if condition=='disabled' else u[:2].copy()
            before=a.pose(); tic0=a.game.get_episode_time(); a.act(submitted); tic1=a.game.get_episode_time(); after=a.pose(); frame=a.frame()
            h=np.asarray(runtime.state).reshape(-1); states.append(h[ids].copy()); rgb_all.append(rgb.copy()); mask_all.append(mask.copy()); frames.append(frame)
            delta=after[:2]-before[:2]; ang=np.deg2rad(after[2]); along=float(delta@np.array([np.cos(ang),np.sin(ang)]))
            rows.append(dict(t=t,model_time=t*DT if replay is not None else None,wall_time=time.monotonic()-start_time,
                             scan_start=scan_start.tolist(),before=before.tolist(),after=after.tolist(),
                             command=u.tolist(),submitted=submitted.tolist(),raw=cmd['raw'],
                             dx=float(np.linalg.norm(delta)),dyaw=float(arena.wrap(after[2]-before[2])),signed_along=along,action_tics=int(tic1-tic0),
                             scan_drift=float(np.linalg.norm(before[:2]-scan_start[:2])),coverage=int(mask.sum()),
                             act=a.last_act,scan=stats,requested_game_event=bool(u[2])))
    finally:
        a.close(); await_closed_engine()
    extra=dict(graded_t4t5_state=np.asarray(graded),graded_neutral_state=np.asarray(graded_neutral),graded_cell_indices=runtime.ridx) if model=='graded-t4t5' else {}
    np.savez_compressed(out/'raw.npz',cell_indices=ids,body_ids=net.body_ids[ids],state=np.asarray(states),
                        input_rgb=np.asarray(rgb_all),input_mask=np.asarray(mask_all),live_rgb=np.asarray(actual_rgb),live_mask=np.asarray(actual_mask),
                        camera_rgb=np.asarray(frames),pose=np.asarray([r['after'] for r in rows]),
                        command=np.asarray([r['command'] for r in rows]),submitted=np.asarray([r['submitted'] for r in rows]),**extra)
    images=[Image.fromarray(f) for f in frames]; images[0].save(out/'actual_camera.gif',save_all=True,append_images=images[1:],duration=100,loop=0)
    raw=np.asarray(states); means={k:raw[:,np.searchsorted(ids,v)].mean(1).astype(float).tolist() for k,v in groups.items()}
    summary=dict(model=model,actual_runtime=type(runtime).__name__,mode=mode,condition=condition,layout=layout.__dict__,training_steps=0,
                 initial_main_state_sha256=initial_hash,initial_graded_state_sha256=initial_graded,
                 map_sha256=digest(out/'maps'/f'{layout.name}.wad'),initial_pose=initial_pose,steps=steps,
                 input_source='actual rendered optical replay' if replay is not None else 'fresh live Doom panorama',
                 intervention='graded proxy clamped to zero each substep' if condition=='silent_t4t5' else ('main W disabled, graded W zero, graded-to-main proxy zero' if condition=='cut_edges' else None),
                 total_motion=sum(r['dx'] for r in rows),total_yaw=sum(r['dyaw'] for r in rows),
                 mean_motion_per_step=sum(r['dx'] for r in rows)/steps,
                 mean_motion_per_action_tic=sum(r['dx'] for r in rows)/max(1,sum(r['action_tics'] for r in rows)),
                 still_fraction=sum(r['dx']<.01 and abs(r['dyaw'])<.1 for r in rows)/steps,
                 forward_steps=sum(r['signed_along']>.01 for r in rows),back_steps=sum(r['signed_along']<-.01 for r in rows),
                 left_steps=sum(r['dyaw']>.1 for r in rows),right_steps=sum(r['dyaw']<-.1 for r in rows),
                 possible_blocked_steps=sum(abs(r['act']['requested_distance'])>.5 and abs(r['act']['settled_forward'])<.1 for r in rows),
                 collision_metric='blocked-motion proxy, not a measured contact event',group_means=means,rows=rows)
    write_json(out/'report.json',summary)
    print(out.name,summary['total_motion'],summary['total_yaw'],flush=True)
    return summary


def provenance(net):
    r14=HERE.parent/'2026-12-06-doom-vision-r14'; r13=HERE.parent/'2026-12-06-connectome-rnn-r13'; live=HERE.parent/'2026-12-07-fly-brain-live'
    _,manifest=read_graph(DEFAULT_ROOT)
    files=[Path(__file__), HERE/'hybrid_runtime.py',HERE/'r18_hybrid_direction.json', r14/'arena.py',r14/'colour_controller.py',r13/'controller.py',
           live/'named.py',live/'named_runtime.py',live/'data/named_calibration_v2.json',named.ROOT/'manifest.json',DEFAULT_ROOT/'eye_directions.npz',
           DEFAULT_ROOT/'optic_lobe_r5_net.npz',DEFAULT_ROOT/'compiled/manifest.json',Path(arena.vzd.__file__).parent/'freedoom2.wad']
    files += [DEFAULT_ROOT/'compiled'/e['file'] for e in manifest['arrays']]
    return dict(training_steps=0,entry=str(Path(__file__).resolve()),python=sys.executable,graph=net.stats,alpha=net.alpha,
                visual_baseline=VISUAL_BASELINE,substeps=NEURAL_SUBSTEPS,files={str(p):digest(p) for p in files},
                decoder_calibration=json.loads((live/'data/named_calibration_v2.json').read_text(encoding='utf-8')),
                graded_transfer_scale=json.loads((HERE/'r18_hybrid_direction.json').read_text(encoding='utf-8'))['transfer_scale'],
                model_classes={k:v.__name__ for k,v in MODELS.items()},action_scope='noncombat movement only; game event recorded but never submitted')


def run(out, suite, steps, phases, speeds, prepare_only):
    out.mkdir(parents=True,exist_ok=False); report=dict(status='PREPARING',trials=[],training_steps=0)
    lock=HERE/'r17_vizdoom_run.lock'; owned=False
    try:
        net=ColourConnectome(); groups=groups_for(net); report['provenance']=provenance(net)
        write_json(out/'provenance.json',report['provenance']); write_json(out/'groups.json',{k:v.tolist() for k,v in groups.items()})
        if prepare_only: report['status']='PREPARED_NOT_RUN'; return
        with lock.open('x',encoding='utf-8') as f: owned=True; f.write(str(os.getpid()))
        report['visible_before']=visible_vizdoom_processes()
        if report['visible_before']: raise RuntimeError('Existing ViZDoom instance; wait for its owner')
        def add(tag,*args,**kwargs):
            result=trial(out/tag,net,groups,*args,**kwargs)
            report['trials'].append({k:v for k,v in result.items() if k not in ('rows','group_means') }|{'path':tag})
            write_json(out/'report.json',report)
        if suite in ('all','optics'):
            stripe=arena.Layout('stripe',1818,0,target=False)
            a=new_arena(stripe,out/'replay_map',stripe=True)
            try: views,pose=capture_views(a)
            finally: a.close(); await_closed_engine()
            np.savez_compressed(out/'actual_replay_views.npz',images=np.asarray([f for f,c in views]),cameras=np.asarray([c for f,c in views]),pose=pose)
            conditions=[(0,0)]+[(direction,speed) for speed in speeds for direction in (-1,1)]
            for phase in np.arange(phases)*PERIOD/phases:
                for direction,speed in conditions:
                    shifts=phase+direction*speed*DT*np.arange(steps)
                    check=phase_validation(views,pose,shifts)
                    tag=f'optic_p{phase:g}_d{direction}_s{speed:g}'
                    write_json(out/(tag+'_phase.json'),check)
                    if not check['pass_guard']: raise RuntimeError('Measured optical phase/alias guard failed: '+tag)
                    for model in MODELS:
                        for mode in MODES:
                            add(f'{tag}_{model}_{mode}',model,mode,'normal',stripe,steps,replay=(views,pose,shifts))
        if suite in ('all','behavior'):
            for label,layout in [('explore',arena.Layout('map',1818,0,target=False)),('left',arena.Layout('map',1818,100)),('right',arena.Layout('map',1818,-100)),('obstacle',arena.Layout('map',1818,100,obstacle_y=0))]:
                for model in MODELS:
                    for mode in MODES:
                        conditions=('normal','frozen','disabled','silent_t4t5','cut_edges','blank') if model=='graded-t4t5' else ('normal',)
                        # Matched six-arm causality experiment on left; other maps baseline behavior.
                        if label!='left': conditions=('normal',)
                        for cond in conditions:
                            add(f'{label}_{model}_{mode}_{cond}',model,mode,cond,layout,steps)
        report['status']='COMPLETE_DATA_COLLECTION'
    except BaseException as exc:
        report['status']='BLOCKED_OR_FAILED'; report['error']=str(exc); raise
    finally:
        if owned:
            try: report['visible_after']=visible_vizdoom_processes()
            except Exception as e: report['process_check_error']=str(e)
            lock.unlink()
        write_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=('all','optics','behavior'),default='all'); p.add_argument('--steps',type=int,default=40)
    p.add_argument('--phases',type=int,default=3); p.add_argument('--speeds',type=float,nargs='+',default=[30,120]); p.add_argument('--prepare-only',action='store_true'); a=p.parse_args()
    if a.steps<2 or a.phases<2 or len(a.speeds)<2 or max(a.speeds)*DT>=PERIOD/2 or min(a.speeds)<=0: p.error('need >=2 steps/phases/speeds, positive speed below Nyquist limit')
    run(a.output,a.suite,a.steps,a.phases,a.speeds,a.prepare_only)
