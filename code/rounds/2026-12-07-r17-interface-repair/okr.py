"""Corrected T08: non-aliased paired direction stimuli, raw layer observations.

No game policy, training, parameter search, or target coordinates. This is an
open-loop diagnostic, not proof of motion tuning in the biological animal.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import ColourConnectome,VISUAL_BASELINE,NEURAL_SUBSTEPS
from colour_controller import read_graph,DEFAULT_ROOT
import named


def run(output,phases_n=8,stim_steps=40):
    net=ColourConnectome();a,m=read_graph(DEFAULT_ROOT);typ=np.asarray(m['strings']['type'])[a['neuron_type']];sc=np.asarray(m['strings']['superclass'])[a['neuron_superclass']]
    groups={'T4':np.flatnonzero(np.char.startswith(typ,'T4')),'T5':np.flatnonzero(np.char.startswith(typ,'T5')),'VP':np.flatnonzero(sc=='visual_projection'),'DN':net.dn}
    indices={mode:named.resolve_mode(net,mode) for mode in named.MODE_SLOTS}
    cal={mode:named.load_decoder(mode).cal for mode in indices}
    rng=np.random.default_rng(8107);phase=rng.uniform(0,2*np.pi,phases_n);az=np.degrees(np.arctan2(net.directions[:,1],net.directions[:,0]));lam=30.;dt=.05
    speeds=(30,-30,120,-120,0)
    assert max(abs(v*dt) for v in speeds)<lam/2
    def frame(v,t):
        lum=VISUAL_BASELINE+.30*np.sin(2*np.pi*(az[None,:]-v*dt*t)/lam+phase[:,None]);return np.repeat(lum[:,:,None],3,axis=2).astype(np.float32)
    # Discrete sequences must be distinct at every non-equivalent direction/speed.
    signatures={v:np.stack([frame(v,t) for t in range(1,5)]) for v in speeds}
    pairs={f'{v}/{w}':float(np.max(abs(signatures[v]-signatures[w]))) for i,v in enumerate(speeds) for w in speeds[i+1:]}
    assert min(pairs.values())>1e-4
    mask=np.ones((phases_n,len(az)),bool);state0=net.state(phases_n)
    for _ in range(12):state0=net.step_rgb(frame(0,0),state0,steps=NEURAL_SUBSTEPS,visible=mask)
    base={mode:state0[idx['right']].sum(0,dtype=np.float64)-state0[idx['left']].sum(0,dtype=np.float64) for mode,idx in indices.items()}
    modes={};layer={};layer_arrays={}
    for v in speeds:
        h=state0.copy();acc={g:np.zeros((len(ids),phases_n),np.float64) for g,ids in groups.items()};raw={mode:[] for mode in indices};commands={mode:[] for mode in indices}
        decoders={mode:[named.NamedDecoder(mode,cal[mode]) for _ in range(phases_n)] for mode in indices}
        for t in range(1,stim_steps+1):
            h=net.step_rgb(frame(v,t),h,steps=NEURAL_SUBSTEPS,visible=mask)
            for g,ids in groups.items():acc[g]+=h[ids]
            for mode,idx in indices.items():
                diff=h[idx['right']].sum(0,dtype=np.float64)-h[idx['left']].sum(0,dtype=np.float64);raw[mode].append(diff)
                commands[mode].append([d.decode(named.group_scores(h[:,i],idx))['turn'] for i,d in enumerate(decoders[mode])])
        layer_arrays[v]={g:arr/stim_steps for g,arr in acc.items()}
        modes[str(v)]={}
        for mode in indices:
            d=np.mean(raw[mode],axis=0);cmd=np.mean(commands[mode],axis=0);correct=None if v==0 else float(np.mean(np.sign(cmd)==np.sign(v)))
            modes[str(v)][mode]=dict(raw_R_minus_L_mean=float(d.mean()),baseline_corrected_mean=float((d-base[mode]).mean()),
                                        world_turn_mean=float(cmd.mean()),world_turn_correct=correct,final_command_saturation=float(np.mean(abs(np.array(commands[mode]))>=.999)),
                                        corrected_direction_fraction=None if v==0 else float(np.mean(np.sign(-(d-base[mode]))==np.sign(v))))
        print(v,modes[str(v)],flush=True)
    for speed in (30,120):
        layer[str(speed)]={g:dict(cells=len(groups[g]),paired_mean_response_l2=float(np.mean(np.linalg.norm(layer_arrays[speed][g]-layer_arrays[-speed][g],axis=0))),
                                   directional_population_mean_diff=float(np.mean(layer_arrays[speed][g]-layer_arrays[-speed][g]))) for g in groups}
    result=dict(engine='offline_real_connectome',training_steps=0,phases=phases_n,stim_steps=stim_steps,stimulus_dt_seconds=dt,wavelength_deg=lam,
                max_shift_deg=max(abs(v*dt) for v in speeds),distinct_sequence_max_diff=pairs,mode_results=modes,layer_paired_response=layer,
                limitation='T4/T5 population difference does not by itself prove preferred-direction tuning; no scene or actuator data.')
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'okr_report.json');p.add_argument('--phases',type=int,default=8);p.add_argument('--steps',type=int,default=40);a=p.parse_args();run(a.output,a.phases,a.steps)
