"""Published rate equation on Table 5 MaleCNS roles and independent LIF comparisons."""
import argparse
from dataclasses import replace
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d

from anatomy import save
from flycns.dynamics.lif import Drive,LIFParams,LIFReference
from rhythm import score,phase


T=2.5
ON=.3
OFF=1.9
DT=.001
T_AXIS=np.arange(0,T,DT)


def odefunc(W,a,threshold,tau,cap,current):
    def derivative(t,r):
        total=W@r+current
        return (np.maximum(cap*np.tanh((a/cap)*(total-threshold)),0)-r)/tau
    return derivative


def rate_port(count,sign,size,excited,amplitude,normalized,rtol=2.e-6,atol=5.e-9,draw=None):
    q=len(count)
    W=(count*sign[:,None]).T*.03
    a=np.ones(q)
    threshold=np.full(q,7.5)
    tau=np.full(q,.02)
    cap=np.full(q,200.)
    if draw is not None:
        tau,a,threshold,cap=(np.asarray(v,dtype=float).copy() for v in draw)
    if normalized:
        a/=size
        threshold*=size
    cur=np.zeros(q)
    cur[excited]=amplitude
    # Split at hard stimulus edges so both solvers evaluate the identical pulse.
    y=np.zeros(q); pieces=[]
    for lo,hi,stim in ((0.,ON,np.zeros(q)),(ON,OFF,cur),(OFF,T,np.zeros(q))):
        take=T_AXIS[(T_AXIS>=lo)&(T_AXIS<hi)]
        sol=solve_ivp(odefunc(W,a,threshold,tau,cap,stim),(lo,hi),y,method='RK45',
                      rtol=rtol,atol=atol,t_eval=np.r_[take,hi],max_step=.004)
        if not sol.success or not np.isfinite(sol.y).all():
            raise RuntimeError('Rate integration failed')
        pieces.append(sol.y.T[:-1]); y=sol.y[:,-1]
    return np.concatenate(pieces),W,a,threshold,tau,cap,cur


def eigenspectrum(rate,W,a,threshold,tau,cap,cur):
    state=np.mean(rate[(T_AXIS>=1.4)&(T_AXIS<1.9)],axis=0)
    from scipy.optimize import root
    fn=odefunc(W,a,threshold,tau,cap,cur)
    eq=root(lambda y:fn(1,y),state)
    y=eq.x
    drive=W@y+cur-threshold
    gradient=np.where(drive>0,a*(1-np.tanh((a/cap)*drive)**2),0.)
    J=(gradient[:,None]*W-np.eye(len(y)))/tau[:,None]
    modes=np.linalg.eigvals(J)
    oscillatory=modes[np.argsort(-abs(modes.imag))][:8]
    return {'root_converged':bool(eq.success),'residual_per_second':float(np.linalg.norm(fn(1,y))),
            'modes_per_second':[[float(m.real),float(m.imag),float(abs(m.imag)/(2*np.pi))] for m in oscillatory]}


def local_lif(count,sign,excited,background,dt_ms=.1):
    parm=replace(LIFParams(),dt_ms=dt_ms)
    s,t=np.nonzero(count)
    ptr=np.r_[0,np.cumsum(np.bincount(s,minlength=len(count)))].astype(np.int64)
    weights=count[s,t]*sign[s]*parm.w_syn_mv
    engine=LIFReference(ptr,t,weights,parm)
    steps=round(T*1000/dt_ms)
    pulses={}
    def add(k,who,volts):
        pulses.setdefault(int(k),[]).extend((int(i),float(volts)) for i in who)
    if len(excited):
        for tm in np.arange(ON,OFF,1/30):
            add(round(tm*1000/dt_ms),excited,8.25)
    if background:
        rng=np.random.default_rng(810701)
        for node in np.arange(2,len(count)):
            for k in np.flatnonzero(rng.random(steps)<2*dt_ms/1000):
                add(k,[node],8.25)
    events={k:(np.array([i for i,v in p]),np.array([v for i,v in p])) for k,p in pulses.items()}
    result=engine.run(steps,Drive(events=events),seed=0,trace_neurons=np.arange(len(count)))
    step,unit=result.spike_times()
    rates=np.zeros((len(T_AXIS),len(count)))
    np.add.at(rates,(np.floor(step*dt_ms+1.e-9).astype(int).clip(0,len(T_AXIS)-1),unit),1000.)
    return gaussian_filter1d(rates,8,axis=0),result.traces_mv[round(1/dt_ms)-1::round(1/dt_ms)],step,unit


def summarize(rate,roles,motor):
    active=(T_AXIS>=.6)&(T_AXIS<1.9)
    entries=[score(rate[active,j],DT) for j in range(rate.shape[1])]
    groups={k:{'mean_hz':float(rate[active,j].mean()),'score':entries[j][0],'freq_hz':entries[j][1],
               'amplitude_hz':float(np.ptp(rate[active,j]))} for k,j in roles.items()}
    out={}
    for side,ind in motor.items():
        ids=[j for j in ind if rate[active,j].mean()>=1]
        scores=[entries[j][0] for j in ids]
        pooled=rate[:,ind].sum(1)
        sc,freq=score(pooled[active],DT)
        out[side]={'active_n':len(ids),'n':len(ind),'mean_active_score':float(np.mean(scores)) if scores else 0.,
                   'pooled_freq_hz':freq,'pooled_score':sc,'mean_hz_per_motor':float(pooled[active].mean()/len(ind)),
                   'sustained_three_window_scores':[score(pooled[m],DT)[0] for m in
                          ((T_AXIS>=.6)&(T_AXIS<1.),(T_AXIS>=1.)&(T_AXIS<1.4),(T_AXIS>=1.4)&(T_AXIS<1.9))]}
        order=[roles[f'{side}_{x}'] for x in ('E1','E2','I2')]
        out[side]['core_phase_deg_relative_E1']=phase(rate[active][:,order],DT,freq)
    return dict(nodes=groups,motor=out,peak_baseline_hz=float(rate[T_AXIS<.25].max()),
                peak_recovery_hz=float(rate[T_AXIS>=2.2].max()))


def published_lif(out,ext):
    spec=importlib.util.spec_from_file_location('published_lif',ext/'files/lif_dynamics.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    table=pd.read_csv(ext/'files/wTable_20241118_T1Lminicircuit.csv')
    matrix=np.load(ext/'files/W_20241118_T1Lminicircuit.npy')
    ids=[10093,10707,11751,13905,12686]
    # The notebook takes these five rows, then transposes W to its target-source layout.
    mask=table.bodyId.isin(ids).to_numpy()
    inds=np.flatnonzero(mask)
    chosen=table.bodyId.to_numpy()[inds]
    W=matrix[inds][:,inds].T
    p=dict(V_rest=-.052,V_reset=-.052,V_thresh=-.045,t_refractory=.0022,tau_membrane=.020,
           tau_synaptic=.005,w_synaptic=.000275,t_delay=.0018,membrane_conductance=10e-9,V_init=-.052,
           dt=1e-5,simulation_time=.3,network_input=.15e-9,network_size=len(chosen),network_weights=W)
    base=(chosen==10093).astype(float)
    allout={}
    for name,duration in ('published_duration',.3),('extended',2.5):
        p['simulation_time']=duration
        v,spike=module.run_LIF_network(p,base)
        n=round(1.e-3/p['dt']); divisor=len(spike)//n*n
        rate=gaussian_filter1d(spike[:divisor].reshape(-1,n,len(chosen)).sum(1)*1000.,8,axis=0)
        settled=rate[30:]
        np.savez_compressed(out/f'MANC_{name}.npz',body_ids=chosen,voltage_1ms=v[::n],
                            spike_step=np.nonzero(spike)[0],spike_unit=np.nonzero(spike)[1],rate_hz=rate)
        allout[name]={str(int(k)):{'spikes':int(spike[:,j].sum()),'score_freq':score(settled[:,j],.001)}
                       for j,k in enumerate(chosen)}
    return allout


def main(out,mapping,ext):
    out.mkdir(parents=True,exist_ok=False)
    z=dict(np.load(mapping/'motor_graph.npz'))
    keys=[f'T1{s}_{r}' for s in ('L','R') for r in ('E1','E2','I2')]
    dng=z['DNg100']
    ids=np.unique(np.r_[dng,np.concatenate([z[k] for k in keys]),z['T1L_motor'],z['T1R_motor']])
    N=z['contact_count'][ids][:,ids].astype(float)
    sign=z['neuronal_sign'][ids]
    size=z['volumes'][ids]/z['author_size_median']
    imputed=int(np.count_nonzero(~np.isfinite(size)))
    size=np.where(np.isfinite(size)&(size>0),size,1.)
    position={int(i):j for j,i in enumerate(ids)}
    role={k:position[z[k][0]] for k in keys}
    role.update(DNg100_L=position[dng[0]],DNg100_R=position[dng[1]])
    motor={f'T1{s}':np.asarray([position[i] for i in z[f'T1{s}_motor']]) for s in ('L','R')}
    cases={'none':[],'left':[role['DNg100_L']],'right':[role['DNg100_R']],'bilateral':[role['DNg100_L'],role['DNg100_R']]}
    ledger={}
    for condition,stim in cases.items():
        ledger[condition]={}
        for kind,normalize in (('A_volume_rate',True),('B_unscaled_rate',False)):
            result,*parameters=rate_port(N,sign,size,stim,250.,normalize)
            info=summarize(result,role,motor)
            if kind=='A_volume_rate' and condition=='right':
                test,*_=rate_port(N,sign,size,stim,250.,normalize,rtol=2.e-8,atol=5.e-11)
                info['tight_solver_max_diff_hz']=float(abs(result-test).max())
                info['linearized_dynamics']=eigenspectrum(result,*parameters)
            np.savez_compressed(out/f'{condition}_{kind}.npz',rates=result,t_sec=T_AXIS,body_ids=z['body_ids'][ids])
            ledger[condition][kind]=info
        result,v,step,unit=local_lif(N,sign,stim,False)
        np.savez_compressed(out/f'{condition}_C_E2_lif.npz',rates=result,voltage=v,step=step,unit=unit,
                            t_sec=T_AXIS,body_ids=z['body_ids'][ids])
        ledger[condition]['C_E2_lif']=summarize(result,role,motor)
        print(condition,{k:v['motor'] for k,v in ledger[condition].items()},flush=True)
    sensitivity={}
    # Two locked drives: the public MANC core default of 250 and its 2x sensitivity point, no fitting to rhythms.
    for normalize in (True,False):
        result,*parameters=rate_port(N,sign,size,cases['right'],500.,normalize)
        name='volume' if normalize else 'unscaled'
        np.savez_compressed(out/f'right_500_{name}.npz',rates=result,t_sec=T_AXIS,body_ids=z['body_ids'][ids])
        sensitivity[name]=summarize(result,role,motor)
    bg={}
    for k in ('none','right'):
        rates,v,step,unit=local_lif(N,sign,cases[k],True)
        np.savez_compressed(out/f'{k}_background.npz',rates=rates,voltage=v,step=step,unit=unit)
        bg[k]=summarize(rates,role,motor)
    ledger['D_MANC_author_LIF']=published_lif(out,ext)
    save(out/'reference_results.json',dict(main=ledger,sensitivity_500=sensitivity,background=bg,imputed_size_n=imputed,
        induced_nodes=len(ids),primary_male_core='Supplementary Table 5 highest frequency E1/E2/I2, with both sides of the v1.0 graph',
        rate_stimulus='250 dimensionless units from source CoreCPG config; 500 predeclared sensitivity',
        score_controls={'sin10':score(np.sin(2*np.pi*10*T_AXIS),DT),'flat':score(np.zeros(len(T_AXIS)),DT)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path); p.add_argument('mapping',type=Path); p.add_argument('external',type=Path)
    a=p.parse_args()
    main(a.out,a.mapping,a.external)
