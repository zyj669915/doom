"""Small paired size/heterogeneity comparison and author LIF on the verified MaleCNS motif."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import truncnorm

from anatomy import save
from local_reference import rate_port,T_AXIS
from rhythm import score,phase


def run(out,author,mapping,external):
    out.mkdir(parents=True,exist_ok=False)
    with np.load(author/'I2_500.npz') as arr:
        native_ids=arr['body_id']
        W=arr['signed_weight']
    table=pd.read_csv(external/'files/wTable_20260210_vncRoisOnly.csv').set_index('bodyId')
    median=float(np.nanmedian(table['size']))
    volumes=table.loc[native_ids,'size'].to_numpy(float)/median
    volumes=np.where(np.isfinite(volumes)&(volumes>0),volumes,1.)
    sign=np.where((W<0).any(1),-1.,1.)
    rng=np.random.default_rng(1)
    params=np.stack([truncnorm(-mean/std,np.inf,loc=mean,scale=std).rvs((8,len(W)),random_state=rng)
                     for mean,std in ((.020,.002),(1.,.10),(7.5,.60),(200.,10.))],axis=1)
    records={}
    traces=[]
    for index,p in enumerate(params):
        records[str(index)]={}
        pair=[]
        for kinda,normal in [('volume',True),('unscaled',False)]:
            a,*_=rate_port(abs(W),sign,volumes,[0],500,normal,draw=p)
            select=(T_AXIS>=.6)&(T_AXIS<1.9)
            motors=a[select,4:]
            each=motors.mean(0)>=1.
            scores=[score(x,.001)[0] for x in motors[:,each].T]
            pooled_score,f=score(motors.sum(1),.001)
            records[str(index)][kinda]=dict(pooled_score=pooled_score,frequency_hz=f,active=int(each.sum()),
                    mean_motor_score=float(np.mean(scores)) if len(scores) else 0.,phases=phase(a[select,1:4],.001,f))
            pair.append(a)
        traces.append(pair)
    np.savez_compressed(out/'paired_draws.npz',parameters=params,rates=traces,condition=('volume','unscaled'),body_id=native_ids)
    save(out/'paired_draws.json',dict(drive=500,seed=1,replicates=8,parameters=['tau_s','gain','threshold','cap_Hz'],
                                     normalizations=['author_size_scaling','none'],results=records))
    # Use the same authored LIF equations and dose. Test only one fixed MaleCNS projection target chosen from anatomy.
    n=4+int(np.argmax(abs(W[:4,4:]).sum(0)))
    choose=np.r_[0,1,2,3,n]
    bodies=native_ids[choose]
    w0=W[choose][:,choose].T
    z=dict(np.load(mapping/'motor_graph.npz'))
    loc={int(k):j for j,k in enumerate(z['body_ids'])}
    idx=[loc[int(k)] for k in bodies]
    w1=(z['contact_count'][idx][:,idx]*z['neuronal_sign'][idx,None]).T
    path=external/'files/lif_dynamics.py'
    spec=importlib.util.spec_from_file_location('published_lif',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    p=dict(V_rest=-.052,V_reset=-.052,V_thresh=-.045,t_refractory=.0022,tau_membrane=.020,
           tau_synaptic=.005,w_synaptic=.000275,t_delay=.0018,membrane_conductance=10e-9,V_init=-.052,
           dt=1.e-5,simulation_time=2.5,network_input=.15e-9,network_size=5)
    ref={}
    for condition,w in [('published_mCNS_v09',w0),('current_MaleCNS_v10',w1)]:
        v,s=module.run_LIF_network(p|{'network_weights':w},np.asarray([1,0,0,0,0]))
        divisor=len(s)//100*100
        rate=gaussian_filter1d(s[:divisor].reshape(-1,100,5).sum(1)*1000.,8,axis=0)
        np.savez_compressed(out/f'{condition}.npz',rates=rate,voltage_mV=v[::100]*1000,
                            spike_step=np.nonzero(s)[0],spike_unit=np.nonzero(s)[1],body_ids=bodies,weights=w)
        ref[condition]={'spike_n':s.sum(0).tolist(),'per_unit_score_freq':[score(r[600:1900],.001) for r in rate.T]}
    save(out/'male_author_lif.json',dict(body_ids=bodies.astype(int).tolist(),reference=ref,stimulus_current_nA=.15,
                                       membrane_conductance_nS=10,elapsed_neural_s=2.5))
    print(ref,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('out','author','mapping','external'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.out,a.author,a.mapping,a.external)
