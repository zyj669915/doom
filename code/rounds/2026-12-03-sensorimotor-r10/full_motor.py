"""Preserve the R9 E2 integrator while observing selected VNC and incoming events."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix

from anatomy import save

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-12-03-intrinsic-r8'))
from control import Setup
from flycns.dynamics.lif import Drive, LIFParams, LIFReference

P=json.loads((HERE/'protocol.json').read_text())


class MotorProbe:
    def __init__(self, mapping, exact_inputs=False, additional=None):
        self.setup=Setup()
        self.brain=self.setup.brain
        self.net=self.setup.network
        self.sim=self.brain.sim
        self.dt=self.net.params.dt_ms
        self.data=dict(np.load(mapping/'motor_graph.npz'))
        if additional:
            for name,ids in additional.items():
                start=len(self.data['graph_indices'])
                self.data[name]=np.arange(start,start+len(ids))
                self.data['graph_indices']=np.r_[self.data['graph_indices'],ids]
        self.network_to_lif=np.full(self.setup.graph.n_neurons,-1,dtype=np.int64)
        self.network_to_lif[self.net.spiking_neuron]=np.arange(self.net.n_spiking)
        self.watched=self.network_to_lif[self.data['graph_indices']]
        if np.any(self.watched<0):
            raise RuntimeError('Motor recording includes a graded node')
        self.watched_d=torch.as_tensor(self.watched,device='cuda')
        self.dns=self.watched[self.data['DNg100']]
        self.dns_d=torch.as_tensor(self.dns,device='cuda')
        self.inputs=None
        if exact_inputs:
            W=csr_matrix((self.net.lif_weights_mv,self.net.lif_indices,self.net.lif_indptr),
                          shape=(self.net.n_spiking,self.net.n_spiking)).tocsc()
            found=[]
            for axis,idx in enumerate(self.dns):
                start,end=W.indptr[idx:idx+2]
                found.extend((int(u),axis,float(w)) for u,w in zip(W.indices[start:end],W.data[start:end],strict=True) if w!=0)
            self.inputs=np.asarray(found)
            self.sources=np.unique(self.inputs[:,0].astype(int))
            self.source_dev=torch.as_tensor(self.sources,device='cuda')
            self.body_ids=self.setup.graph['neuron_body_id'][self.net.spiking_neuron]
            self.input_columns=np.searchsorted(self.sources,self.inputs[:,0].astype(int))

    def run(self, inputs, events=None, stop_hz=None, clamp=None, activate=None):
        brain, sim = self.brain, self.sim
        brain.reset()
        if activate:
            brain.lif=sim.lif.start(drive=Drive(activate=activate),seed=0)
        # LIFTorch casts its built-in Drive.events to float32. For FP64, deliver
        # the identical fixed voltage event after advance for non-refractory
        # cells only. These cells are unaffected by the intervening reset slot.
        pulse_tensors={k:(torch.as_tensor(idx,device='cuda'),torch.as_tensor(delta,device='cuda',dtype=brain.lif.v.dtype))
                       for k,(idx,delta) in (events or {}).items()}
        n=len(inputs)*sim.steps_per_graded
        dense=torch.empty((n,len(self.watched)),dtype=torch.bool,device='cuda')
        subsample=round(1/self.dt)
        v=torch.empty((n//subsample,len(self.watched)),device='cuda')
        global_counts=[]
        source_events=[]
        voltage=[]
        conductance=[]
        free=[]
        bridge=[]
        if self.inputs is not None:
            source_events=torch.empty((n,len(self.sources)),dtype=torch.bool,device='cuda')
            voltage=torch.empty((n,2),device='cuda')
            conductance=torch.empty_like(voltage)
            free=torch.empty((n,2),dtype=torch.bool,device='cuda')
            bridge=torch.empty_like(voltage)
        k=0
        exceeded=0
        corrections=[]
        a,_,c=self.net.params.decay()
        for frame in inputs:
            feedback=sim._feedback(brain.rate)/self.net.bridge_gain_hz
            brain.graded=sim.source.step(brain.graded,frame,feedback)
            direct=sim._bridge(sim._relu(brain.graded)-brain.baseline)*sim.dt_lif_s
            for _ in range(sim.steps_per_graded):
                spiked=sim.lif.advance(brain.lif,direct)
                brain.lif.spikes.pop()
                if k in pulse_tensors:
                    idx,delta=pulse_tensors[k]
                    receive=(k-brain.lif.last[idx])>=brain.lif.refractory[idx]
                    brain.lif.v.index_add_(0,idx[receive],delta[receive])
                if clamp and k in clamp:
                    ids=clamp[k]
                    rest=self.net.params.v0_mv
                    threshold=self.net.params.v_th_mv+.1
                    available=(k+1-brain.lif.last[ids])>=brain.lif.refractory[ids]
                    predicted=rest+(brain.lif.v[ids]-rest)*a+brain.lif.g[ids]*c
                    addition=((threshold-predicted)/a).clamp_min(0)*available
                    brain.lif.v.index_add_(0,ids,addition)
                    corrections.append([k,*addition.cpu().tolist()])
                brain.rate=sim._add_spikes(brain.rate*sim.decay,spiked,1./sim.tau_filter_s)
                dense[k]=brain.lif.last[self.watched_d]==k
                global_counts.append(spiked.numel())
                if k%subsample==subsample-1:
                    v[k//subsample]=brain.lif.v[self.watched_d]
                if self.inputs is not None:
                    source_events[k]=brain.lif.last[self.source_dev]==k
                    last=brain.lif.last[self.dns_d]
                    free[k]=(k-last)>=brain.lif.refractory[self.dns_d]
                    voltage[k]=brain.lif.v[self.dns_d]
                    conductance[k]=brain.lif.g[self.dns_d]
                    bridge[k]=direct[self.dns_d]
                k+=1
            if stop_hz is not None and k%1000==0:
                rate=sum(global_counts[-1000:])/(self.net.n_spiking*.1)
                exceeded=exceeded+1 if rate>stop_hz else 0
                if exceeded>=2:
                    break
        spikes=dense[:k].cpu().numpy()
        times,units=np.nonzero(spikes)
        result=dict(step=times.astype(np.int32),spike_unit=units.astype(np.int32),global_spikes=np.asarray(global_counts,dtype=np.int32),
                    voltage_1ms=v[:k//subsample].cpu().numpy(),dt_ms=np.asarray(self.dt),n_steps=np.asarray(k),
                    initial_stop=np.asarray(exceeded>=2),clamp_corrections_mV=np.asarray(corrections))
        if self.inputs is not None:
            pre=source_events[:k].cpu().numpy()
            receivable=free[:k].cpu().numpy()
            delay=self.net.params.delay_steps
            by_sign=np.zeros((k,2,2))
            edge_counts=np.zeros(len(self.inputs),dtype=np.int32)
            edge_deliveries=np.zeros((k,len(self.inputs)),dtype=bool)
            for axis in (0,1):
                for sign in (0,1):
                    use=(self.inputs[:,1]==axis)&((self.inputs[:,2]>0)==(sign==0))
                    emission=pre[:k-delay,self.input_columns[use]]
                    received=emission&receivable[delay:,axis,None]
                    by_sign[delay:,axis,sign]=received@self.inputs[use,2]
                    edge_counts[use]=received.sum(0)
                    edge_deliveries[delay:,use]=received
            result.update(voltage=voltage[:k].cpu().numpy(),g=conductance[:k].cpu().numpy(),
                          free=receivable,bridge=bridge[:k].cpu().numpy(),signed_input=by_sign,
                          edge_counts=edge_counts,edge_deliveries_packbits=np.packbits(edge_deliveries,axis=0),
                          source_spikes_packbits=np.packbits(pre,axis=0))
        return result


def make_events(units,start,end,hz,mv,dt_ms):
    steps=np.rint(np.arange(start,end,1/hz)*1000/dt_ms).astype(int)
    units=np.asarray(units,dtype=np.int64)
    if len(units)==0:
        return {}
    return {int(step):(units,np.full(len(units),mv,dtype=np.float64)) for step in steps}


def direct_control(dt_ms,mv):
    engine=LIFReference(np.zeros(2,dtype=int),np.zeros(0,dtype=int),np.zeros(0))
    drive=Drive(events={100:(np.array([0]),np.array([mv]))})
    s=engine.start(drive)
    adapter=engine.start()
    steps=[]
    for k in range(250):
        reference=engine.advance(s)
        candidate=engine.advance(adapter)
        if k==100 and (k-adapter.last[0])>=adapter.refractory[0]:
            adapter.v[0]+=mv
        np.testing.assert_array_equal(candidate,reference)
        np.testing.assert_array_equal(adapter.v,s.v)
        if len(reference):
            steps.append(k)
    if steps!=[101] or dt_ms!=LIFParams().dt_ms:
        raise RuntimeError(f'Direct stimulus interface failed {steps}')
    return steps


def summary(probe,data):
    k=int(data['n_steps']); t=k*probe.dt/1000
    steps=data['step']; units=data['spike_unit']
    baseline=steps*probe.dt<300.
    recovery=steps*probe.dt>=1900.
    active=~(baseline|recovery)
    groups={}
    for key,col in probe.data.items():
        if key.startswith(('T1','T2','T3')) or key in ('DNg100','matched_sham_left','comparators'):
            include=np.isin(units,col)
            per=np.bincount(units[include&active],minlength=len(probe.watched))[col]
            groups[key]=dict(total=int(include.sum()),baseline=int((include&baseline).sum()),drive=int((include&active).sum()),
                             recovery=int((include&recovery).sum()),motor_or_cell_active=int(np.count_nonzero(per)))
    population=data['global_spikes'].sum()/(t*probe.net.n_spiking)
    drive_counts=data['global_spikes'][(np.arange(k)*probe.dt>=300)&(np.arange(k)*probe.dt<1900)]
    peak=max([float(drive_counts[j:j+1000].sum()/(.1*probe.net.n_spiking)) for j in range(0,len(drive_counts)-999,1000)] or [0])
    return dict(neural_seconds=t, mean_all_hz=float(population), max_drive_100ms_all_hz=peak,
                global_spikes=int(data['global_spikes'].sum()),aborted_for_burst=bool(data['initial_stop']),groups=groups)


def direct(out,mapping,baseline):
    out.mkdir(parents=True,exist_ok=False)
    probe=MotorProbe(mapping)
    q=P['direct']
    observed=direct_control(probe.dt,q['delta_v_mV'])
    save(out/'stimulus_interface.json',{'single_neuron_actual_spike_step':observed,'dt_ms':probe.dt,
                                       'actual_scheme':q,'adapter':'FP64 voltage event equivalent to fixed Drive.events for non-refractory cells',
                                       'initialisation':'R8 verified gray steady state, fresh full LIF/zero feedback seed 0'})
    gray=np.full((round(q['neural_t_s']/probe.sim.dt_graded),probe.net.graded.n_columns),.5)
    arms=[[],probe.dns[:1],probe.dns[1:],probe.dns,probe.watched[probe.data['matched_sham_left']]]
    review={}
    for name,units in zip(q['arms'],arms,strict=True):
        if baseline and name=='gray_no_drive':
            previous=json.loads((baseline/'direct_results.json').read_text())[name]
            if previous['neural_seconds']!=q['neural_t_s'] or previous['requested_pulses_per_unit']:
                raise RuntimeError('Cached gray control mismatch')
            shutil.copyfile(baseline/f'{name}.npz',out/f'{name}.npz')
            review[name]=previous|{'reused_baseline':str(baseline)}
            save(out/'direct_results.json',review)
            continue
        pulses=make_events(units,q['drive_start_s'],q['drive_end_s'],q['event_hz'],q['delta_v_mV'],probe.dt)
        start=time.perf_counter()
        result=probe.run(gray,pulses,q['network_stop']['population_hz'])
        np.savez_compressed(out/f'{name}.npz',**result)
        review[name]=summary(probe,result)|{'elapsed_s':time.perf_counter()-start,'requested_pulses_per_unit':len(pulses),
            'stimulated_BODY':probe.setup.graph['neuron_body_id'][probe.net.spiking_neuron[np.asarray(units,dtype=int)]].astype(int).tolist()}
        save(out/'direct_results.json',review)
        print(name,review[name]['global_spikes'],review[name]['groups']['DNg100'],review[name]['elapsed_s'],flush=True)
        if review[name]['aborted_for_burst']:
            break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('mapping',type=Path)
    p.add_argument('--baseline',type=Path)
    a=p.parse_args()
    direct(a.out,a.mapping,a.baseline)
