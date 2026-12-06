"""Diagnostic only: match actual DNg100 and control spike times, not voltage dose."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from anatomy import save
from full_motor import MotorProbe,P,summary


def run(out,mapping):
    out.mkdir(parents=True,exist_ok=False)
    probe=MotorProbe(mapping)
    q=P['direct']
    schedule=np.rint(np.arange(q['drive_start_s'],q['drive_end_s'],1/q['event_hz'])*1000/probe.dt).astype(int)
    gray=np.full((round(q['neural_t_s']/probe.sim.dt_graded),probe.net.graded.n_columns),.5)
    side_map={'DNg100_left':probe.dns[:1],'DNg100_right':probe.dns[1:],'matched_sham':probe.watched[probe.data['matched_sham_left']]}
    save(out/'locked_protocol.json',{'conditions':list(side_map),'schedule_hz':q['event_hz'],'schedule_steps':schedule.tolist(),
                  'meaning':'At each scheduled pulse the adapter makes the following unmodified LIF integration step cross threshold if refractory permits. This artificial voltage correction diagnoses propagation at strictly matched intended spike times, not stimulus physiology.',
                  'baseline':'Previously completed inherited E2 gray trajectory under identical initialization.'})
    results={}
    for name,ids in side_map.items():
        started=time.perf_counter()
        gpu=torch.as_tensor(ids,device='cuda')
        schedule_gpu={int(k):gpu for k in schedule}
        journal=probe.run(gray,stop_hz=q['network_stop']['population_hz'],clamp=schedule_gpu)
        np.savez_compressed(out/f'{name}.npz',**journal)
        active_ids=np.flatnonzero(np.isin(probe.watched,ids))
        observed=journal['step'][np.isin(journal['spike_unit'],active_ids)]
        requested_done=schedule[schedule<int(journal['n_steps'])-1]+1
        observed_scheduled=np.isin(requested_done,observed).sum()
        row=summary(probe,journal)
        corrections=journal['clamp_corrections_mV']
        results[name]=row|dict(requested=len(requested_done),matched_spikes=int(observed_scheduled),
                   total_stimulated_spikes=len(observed),maximum_correction_mV=float(corrections[:,1:].max()) if len(corrections) else 0.,
                   body_id=int(probe.setup.graph['neuron_body_id'][probe.net.spiking_neuron[int(ids[0])]]),runtime_s=time.perf_counter()-started)
        print(name,{k:results[name][k] for k in ('requested','matched_spikes','maximum_correction_mV','max_drive_100ms_all_hz','aborted_for_burst')},flush=True)
        save(out/'results.json',results)
        if row['aborted_for_burst']:
            return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path); p.add_argument('mapping',type=Path)
    a=p.parse_args()
    run(a.out,a.mapping)
