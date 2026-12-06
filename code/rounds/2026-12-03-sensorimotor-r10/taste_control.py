"""Anatomically verified gustatory probe of MN9, without a game action mapping."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix

from anatomy import COMPILED,save,read_compiled
from full_motor import MotorProbe,P


def run(out,mapping):
    out.mkdir(parents=True,exist_ok=False)
    g=read_compiled(COMPILED,verify=True)
    typ=np.asarray(g.strings['type'])[g['neuron_type']]
    sup=np.asarray(g.strings['superclass'])[g['neuron_superclass']]
    body=g['neuron_body_id']
    W=csr_matrix((g['csr_count'],g['csr_indices'],g['csr_indptr']),shape=(g.n_neurons,g.n_neurons))
    # Tastekin et al. place Gr64f in LB3b/c; use the LB3c subset to avoid the LB3b salt overlap.
    # LB3a is a water comparator with originally validated receptor-class correspondence.
    sugar=np.flatnonzero((typ=='LB3c')&(sup=='cb_sensory'))
    water=np.flatnonzero((typ=='LB3a')&(sup=='cb_sensory'))
    mn=np.flatnonzero((typ=='MN9')&(sup=='cb_motor'))
    if not len(sugar) or not len(water) or len(mn)!=2:
        raise RuntimeError('Taste receptor or MN9 official identity failed')
    identities={}
    relay=set()
    for name,idx in [('LB3c_gr64f_subset',sugar),('LB3a_water',water)]:
        direct=W[idx][:,mn].toarray()
        input_count=np.asarray(W[idx].sum(0)).ravel()
        ending=np.asarray(W[:,mn].sum(1)).ravel()
        pts=np.flatnonzero((input_count>0)&(ending>0)&~np.isin(np.arange(len(body)),np.r_[idx,mn]))
        ordering=np.argsort(-np.sqrt(input_count[pts].astype(float)*ending[pts]),kind='stable')[:10]
        select=pts[ordering]
        relay.update(select.tolist())
        details=[{'bodyId':int(body[j]),'type':str(typ[j]),'connections_from_receptor_pool':int(input_count[j]),
                  'connections_to_MN9':int(ending[j]),'transmitter':g.strings['transmitter'][g['neuron_nt'][j]]} for j in select]
        identities[name]={'receptors':body[idx].astype(int).tolist(),'direct_to_MN9_sum':direct.sum(0).astype(int).tolist(),
                          'two_hop_relays_total':len(pts),'strong_relays':details}
    save(out/'taste_mapping.json',dict(mapping=identities,MN9_body=body[mn].astype(int).tolist(),
             note='Type and sign trace to official MaleCNS. Gr64f subset LB3c and water LB3a assignments come from Tastekin et al. Type correspondence does not claim measured glucose responsiveness for each specimen neuron.'))
    probe=MotorProbe(mapping,additional={'taste_LB3c':sugar,'taste_LB3a':water,'taste_relays':np.asarray(sorted(relay))})
    # Initial quiet gray. The 200 Hz Poisson interface matches the BANC diagnostic stimulus scale, not a physiological claim for this subset.
    gray=np.full((200,probe.net.graded.n_columns),.5)
    results={}
    for name,idx in [('baseline',np.asarray([],dtype=int)),('taste_LB3c',sugar),('taste_LB3a',water)]:
        start=time.perf_counter()
        rates={int(lif):200. for lif in probe.network_to_lif[idx]}
        if -1 in rates:
            raise RuntimeError('Nonspiking gustatory receptor mapped into the pulse intervention')
        data=probe.run(gray,activate=rates,stop_hz=P['direct']['network_stop']['population_hz'])
        np.savez_compressed(out/f'{name}.npz',**data)
        counts=np.bincount(data['spike_unit'],minlength=len(probe.watched))
        output=counts[np.isin(probe.data['graph_indices'],mn)]
        results[name]=dict(receptor_spikes=int(counts[probe.data[name]].sum()) if name!='baseline' else 0,
                           receptor_n=len(idx),MN9_spikes=output.tolist(),relay_spikes=int(counts[probe.data['taste_relays']].sum()),
                           overall_spikes=int(data['global_spikes'].sum()),neural_seconds=int(data['n_steps'])*probe.dt/1000,
                           guarded_stop=bool(data['initial_stop']),elapsed_s=time.perf_counter()-start)
        print(name,results[name],flush=True)
        save(out/'taste_results.json',results)
        if results[name]['guarded_stop']:
            break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('mapping',type=Path)
    a=p.parse_args()
    run(a.out,a.mapping)
