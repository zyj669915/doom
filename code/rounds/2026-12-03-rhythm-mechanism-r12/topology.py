"""Make the boundary and a single matched feedback expansion auditable."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from metrics import P, R10, R11, dump
from flycns.compiled import read_compiled

GRAPH = Path('/root/doom/diagnostics/2026-12-01-full-vision-r5/compiled')
ANNOTATION = Path('/root/doom/data-reference/brain-snapshot-v0/annotations.feather')


def topology(out):
    out.mkdir(parents=True, exist_ok=False)
    graph = read_compiled(GRAPH, verify=True)
    ids = graph['neuron_body_id']
    shape = (len(ids), len(ids))
    count = csr_matrix((graph['csr_count'], graph['csr_indices'], graph['csr_indptr']), shape=shape)
    indexed = pd.read_feather(ANNOTATION, columns=['bodyId', 'type', 'superclass', 'somaSide', 'somaNeuromere']).set_index('bodyId')
    annot = indexed.reindex(ids)
    core = np.asarray([np.flatnonzero(ids == body).item() for body in P['body_ids']])
    driver = np.flatnonzero(ids == P['driver_body_id']).item()
    with np.load(R10/'anatomy/motor_graph.npz') as map10:
        i1_body = int(map10['body_ids'][map10['T1L_I1']].item())
    i1 = np.flatnonzero(ids == i1_body).item()
    downstream = np.asarray(count[core].sum(axis=0)).ravel()
    upstream = np.asarray(count[:, core].sum(axis=1)).ravel()
    meta_core = annot.iloc[core]
    t1 = meta_core['somaNeuromere'].iloc[0]
    side = meta_core['somaSide'].iloc[0]
    candidates = np.flatnonzero((annot['superclass'] == 'vnc_intrinsic') & (annot['somaNeuromere'] == t1)
                               & (annot['somaSide'] == side) & (downstream > 0) & (upstream > 0))
    candidates = candidates[~np.isin(candidates, np.r_[core, i1])]
    rank = candidates[np.lexsort((ids[candidates], -(downstream[candidates]*upstream[candidates])))]
    selected = np.r_[i1, rank[:4]]
    rows = np.r_[driver, core, selected]
    # Core signs are verified independently by the archived MaleCNS reference. The
    # official graph records every other presynaptic sign in the same index space.
    sign = graph['neuron_sign'][rows]
    count_local = count[rows][:, rows].toarray()
    w = count_local*sign[:, None]*.275
    with np.load(R10/'reference_followup/current_MaleCNS_v10.npz') as reference:
        if not np.array_equal(w[:5, :5], reference['weights'].T*.275):
            raise RuntimeError('Expanded graph does not project to the known module')
    if len(rank) < 4 or np.any(sign == 0):
        raise RuntimeError('Insufficient annotated reciprocal relays with usable signs')
    with np.load(R11/'tape/boundary_edges.npz') as edges:
        boundary_ids = edges['source_body_ids']
    meta = indexed.reindex(boundary_ids)
    category = np.full(len(meta), 'unknown', dtype='U32')
    for group in ('descending_neuron', 'ascending_neuron', 'vnc_sensory', 'vnc_motor'):
        category[meta['superclass'] == group] = group
    intrinsic = (meta['superclass'] == 'vnc_intrinsic').to_numpy()
    neuromere = meta['somaNeuromere']
    known = neuromere.notna() & (neuromere != '')
    category[intrinsic & known & (neuromere == t1)] = 'vnc_same_segment'
    category[intrinsic & known & (neuromere != t1)] = 'vnc_cross_segment'
    category[intrinsic & ~known] = 'vnc_segment_unknown'
    np.savez_compressed(out/'topology.npz', body_ids=ids[rows], weights_mV=w, contact_count=count_local,
                        category=category, category_body_ids=boundary_ids)
    relay = [dict(body_id=int(ids[i]), cell_type=str(annot['type'].iloc[i]), sign=float(graph['neuron_sign'][i]),
                  core_to_relay_contacts=int(downstream[i]), relay_to_core_contacts=int(upstream[i])) for i in selected]
    summary = dict(core_t1=str(t1), core_side=str(side), reciprocal_candidates=len(rank), selected=relay,
                   driver_to_module_mV=w[0, 1:5].tolist(), module_to_driver_mV=w[1:5, 0].tolist(),
                   source_count={key: int((category == key).sum()) for key in np.unique(category)})
    dump(out/'topology.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    topology(Path(sys.argv[1]))
