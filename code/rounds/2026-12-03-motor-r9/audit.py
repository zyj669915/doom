"""Replay the exact R8 linear decoder, with separate bias counterfactuals."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


R8 = Path('/root/doom-r8/runs')


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    path = R8/'channels/forward_readout.npz'
    model = dict(np.load(path,allow_pickle=False))
    bias = float(model['intercept']-model['center']@model['weight'])
    output = {'zero_count_score':bias,'old_threshold':.5,'conditions':{},'sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest()}}
    journal = {}
    for case in ('far_live','near_live','far_black','near_black'):
        raw = R8/'channels'/f'{case}.npz'
        info = raw.with_suffix('.json')
        counts = np.load(raw)['counts']
        x=np.sqrt(counts[:,:,:2].astype(float)).reshape(len(counts),-1)
        delta=x@model['weight']
        legacy = delta+bias>=.5
        has_activity = x.any(1)
        guarded = legacy & has_activity
        centered = delta>=.5
        observed = json.loads(info.read_text())['rows']
        assert list(legacy)==[r['requested'][1]!=0 for r in observed]
        np.testing.assert_allclose(delta+bias,[r['neural_forward_score'] for r in observed],rtol=0,atol=1.e-12)
        output['conditions'][case] = dict(windows=len(x),old_forward=int(legacy.sum()),with_zero_spikes=int((legacy&~has_activity).sum()),
              with_positive_spike_count=int((legacy&has_activity).sum()), guarded_forward=int(guarded.sum()),
              remove_affine_offset_same_threshold_forward=int(centered.sum()),active_windows=int(has_activity.sum()),
              actual_attack_tics=sum(r['requested'][3]!=0 for r in observed),actual_attack_shots=observed[-1]['shots'])
        output['sha256'].update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (raw,info)})
        journal[case] = np.column_stack((delta+bias,has_activity,legacy,guarded,centered))
    paths = sorted((R8/'collect_final').glob('dev_static_*.json'))
    ranges = [row['range_before'] for p in paths for row in json.loads(p.read_text())['rows']]
    output['development'] = dict(windows=len(ranges),near_at_260=int(np.count_nonzero(np.asarray(ranges)<=260)),
                                 min_range=min(ranges),max_range=max(ranges))
    output['attack_legacy']='MN9 any spike, separate from the offline attack proxy fit'
    output['interpretation']='The explicit zero-activity veto isolates a proven baseline failure. Offset removal at the same raw threshold also changes the operating point on active windows.'
    (out/'legacy_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(out/'legacy_replay.npz',**journal)
    print(json.dumps(output['conditions']),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
