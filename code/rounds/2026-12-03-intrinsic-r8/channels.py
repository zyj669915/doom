"""Closed-loop probes for the distinct legacy DNpe017 and MN9 channels."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np

from control import Arena, Setup, action_row, bank, make_map, save_json, write_gif
from readout import data_from, dataset, ridge, predict_online

PROTOCOL = {
    'control_tics':30,
    'far_depth':425,
    'near_depth':265,
    'seed':81700,
    'forward_rule':'DNpe017-only development ridge for the forward stimulus proxy; forward +12 at score >= .5',
    'attack_rule':'MN9 any spike in one 100 ms full-CNS observation, the inherited MeasuredReadout rule',
    'turn_and_strafe':0,
    'task_rng_seed_fixed':True,
    'black_block_all_optical_input':True,
    'ablation':'Hard zero applied only to the declared readout command after computing both neural outputs',
}


def forward_model(collection):
    groups = dict(np.load(collection/'groups.npz'))
    dev = data_from(collection)['dev']
    x,rows = dataset(dev,groups['DNpe017'],'ridge')
    y = np.asarray([r['stimulus_visible'] and abs(r['error_before'])<=12 and r['range_before']>260 for r in rows])
    return ridge(x,y,'ridge')


def play(setup, case, output, arm, model):
    arena = Arena(case,make_map(case,output/'wads'),output,0)
    rows,counts,frames = [],[],[]
    if setup:
        setup.brain.reset()
    try:
        for i in range(PROTOCOL['control_tics']):
            image = arena.frame()
            begin = time.perf_counter()
            if arm=='ideal':
                # The positive control drives one physical button per scenario without a neural claim.
                forward = 12. if case.depth==PROTOCOL['far_depth'] else 0.
                attack = 1. if case.depth==PROTOCOL['near_depth'] else 0.
                score,spikes = None,None
            else:
                current = np.zeros_like(image) if arm=='black' else image
                value,_ = setup.observation(current)
                spiking = value.cpu().numpy()
                selected = spiking[:,setup.indices['DNpe017']]
                score = predict_online(model,selected,None)
                spikes = int(spiking[:,setup.indices['MN9']].sum())
                counts.append(np.c_[selected,spiking[:,setup.indices['MN9']]].astype(np.uint16))
                forward,attack = (12. if score>=.5 else 0.),(1. if spikes else 0.)
            requested = (0.,0. if arm=='forward_deleted' else forward,0.,0. if arm=='attack_deleted' else attack)
            elapsed = time.perf_counter()-begin
            if arm=='live' and i%3==0:
                frames.append(image[::2,::2].copy())
            row = action_row(arena,requested)
            row.update(neural_forward_score=score,neural_attack_spikes=spikes,neural_seconds=elapsed,
                       unmasked_forward=forward,unmasked_attack=attack)
            rows.append(row)
            if row['done']:
                break
    finally:
        arena.close()
    key = f'{case.name}_{arm}'
    if counts:
        np.savez_compressed(output/f'{key}.npz',counts=counts)
    if frames:
        write_gif(output/f'{key}.gif',frames)
    summary = dict(tics=len(rows),forward_active=sum(r['requested'][1]!=0 for r in rows),
                   attack_active=sum(r['requested'][3]!=0 for r in rows),joint_active=sum(r['requested'][1]!=0 and r['requested'][3]!=0 for r in rows),
                   range_start=rows[0]['range_before'],range_end=rows[-1]['range_after'],
                   shots=rows[-1]['shots'],hits=rows[-1]['hits'],trial_terminated=rows[-1]['done'])
    save_json(output/f'{key}.json',dict(arm=arm,case=asdict(case),rows=rows,summary=summary))
    print(key,summary,flush=True)
    return summary


def run(out,collection):
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'probe_protocol.json',PROTOCOL)
    spec = {'seed':PROTOCOL['seed'],'angles':[0,0]}
    far,near = bank(spec,'channel')
    far = replace(far,name='far',depth=PROTOCOL['far_depth'])
    near = replace(near,name='near',depth=PROTOCOL['near_depth'])
    model = forward_model(collection)
    np.savez_compressed(out/'forward_readout.npz',**model)
    results = {}
    for case in (far,near):
        results[f'{case.name}_ideal'] = play(None,case,out,'ideal',model)
    if not (results['far_ideal']['range_end']<results['far_ideal']['range_start']-20 and results['near_ideal']['shots']>0):
        save_json(out/'results.json',dict(verdict='BLOCKED',reason='Movement or firing positive control failed',arms=results))
        return
    setup = Setup()
    for case,arm in [(far,'live'),(near,'live'),(far,'black'),(near,'black'),(far,'forward_deleted'),(near,'attack_deleted')]:
        results[f'{case.name}_{arm}'] = play(setup,case,out,arm,model)
        save_json(out/'results.json',dict(verdict='UNVERIFIED',arms=results))
    far_live,near_live = results['far_live'],results['near_live']
    fwd_pass = (far_live['forward_active']>=6 and far_live['range_end']<=far_live['range_start']-20 and
                near_live['forward_active']<=3 and results['far_black']['forward_active']<=3 and
                results['far_forward_deleted']['forward_active']==0)
    attack_pass = (near_live['shots']>0 and far_live['shots']==0 and results['near_black']['shots']==0 and
                   results['near_attack_deleted']['shots']==0)
    independent = fwd_pass and attack_pass and all(results[key]['joint_active']<=3 for key in ('far_live','near_live'))
    save_json(out/'results.json',dict(verdict='PASS' if independent else 'FAIL',arms=results,
              forward_probe='PASS' if fwd_pass else 'FAIL',attack_probe='PASS' if attack_pass else 'FAIL',
              emphasis='legacy named neural channel candidates, one exploratory layout per condition'))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
