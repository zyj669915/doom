"""Audit R8 evidence, original gate denials, and same-stimulus engineering replay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from control import R5, command, save_json
from engineering import LocalGraph, frozen_readout
from flycns.compiled import read_compiled
from plasticity import Overlay
from readout import data_from


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def gate_audit(output, runs):
    previous = Path(__file__).resolve().parents[1]/'2026-11-30-playability-r2'
    sys.path.insert(0,str(previous))
    from learning_infra import training_admission
    from training_gate_v2 import training_admission_v2
    sys.path.pop(0)
    channel = read(runs/'channels/results.json')
    supporting = runs/'channels/results.json'
    control = runs/'closed/positive.json'
    config_sha = file_hash(Path(__file__).with_name('protocol.json'))
    outcome = {'turn':'FAIL','forward':channel.get('forward_probe','UNVERIFIED'),'attack':channel.get('attack_probe','UNVERIFIED')}
    denied = {}
    # Even a narrow engineering-channel success would not supply matched biological evidence.
    evidence = {k:{'verified_neural_channel':False,'independent':False,'matched_controls_passed':False,
                   'verdict':outcome[k],'evidence_sha256':file_hash(supporting),
                   'run_version':'r8','gate_config_sha256':config_sha,
                   'files':[str(supporting),str(control)],'files_sha256':{str(p):file_hash(p) for p in (supporting,control)}}
                for k in outcome}
    for name,fn in [('original',lambda:training_admission(evidence)),
                    ('hardened',lambda:training_admission_v2(evidence,'r8',config_sha))]:
        try:
            fn()
        except PermissionError as error:
            denied[name]=str(error)
    assert set(denied)=={'original','hardened'}
    gate = {'verdict':'BLOCKED','reasons':denied,'candidate_outcomes':outcome,'original_gate_sha256':file_hash(previous/'learning_infra.py'),
            'hardened_gate_sha256':file_hash(previous/'training_gate_v2.py'),'real_full_cns_edges_updated':0,
            'real_full_cns_training_steps':0}
    save_json(output/'gate.json',gate)
    return gate


def audit_engineering(output, runs, data):
    tracking = runs/'engineering_fixed_inputs'
    graph = read_compiled(R5/'compiled',verify=True)
    local = dict(np.load(tracking/'local_graph.npz'))
    plastic = dict(np.load(tracking/'plastic_edges.npz'))
    declared = read(Path(__file__).with_name('engineering_protocol.json'))
    receptor_grid = np.asarray(declared['receptor_azimuth_grid'])
    assert len(local['sensor_columns'])<=len(receptor_grid)*declared['receptors_per_azimuth']
    assert np.all(np.min(abs(local['sensor_azimuth'][:,None]-receptor_grid),axis=1)<declared['receptor_max_azimuth_delta'])
    ptr,indices,count,sign = [graph[name] for name in ('csr_indptr','csr_indices','csr_count','neuron_sign')]
    origin,destination = (local['full_graph_index'][local[key]] for key in ('src','dst'))
    assert len(np.unique(np.stack([origin,destination]).T,axis=0))==len(origin)
    assert np.array_equal(local['body'],graph['neuron_body_id'][local['full_graph_index']])
    for i,(a,b) in enumerate(zip(origin,destination,strict=True)):
        section = slice(ptr[a],ptr[a+1])
        true_neighbors = indices[section]
        contact = count[section][true_neighbors==b]
        assert len(contact)==1 and contact[0]==local['count'][i] and sign[a]==local['sign'][i]
    assert np.array_equal(local['body'][local['src'][plastic['indices']]],plastic['pre_body'])
    assert np.array_equal(local['body'][local['dst'][plastic['indices']]],plastic['post_body'])
    result = read(tracking/'result.json')
    assert file_hash(tracking/'frozen_readout.npz')==result['controller_sha256']['frozen_readout.npz']
    for key in ('engineering.py','control.py','protocol.json','engineering_protocol.json'):
        assert file_hash(Path(__file__).with_name(key))==result['controller_sha256'][key]

    source_rewards = []
    for arm in ('aligned','frozen','shuffled'):
        records = [read(p) for p in sorted((tracking/arm/'training').glob('*.json'))]
        rows = [r for rec in records for r in rec['rows']]
        assert len(rows)==result['arms'][arm]['training_game_steps']==64
        observed_reward = np.asarray([r['supplied_reward'] for r in rows])
        if arm=='aligned':
            np.testing.assert_equal(observed_reward,[r['actual_reward'] for r in rows])
            source_rewards = observed_reward
        if arm=='shuffled':
            offset = read(Path(__file__).with_name('engineering_protocol.json'))['shuffle_offset_steps']
            np.testing.assert_equal(observed_reward,np.roll(source_rewards,offset))
            assert not np.array_equal(source_rewards,observed_reward)
    controller = dict(np.load(tracking/'frozen_readout.npz'))
    model = LocalGraph(local)
    decode = frozen_readout(model,tuple(controller[name] for name in ('center','weight','intercept')))
    overlay = Overlay(local['base'],plastic['indices'],device='cuda')
    all_states, all_actions, all_predictions, gain_records, effective_records = [], [], [], [], []
    names = ['before','aligned','frozen','shuffled']
    for arm in names:
        overlay.load(tracking/arm/'checkpoint.npz')
        weights = overlay.effective()
        effective = weights.cpu().numpy()
        gain_records.append(overlay.gain.cpu().numpy().copy())
        effective_records.append(effective)
        changed = np.flatnonzero(effective!=local['base'])
        assert np.all(np.isin(changed,plastic['indices'])) and len(changed)==result['arms'][arm]['changed_edges']
        assert np.array_equal(np.sign(effective),np.sign(local['base']))
        states,predictions = [],[]
        for trial in data['offline_test']:
            model.reset()
            for intensity in trial['intensity']:
                _,state = model.observe(intensity,weights)
                states.append(state.cpu().numpy())
                predictions.append(decode(state))
        all_states.append(states)
        all_predictions.append(predictions)
        all_actions.append([command(x) for x in predictions])
    states,predictions,actions = map(np.asarray,(all_states,all_predictions,all_actions))
    np.testing.assert_allclose(states[0],states[2],rtol=0,atol=1e-12)
    np.testing.assert_allclose(actions[0],actions[2],rtol=0,atol=1e-10)
    replay = {name:{'max_state_delta':float(abs(states[i]-states[0]).max()),
                    'max_command_delta':float(abs(actions[i]-actions[0]).max()),
                    'changed_command_windows':int(np.count_nonzero(abs(actions[i]-actions[0])>1.e-8))}
              for i,name in enumerate(names)}
    np.savez_compressed(output/'engineering_replay.npz',arms=names,state=states,estimate=predictions,action=actions,
                        gain=gain_records,effective_weights=effective_records)
    summary = dict(replay=replay,anatomical_edges_verified=len(origin),selected=len(plastic['indices']),
                   donor_reward_sequence_matched=True,frozen_readout_hash_matched=True,base_sha256=overlay.base_hash(),
                   original_graph_manifest_sha256=file_hash(R5/'compiled/manifest.json'))
    save_json(output/'engineering_checks.json',summary)
    return summary


def closed_audit(runs):
    out = {}
    for path in (runs/'closed').glob('*_static_*.json'):
        record = read(path)
        journal = [json.loads(row) for row in path.with_suffix('.jsonl').read_text().splitlines()]
        assert record['n']==30==len(journal)
        error = np.asarray([row['error_before'] for row in journal])
        estimate = np.asarray([row['neural_angle_estimate'] for row in journal])
        executed = np.asarray([row['requested'][0] for row in journal])
        tor = [row['neural_seconds'] for row in journal]
        group,arm = record['group'],record['arm']
        key = f'{group}/{arm}'
        offcenter = abs(error)>5
        details = dict(case=record['case']['name'],final=record['final'],success=record['success'],
                       max_action=float(abs(executed).max()),near_zero_commands=int((abs(executed)<.5).sum()),
                       angle_mae=float(abs(estimate-error).mean()),black_bias=float(estimate.mean()) if arm=='black' else None,
                       first_direction_correct=bool(np.sign(estimate[0])==np.sign(error[0])),
                       direction_correct=int((np.sign(estimate[offcenter])==np.sign(error[offcenter])).sum()),
                       direction_off_center=int(offcenter.sum()),mean_neural_seconds=float(np.mean(tor)))
        out.setdefault(key,[]).append(details)
    return out


def resources(runs):
    summary = {}
    for path in sorted(runs.glob('*_resources.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        samples = [r for r in rows if r['event']=='sample']
        if not samples:
            continue
        summary[path.stem.removesuffix('_resources')] = {'seconds':rows[-1]['elapsed_s'],'terminal':rows[-1]['event'],
                'status':rows[-1].get('status'),'error':rows[-1].get('error'),
                'min_free_gpu_mib':min(r['free_gpu_mib'] for r in samples),
                'min_available_ram_mib':min(r['available_ram_mib'] for r in samples),
                'min_disk_gib':min(r['free_disk_gib'] for r in samples)}
    return summary


def main(runs, output):
    output.mkdir(parents=True,exist_ok=False)
    current = read(runs/'audit/audit.json')
    for name,expected in current['sha256'].items():
        assert file_hash(Path(name))==expected
    data = data_from(runs/'collect_final')
    summary = dict(gate=gate_audit(output,runs),engineering=audit_engineering(output,runs,data),
                   closed=closed_audit(runs),resources=resources(runs),history_files_unchanged=len(current['sha256']))
    save_json(output/'verification.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
