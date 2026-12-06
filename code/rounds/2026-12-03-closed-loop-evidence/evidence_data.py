"""Independently validate saved trajectories and prepare traceable report data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from decoder_audit import HERE, BCI, READOUTS, NeuralControls, check

BUILD=HERE/'.build'
OUT=HERE/'report'
BINARY=OUT/'raw_logs'
LAYOUTS=('pair1_minus','pair1_plus','pair2_minus','pair2_plus')
GROUPS={'live':'正常闭环','readout_zero':'屏蔽读出','execution_zero':'屏蔽执行','static_input':'固定首帧'}


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def rows(blob):
    return [json.loads(line) for line in blob.splitlines()]


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def first(a,b,key):
    return next((x['tic'] for x,y in zip(a,b,strict=True) if x[key]!=y[key]),None)


def verify_rows(events, retina, arm):
    assert len(events)==len(retina)==30
    decoder=NeuralControls(READOUTS,mode='bci')
    for i,(row,pixels) in enumerate(zip(events,retina,strict=True)):
        assert row['tic']==i+1 and row['neural_ms']==(i+1)*100
        assert row['retina_sha256']==sha(pixels)
        assert row['spikes']==np.asarray(row['spikes_25ms']).sum(0).tolist()
        wanted=[0]*4 if arm=='readout_zero' else row['spikes']
        assert wanted==row['supplied_spikes']
        val=decoder.decode(np.asarray(wanted),.1)
        np.testing.assert_array_equal(row['predicted'],[val['turn'],val['forward'],0.,int(val['attack'])])
        np.testing.assert_array_equal(row['smoothed_hz'],decoder.rates)
        np.testing.assert_array_equal(row['submitted'],[0.]*4 if arm=='execution_zero' else row['predicted'])
        np.testing.assert_allclose(row['actual'],row['submitted'],rtol=0,atol=1.e-9)
        if i:
            assert events[i-1]['next_frame_sha256']==row['frame_sha256']


def write_trace(path, events):
    def flatten(e):
        d={k:e[k] for k in ('tic','frame_sha256','retina_sha256','next_frame_sha256','neural_ms','yaw_delta','move_delta','shots')}
        d['retina_source_sha256']=e.get('retina_source_sha256',e['frame_sha256'])
        for j,b in enumerate(READOUTS):
            name=str(b['body_id'])
            d[f'spikes_{name}']=e['spikes'][j]
            d[f'supplied_{name}']=e['supplied_spikes'][j]
            d[f'smoothed_hz_{name}']=e['smoothed_hz'][j]
            for index,values in enumerate(e['spikes_25ms'],1):
                d[f'spikes_q{index}_{name}']=values[j]
        for block in ('predicted','submitted','actual'):
            d.update((f'{block}_{label}',value) for label,value in zip(('turn','forward','strafe','attack'),e[block],strict=True))
        for which in ('before','after'):
            d.update((f'{which}_{key}',value) for key,value in e[which].items())
        return d
    values=[flatten(e) for e in events]
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def prepare():
    (BINARY/'trials').mkdir(parents=True,exist_ok=True)
    j=check(Path('D:/doomfly'))
    dump(BINARY/'decoder_tests.json',j)
    source_zip=BCI/'action_logs.zip'
    canonical='53c8e749b086e5373239429716161ccc3cffa58da5c9e6f94065e47af938676d'
    assert hashlib.sha256(source_zip.read_bytes()).hexdigest()==canonical
    logs={}
    original={}
    with zipfile.ZipFile(source_zip) as z:
        for name in z.namelist():
            p=BINARY/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(z.read(name))
        original=json.loads(z.read('results.json'))
    assert original['readout']==READOUTS and original['graph_side_codes']==[2,1,1,2]
    with (BINARY/'static_resources.jsonl').open('wb') as f:
        f.write((BUILD/'resources.jsonl').read_bytes())
    assert rows((BINARY/'static_resources.jsonl').read_bytes())[-1]['status']==0
    for p in BUILD.glob('*static_input*'):
        if p.suffix in {'.json','.jsonl','.npz'}:
            shutil.copy2(p,BINARY/'trials'/p.name)
    for b in (BCI/'upstream_bci.py',BCI/'DOOMFLY_LICENSE.txt',BCI/'closed_loop.py',BCI/'run.sh',BCI/'verify.py'):
        shutil.copy2(b,BINARY/b.name)
    metrics={}
    table=[]
    for name in LAYOUTS:
        active=['live','readout_zero','execution_zero']+(['static_input'] if name.startswith('pair1') else [])
        comparison={}
        for arm in active:
            key=f'{name}_{arm}'
            events=rows((BINARY/'trials'/f'{key}.jsonl').read_bytes())
            with np.load(BINARY/'trials'/f'{key}_retina.npz') as npz:
                verify_rows(events,npz['intensity'],arm)
            write_trace(BINARY/'trials'/f'{key}.csv',events)
            logs[key]=comparison[arm]=events
        base, no_read, no_exec=[comparison[k] for k in ('live','readout_zero','execution_zero')]
        assert all(first(no_read,no_exec,k) is None for k in ('frame_sha256','retina_sha256','spikes','after'))
        chain={k:first(base,no_exec,k) for k in ('actual','retina_sha256','spikes','predicted')}
        assert chain['actual'] < chain['retina_sha256'] <= chain['spikes'] <= chain['predicted']
        assert all(base[0][k]==no_exec[0][k]==no_read[0][k] for k in ('frame_sha256','retina_sha256','spikes','before'))
        assert all(x['actual']==[0.]*4 for x in no_read+no_exec)
        starts={arm:json.loads((BINARY/'trials'/f'{name}_{arm}_reset.json').read_bytes()) for arm in active}
        assert all(starts[x]==starts['live'] for x in ('readout_zero','execution_zero'))
        static=None
        if 'static_input' in comparison:
            seq=comparison['static_input']
            assert len({x['retina_sha256'] for x in seq})==1 and seq[0]['retina_sha256']==base[0]['retina_sha256']
            assert {x['retina_source_sha256'] for x in seq}=={base[0]['frame_sha256']}
            reset_differences=[key for key in starts['live'] if starts['live'][key]!=starts['static_input'][key]]
            assert set(reset_differences) <= {'graded','baseline'}
            static=dict(distinct_display_frames=len({x['frame_sha256'] for x in seq}), distinct_brain_inputs=1,
                        first_display_change=first(seq,no_exec,'frame_sha256'), first_spikes_vs_live=first(seq,base,'spikes'),
                        first_command_vs_live=first(seq,base,'predicted'), spikes_match_no_execution=first(seq,no_exec,'spikes') is None,
                        commands_match_no_execution=first(seq,no_exec,'predicted') is None,
                        independent_reset_hash_differences=reset_differences)
            assert static['distinct_display_frames']>1 and static['spikes_match_no_execution'] and static['commands_match_no_execution']
        metrics[name]=dict(chain=chain, static=static)
        for arm in active:
            events=comparison[arm]
            yaw=[x['yaw_delta'] for x in events]
            counts=[sum(bool(x['actual'][i]) for x in events) for i in (0,1,3)]
            table.append([name,GROUPS[arm],len(events),*counts,sum(x['shots'] for x in events),round(sum(yaw),2),
                          '已分离', '支持' if arm=='live' else '对照组',
                          '反向未出现' if arm=='live' else '不适用'])
        metrics[name]['mirror_yaw']=dict(positive=sum(x['yaw_delta']>0 for x in base),negative=sum(x['yaw_delta']<0 for x in base),
                                         total=sum(x['yaw_delta'] for x in base), first_target_angle=base[0]['before']['target_angle'],
                                         dn_rate_diff=[round(x['smoothed_hz'][0]-x['smoothed_hz'][1],6) for x in base])
    assert all(x['mirror_yaw']['positive']==0 and x['mirror_yaw']['negative']>0 for x in metrics.values())
    header=['场景','组别','有效 tic','转向 tic','前进 tic','开火键 tic','弹药耗量','净转角 °','与匹配组比较','闭环证据','镜像方向']
    with (OUT/'table_01_validation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows([header,*table])
    dump(BUILD/'sheet_rows.json',[header,*table])
    dump(BINARY/'audit_metrics.json',dict(physical_chain_layouts=4, validated_ticks=sum(map(len,logs.values())),
         mirror_direction_pairs_passed=0, grade='SUPPORTED', original_actions_changed_by_mirror=original['pairs'], layouts=metrics))
    dump(BINARY/'protocol.json',dict(baseline='5500b9930bffa92ed57e9a26f8ebfa4442635fbf', upstream=j['provenance']['upstream_commit'],
         engine='R8 E2 CUDA FP64 + ViZDoom',readout=READOUTS, graph_side_codes=original['graph_side_codes'],clock_ms=100,
         game_tic_hz=35, control_tics=30, weights_updated=0, original_zip_sha256=canonical))
    (BINARY/'commands.txt').write_text('''原 12 局，使用提交 5500b99 和原始资源守卫
ssh autodl 'bash /root/doom-descending/diagnostics/2026-12-03-frozen-descending-loop/run.sh /root/doom-descending/runs/frozen_bci'

静态画面补测在独立副本
ssh autodl 'bash /root/doom-closed-audit/diagnostics/2026-12-03-closed-loop-evidence/run_repeat.sh /root/doom-closed-audit/runs/fixed_first_frame static'

完整复跑，指定一个未使用的输出目录
ssh autodl 'bash /root/doom-closed-audit/diagnostics/2026-12-03-closed-loop-evidence/run_repeat.sh /root/doom-closed-audit/runs/repeat_01'
''',encoding='utf-8')
    print('Verified',len(logs),'trials,',sum(map(len,logs.values())),'ticks. Two mirror pairs retain the same yaw sign.')
    return logs,metrics


if __name__=='__main__':
    prepare()
