"""Read-only analysis of actual R18 data; never upgrades an incomplete run."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def yaw_error(a,b): return abs((a-b+180)%360-180)
def rms(a,b): return float(np.sqrt(np.mean((np.asarray(a,dtype=float)-np.asarray(b,dtype=float))**2)))


def matched(a,b):
    p,q=np.asarray(a['initial_pose']),np.asarray(b['initial_pose'])
    return dict(map_equal=a['map_sha256']==b['map_sha256'],main_state_equal=a['initial_main_state_sha256']==b['initial_main_state_sha256'],
                position_error=float(np.linalg.norm(p[:2]-q[:2])),yaw_error=float(yaw_error(p[2],q[2])),pitch_error=float(abs(p[3]-q[3])))


def analyze(root):
    report=read(root/'report.json'); out=root/'analysis'; out.mkdir(exist_ok=False)
    trials={t['path']:read(root/t['path']/'report.json') for t in report.get('trials',[])}
    result=dict(data_collection_status=report['status'],training_steps=0,number_trials=len(trials),optics=[],optical_pairs=[],feedback=[],comparisons=[],behavior=[])
    groups=read(root/'groups.json')
    for k,t in trials.items():
        if t['actual_runtime']!=({'original':'NamedRuntime','graded-t4t5':'GradedT4T5Runtime'}[t['model']]): raise ValueError('Runtime identity mismatch '+k)
        if t['training_steps']!=0: raise ValueError('Unexpected training '+k)
        rows=t['rows']; x=np.arange(len(rows)); g=t['group_means']
        fig,ax=plt.subplots(4,1,figsize=(9,9),sharex=True)
        for key in g:
            if key.startswith(('T4a','T4b','T5a','T5b')): ax[0].plot(x,g[key],label=key)
        ax[0].legend(fontsize=7,ncol=4); ax[0].set_ylabel('T4/T5 signed mean')
        ax[1].plot(x,g['VP'],label='VP'); ax[1].plot(x,g['DN'],label='DN'); ax[1].legend(); ax[1].set_ylabel('Population mean')
        for mode in ('biological','bci'):
            ax[2].plot(x,np.asarray(g[mode+'_right'])-g[mode+'_left'],label=mode+' R-L')
        ax[2].legend(); ax[2].set_ylabel('Named raw difference')
        ax[3].plot(x,[r['command'][0] for r in rows],label='turn command'); ax[3].plot(x,[r['dyaw']/15 for r in rows],label='actual yaw /15')
        ax[3].plot(x,[r['command'][1] for r in rows],label='move command'); ax[3].legend(); ax[3].set_xlabel('control step')
        fig.suptitle(k); fig.tight_layout(); fig.savefig(out/(k+'_activity.png'),dpi=125); plt.close(fig)
        if not k.startswith('optic_'):
            result['behavior'].append({f:t[f] for f in ('model','mode','condition','total_motion','total_yaw','still_fraction','forward_steps','back_steps','left_steps','right_steps','possible_blocked_steps','mean_motion_per_step','mean_motion_per_action_tic')}|{'path':k})
    # Optics: direct raw sign, submitted command, and executed yaw, always
    # retain the static trial (phase-matched), never subtract it for control.
    for k,t in trials.items():
        if not k.startswith('optic_'): continue
        tag,model,mode=k.rsplit('_',2)
        direction=int(tag.split('_d')[1].split('_')[0]); phase=tag.split('_d')[0]
        static=trials.get(f'{phase}_d0_s0_{model}_{mode}')
        r=t['rows']; d=float(np.mean([v['raw']['right']-v['raw']['left'] for v in r])); turn=float(np.mean([v['command'][0] for v in r])); yaw=t['total_yaw']
        rec=dict(path=k,model=model,mode=mode,direction=direction,raw_right_minus_left=d,mean_turn=turn,actual_yaw=yaw,
                 raw_sign_correct=bool(d*direction<0) if direction else None,command_sign_correct=bool(turn*direction>0) if direction else None,
                 actual_sign_correct=bool(yaw*direction>0) if direction else None)
        if static:
            sd=float(np.mean([v['raw']['right']-v['raw']['left'] for v in static['rows']]))
            rec.update(static_raw=sd,static_yaw=static['total_yaw'],static_corrected_raw=d-sd,static_corrected_yaw=yaw-static['total_yaw'])
        result['optics'].append(rec)
    for k,l in trials.items():
        if not k.startswith('optic_') or '_d1_' not in k:continue
        partner=k.replace('_d1_','_d-1_'); r=trials.get(partner)
        if not r:continue
        with np.load(root/k/'raw.npz') as left, np.load(root/partner/'raw.npz') as right:
            ids=left['cell_indices']; np.testing.assert_array_equal(ids,right['cell_indices'])
            ls,rs=left['state'],right['state']; layers={}
            for group in ('T4T5','VP','DN'):
                ix=np.searchsorted(ids,groups[group]); lv=ls[:,ix].mean(0); rv=rs[:,ix].mean(0)
                delta=rms(lv,rv); scale=float(np.sqrt(.5*(np.mean(lv**2)+np.mean(rv**2))))
                layers[group]=dict(paired_cell_mean_rms=delta,relative_rms=delta/(scale+1e-12))
            subtype={}
            for group in groups:
                if not group.startswith(('T4a','T4b','T5a','T5b')):continue
                ix=np.searchsorted(ids,groups[group]); letter=group[2]; side=group.split('_')[1]
                preferred_left=(letter=='a')==(side=='left')
                p,n=(ls,rs) if preferred_left else (rs,ls)
                p=float(np.maximum(p[:,ix],0).mean()); n=float(np.maximum(n[:,ix],0).mean())
                subtype[group]=dict(preferred=p,null=n,preference_index=(p-n)/(p+n+1e-12))
            result['optical_pairs'].append(dict(left=k,right=partner,matched=matched(l,r),layers=layers,horizontal_subtypes=subtype,
                 raw_input_sequence_rms=rms(left['input_rgb'],right['input_rgb']),actual_yaw=[l['total_yaw'],r['total_yaw']]))
    # Matched normal original/R18 comparison. Plot real trajectories and
    # two named raw differences; no control policy is fitted.
    for k,a in trials.items():
        if a['model']!='original' or a['condition']!='normal':continue
        partner=k.replace('_original_','_graded-t4t5_'); b=trials.get(partner)
        if not b:continue
        result['comparisons'].append(dict(original=k,candidate=partner,matched=matched(a,b),motion=[a['total_motion'],b['total_motion']],yaw=[a['total_yaw'],b['total_yaw']]))
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for t in (a,b):
            p=np.array([t['initial_pose']]+[r['after'] for r in t['rows']]);ax[0].plot(p[:,0],p[:,1],'.-',label=t['model'])
            ax[1].plot([r['raw']['right']-r['raw']['left'] for r in t['rows']],label=t['model'])
        ax[0].set_aspect('equal',adjustable='datalim');ax[0].set_title('Actual trajectory');ax[1].set_title('Named R-L raw activity');ax[0].legend();ax[1].legend();fig.tight_layout();fig.savefig(out/(k+'_comparison.png'),dpi=125);plt.close(fig)
    for mode in ('biological','bci'):
        base='left_graded-t4t5_'+mode+'_'; n=trials.get(base+'normal')
        if not n:continue
        with np.load(root/(base+'normal')/'raw.npz') as normal:
            for condition in ('frozen','disabled','silent_t4t5','cut_edges','blank'):
                c=trials.get(base+condition)
                if not c:continue
                with np.load(root/(base+condition)/'raw.npz') as other:
                    nr,cr=normal['input_rgb'],other['input_rgb']; nm,cm=normal['input_mask'],other['input_mask']; ns,cs=normal['state'],other['state']; nu,cu=normal['command'],other['command']
                    common_masks=nm&cm
                    visual=[rms(x[m],y[m]) if m.any() else None for x,y,m in zip(nr,cr,common_masks)]
                    result['feedback'].append(dict(mode=mode,condition=condition,matched=matched(n,c),initial_graded_equal=n['initial_graded_state_sha256']==c['initial_graded_state_sha256'],
                    common_visible_input_rms=visual,mask_difference_fraction=np.mean(nm!=cm,axis=1).tolist(),raw_activity_rms=[rms(x,y) for x,y in zip(ns,cs)],
                    command_rms=[rms(x,y) for x,y in zip(nu,cu)],actual_motion_normal=n['total_motion'],actual_motion_control=c['total_motion'],
                    scan_position_drift_normal=[r['scan_drift'] for r in n['rows']],scan_position_drift_control=[r['scan_drift'] for r in c['rows']],
                    note='Compare time order, initial matching and scan drift; differences alone are not proof of effective feedback.'))
    (out/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Analyzed actual completed trials:',len(trials),'collection status:',report['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);analyze(p.parse_args().run)
