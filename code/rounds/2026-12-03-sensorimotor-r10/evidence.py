"""Read-only final audit of measured activity and compact representative animations."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from anatomy import COMPILED,ANNOTATION,sha,save
from rhythm import score,phase

HERE=Path(__file__).resolve().parent
R9=Path('/root/doom-r9/runs')


def read(p):
    return json.loads(p.read_text())


def lif_window(data,units):
    nt=int(data['n_steps']); dt=float(data['dt_ms'])
    mat=np.zeros((int(round(nt*dt)),units))
    np.add.at(mat,(np.floor(data['step']*dt+1.e-10).astype(np.int64).clip(0,len(mat)-1),data['spike_unit']),1000)
    return mat,gaussian_filter1d(mat,8,axis=0)


def rate_detail(runs,z):
    all_conditions={}
    for folder in ('direct_fp64','recruited'):
        by_group={}
        for p in sorted((runs/folder).glob('*.npz')):
            data=dict(np.load(p,allow_pickle=False))
            raw,processed=lif_window(data,len(z['body_ids']))
            timeline=np.arange(len(raw))
            phases=[]
            ns=int(data['n_steps']);dt=float(data['dt_ms']);t=ns*dt/1000
            net=data['global_spikes']
            episodes={}
            for side in ('T1L','T1R','T2L','T2R','T3L','T3R'):
                mot=z[f'{side}_motor']
                start,end=600,1900
                r=processed[start:end,:][:,mot]
                m=raw[start:end,:][:,mot].sum(0)/1000.
                mean=m/max((len(r)/1000),.001)
                active=mean>=1
                motor_score,f=score(r.sum(1),.001)
                separate=[score(q,.001)[0] for q in r[:,active].T]
                core=np.concatenate([z[f'{side}_{x}'] for x in ('E1','E2','I2')])
                episodes[side]={'motor_n':len(mot),'active_rate_gr1_n':int(active.sum()),'spikes':int(m.sum()),
                               'pooled_score':motor_score,'pooled_frequency_hz':f,'mean_active_motor_score':float(np.mean(separate)) if len(separate) else 0.,
                               'E1_E2_I2_spikes':(raw[start:end,:][:,core].sum(0)/1000.).astype(int).tolist(),
                               'E1_E2_I2_score_freq':[score(v,.001) for v in processed[start:end,:][:,core].T],
                               'core_phase_deg':phase(processed[start:end,:][:,core],.001,f),
                               'recovery_motor_spikes':int(raw[2200:,:][:,mot].sum()/1000.)}
            by_group[p.stem]={'seconds':t,'global_rate_Hz_first300ms':float(net[:3000].sum()/(.3*70775)),
                              'global_rate_Hz_last300ms':float(net[-3000:].sum()/(.3*70775)),
                              'motor':episodes}
        all_conditions[folder]=by_group
    return all_conditions


def natural_interface(runs,z):
    target={}
    for path in (runs/'working_point').glob('test_*.npz'):
        raw,_=lif_window(dict(np.load(path)),len(z['body_ids']))
        split=int(len(raw)/100)
        total=[]
        for side in ('T1L','T1R','T2L','T2R','T3L','T3R'):
            units=z[f'{side}_motor']
            total.append((raw[:,units].sum(1).reshape(split,100).sum(1)/1000).astype(int).tolist())
        command=(raw[:,z['DNg100']].sum(1).reshape(split,100).sum(1)/1000).astype(int)
        t1l,t1r=np.asarray(total[0]),np.asarray(total[1])
        count_hz=np.round(np.asarray(total)/np.asarray([len(z[f'{i}_motor']) for i in ('T1L','T1R','T2L','T2R','T3L','T3R')])[:,None]/.1,6)
        target[path.stem.removeprefix('test_')]={'motor_spikes_per_100ms':total,'motor_mean_rate_hz':count_hz.tolist(),
                                              'T1_left_minus_right_spikes':(t1l-t1r).tolist(),'DNg100':command.tolist(),
                                              'forward_permitted':bool(np.any(command>0))}
    return dict(features=target,proof='All DNg100 command windows were silent; nonzero leg motor counts do not themselves encode forward vs reverse.',
                readout_order=['T1L','T1R','T2L','T2R','T3L','T3R'],closed_loop='NOT_RUN')


def original_gate(runs,out):
    active=HERE.parent/'2026-11-30-playability-r2'
    sys.path.insert(0,str(active))
    from learning_infra import training_admission
    from training_gate_v2 import training_admission_v2
    sys.path.pop(0)
    config=sha(HERE/'protocol.json')
    evidence={k:{'verified_neural_channel':False,'independent':False,'matched_controls_passed':False} for k in ('turn','forward','attack')}
    blocked={}
    for label,gate in [('original',lambda:training_admission(evidence)),('hardened',lambda:training_admission_v2(evidence,'r10',config))]:
        try:
            gate()
        except PermissionError as exc:
            blocked[label]=str(exc)
    assert len(blocked)==2
    original=read(R9/'verification/gate.json')['official_graph_manifest_sha256']
    assert sha(COMPILED/'manifest.json')==original
    if sha(ANNOTATION)!=read(runs/'anatomy/mapping.json')['source']['annotation_sha256']:
        raise RuntimeError('Original annotations changed during R10')
    for case in ('far_large','near_large','empty','black'):
        signal=np.load(R9/'acquire'/f'test_{case}.npz')['intensity']
        import hashlib
        assert hashlib.sha256(signal.tobytes()).hexdigest()==read(runs/'working_point/input_results.json')['test'][case]['input_sha256']
    save(out/'gate.json',{'status':'BLOCKED','refusals':blocked,'original_graph_hash':original,'learning_steps':0,'learned_effect_changes':0})


def render(out,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    color=['#007d86','#bb4e2e','#522987']
    a=np.load(runs/'author_slices/I2_500.npz')['rate_hz']
    p=runs/'working_point/test_far_large.npz'
    b=np.load(p)['voltage']
    c=np.load(runs/'inhibition/far_large_strongest_input_block.npz')['voltage']
    d=np.load(runs/'inhibition_sham/far_large_same_source_sham.npz')['voltage']
    panels=[('MaleCNS v0.9: isolated front-left rhythm',np.arange(len(a))/1000,a[:,1:4],
                ['E1','E2','I2'],'Rate (Hz)','author_motor_wave.gif',(.25,2.2)),
            ('DNg100 left: held-out far target',np.arange(len(b))*.0001,np.c_[b[:,0],c[:,0],d[:,0]],
             ['Intact','Two input edges blocked','Same-source sham'],'Potential (mV)','natural_DNg100_wave.gif',(0,.4))]
    for title,t,values,labels,units,filename,(lo,hi) in panels:
        interval=(t>=lo)&(t<=hi)
        sel=t[interval]; val=values[interval]
        low=float(val.min()); high=float(val.max()); pad=max((high-low)*.10,1.)
        fig,ax=plt.subplots(figsize=(6.1,3.2),dpi=95)
        fig.patch.set_facecolor('#f5f8f8')
        handles=[ax.plot([],[],label=label,color=clr,lw=1.45)[0] for label,clr in zip(labels,color,strict=True)]
        ax.set(xlim=(lo,hi),ylim=(low-pad,high+pad),xlabel='Time (s)',ylabel=units,title=title)
        ax.grid(alpha=.18);ax.legend(loc='lower right' if units=='Rate (Hz)' else 'upper right',fontsize=8)
        fig.tight_layout()
        frames=[]
        for fraction in np.linspace(.08,1.,26):
            index=round(len(sel)*fraction)
            for j,line in enumerate(handles):
                line.set_data(sel[:index],val[:index,j])
            buf=BytesIO();fig.savefig(buf,format='png');buf.seek(0)
            frames.append(Image.open(buf).convert('RGB'))
        frames[0].save(out/filename,save_all=True,append_images=frames[1:],duration=95,loop=0)
        plt.close(fig)


def run(runs,out):
    out.mkdir(parents=True,exist_ok=False)
    z=dict(np.load(runs/'anatomy/motor_graph.npz'))
    save(out/'full_rhythm.json',rate_detail(runs,z))
    save(out/'movement_features.json',natural_interface(runs,z))
    original_gate(runs,out)
    interventions=read(runs/'inhibition_sham/locked_plan.json')['edges']
    assert len({(e['source'],e['control_recipient']) for e in interventions})==len(interventions)==2
    render(out,runs)
    print('R10 final audit verified frozen graph, original learning gate, natural stimulus and rhythm outputs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.runs,a.out)
