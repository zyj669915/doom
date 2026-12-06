"""Join the author volume table and the original MaleCNS annotation to the E2 graph."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from flycns.compiled import read_compiled


ROOT = Path('/root/doom')
COMPILED = ROOT/'diagnostics/2026-12-01-full-vision-r5/compiled'
ANNOTATION = ROOT/'data-reference/brain-snapshot-v0/annotations.feather'
TYPES = {'E1':'IN17A001','E2':'INXXX466','I1':'IN16B036','I2':'IN19A007','DNg100':'DNg100'}
PAPER = ('README.md','src/simulation/vnc_sim.py','src/utils/sim_utils.py','configs/neuron_params/default.yaml',
         'configs/sim/default.yaml','configs/experiment/DNg100_Stim.yaml','configs/experiment/DNg100_Stim_CoreCPG.yaml',
         'data/imac t1 connectome data/wTable_20260210_vncRoisOnly.csv')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def author_assets(external):
    table = pd.read_csv(external/'files/wTable_20260210_vncRoisOnly.csv').set_index('bodyId')
    tree = json.loads((external/'tree.json').read_text())
    commit = json.loads((external/'commit_direct.json').read_text())
    verified = {}
    for path in PAPER:
        item = next(r for r in tree['tree'] if r['path']==path)
        name = Path(path).name if path!='configs/neuron_params/default.yaml' else 'neuron_default.yaml'
        data = (external/'files'/name).read_bytes()
        oid = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if oid!=item['sha']:
            raise RuntimeError(f'Author data does not match Git tree: {path}')
        verified[path]={'git_blob_sha1':oid,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    if tree['sha']!=commit['sha']:
        raise RuntimeError('Author branch changed between API reads')
    return table,{'commit':commit['sha'],'verified_files':verified,'repository':'https://github.com/smpuglie/Pugliese_2026',
                  'data':'https://zenodo.org/records/22260924','license_declared_in_readme':'MIT'}


def run(out,external):
    out.mkdir(parents=True,exist_ok=False)
    original = json.loads((COMPILED/'manifest.json').read_text())
    expected = next(r['sha256'] for r in original['sources'] if r['key']=='annotations')
    if sha(ANNOTATION)!=expected:
        raise RuntimeError('Original annotation differs from the compiled release')
    graph=read_compiled(COMPILED,verify=True)
    author, provenance = author_assets(external)
    annotation = pd.read_feather(ANNOTATION,columns=['bodyId','type','instance','superclass','subclass','somaSide',
                    'somaNeuromere','somaLocation','mancBodyid','mancType','exitNerve']).set_index('bodyId')
    count = csr_matrix((graph['csr_count'],graph['csr_indices'],graph['csr_indptr']),shape=(graph.n_neurons,graph.n_neurons))
    body=graph['neuron_body_id']
    indexes={int(i):j for j,i in enumerate(body)}
    signed=graph['neuron_sign']
    group={}; legs={}; main_neurons={}
    def record(i):
        k=int(body[i]); a=annotation.loc[k]
        if k in author.index:
            raw=author.loc[k,'size']
            size=float(raw) if pd.notna(raw) and raw>0 else None
        else:
            size=None
        xyz=a['somaLocation']
        return dict(bodyId=k,graph_index=int(i),type=a['type'] if pd.notna(a['type']) else None,
                    instance=a['instance'] if pd.notna(a['instance']) else None,side=a['somaSide'],
                    segment=str(a['somaNeuromere']) if pd.notna(a['somaNeuromere']) else None,
                    soma_raw_xyz=np.asarray(xyz).astype(int).tolist() if isinstance(xyz,(list,np.ndarray)) and len(xyz)==3 else None,
                    source_size=size,sign=int(signed[i]),transmitter=graph.strings['transmitter'][graph['neuron_nt'][i]],
                    MANC_homolog=int(a['mancBodyid']) if pd.notna(a['mancBodyid']) else None,
                    MANC_type=a['mancType'] if pd.notna(a['mancType']) else None,
                    exit_nerve=a['exitNerve'] if pd.notna(a['exitNerve']) else None)
    for side in ('L','R'):
        for j,(segment,subclass) in enumerate((('T1','fl'),('T2','ml'),('T3','hl')),1):
            key=f'{segment}{side}'
            ids=[]
            for role in ('DNg100','E1','E2','I1','I2'):
                subset=annotation[(annotation['type']==TYPES[role])&(annotation['somaSide']==side)]
                if role!='DNg100':
                    subset=subset[subset['somaNeuromere']==segment]
                mapped=[indexes[k] for k in subset.index if k in indexes]
                if len(mapped)!=1:
                    raise RuntimeError(f'Ambiguous identity in {key}/{role}: {mapped}')
                ids.extend(mapped)
                group[f'{key}_{role}']=np.asarray(mapped)
            select=(annotation['superclass']=='vnc_motor')&(annotation['subclass']==subclass)&(annotation['somaNeuromere']==segment)&(annotation['somaSide']==side)
            mos = np.asarray([indexes[k] for k in annotation[select].index if k in indexes],dtype=np.int64)
            if not len(mos):
                raise RuntimeError(f'No mapped leg motor cells in {key}')
            group[f'{key}_motor']=mos
            ids=np.asarray(ids,dtype=np.int64)
            weights=count[ids][:,ids].toarray()
            incoming=count[ids][:,mos].toarray()
            legs[key]=dict(roles={role:record(i) for role,i in zip(('DNg100','E1','E2','I1','I2'),ids,strict=True)},
                           matrix_pre_to_post_contacts=weights.astype(int).tolist(),
                           motor_count=len(mos),motor_role_input_contacts=incoming.sum(1).astype(int).tolist(),
                           motor=[record(i) for i in mos])
            main_neurons[key]=ids.tolist()
    group['DNg100']=np.asarray([indexes[10045],indexes[10056]])
    group['comparators']=np.asarray([indexes[b] for b in (10783,11177,10442,10760,523769,10360,10527,555871,10331,16949)])
    nearby=annotation[(annotation['superclass']=='descending_neuron')&(annotation['somaSide']=='L')]
    dng=group['DNg100'][0]
    vin=np.unique(np.concatenate([group[k] for k in group if k.endswith('_motor')]))
    core=np.unique(np.r_[[i for ids in main_neurons.values() for i in ids]])
    cand=np.asarray([indexes[int(b)] for b in nearby.index if b in indexes],dtype=np.int64)
    matching=(signed[cand]>0)&~np.isin(cand,np.r_[core,group['comparators']])
    candid=cand[matching]
    direct=np.asarray(count[candid][:,core].sum(1)).ravel()
    legs_total=np.asarray(count[candid][:,vin].sum(1)).ravel()
    total=np.asarray(count[candid].sum(1)).ravel()
    reference=float(count[dng].sum())
    chosen=candid[np.lexsort((body[candid],abs(np.log1p(total)-np.log1p(reference)),legs_total,direct))[0]]
    group['matched_sham_left']=np.asarray([chosen])
    all_ids=np.unique(np.concatenate(list(group.values())))
    matrix=count[all_ids][:,all_ids].toarray()
    sizes=np.asarray([record(i)['source_size'] or np.nan for i in all_ids],dtype=float)
    norm_size=float(np.nanmedian(author['size'].values))
    if norm_size<=0:
        raise RuntimeError('Author table size median is not positive')
    out_npz={k:np.searchsorted(all_ids,x) for k,x in group.items()}
    np.savez_compressed(out/'motor_graph.npz',graph_indices=all_ids,body_ids=body[all_ids],
                        contact_count=matrix,neuronal_sign=signed[all_ids],volumes=sizes,
                        author_size_median=norm_size,**out_npz)
    provenance.update({'compiled_manifest_sha256':sha(COMPILED/'manifest.json'),'annotation_sha256':expected,
                       'volume_population_median':norm_size,'source_volume_count':int(np.isfinite(author['size']).sum())})
    save(out/'mapping.json',{'legs':legs,'sham':record(chosen),'other_descending':[record(i) for i in group['comparators']],
                            'source':provenance})
    print('Author',provenance['commit'],'median',norm_size,flush=True)
    for k,v in legs.items():
        print(k,{role:(x['bodyId'],x['source_size']) for role,x in v['roles'].items()},v['motor_count'],v['matrix_pre_to_post_contacts'],flush=True)
    print('sham',record(chosen),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('external',type=Path)
    a=p.parse_args()
    run(a.out,a.external)
