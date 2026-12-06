"""Assemble a checksummed R10 review archive from frozen stage records."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

HERE=Path(__file__).resolve().parent
BASE='9bb33b547725b1427b1b19858c5e17275450bc07'
R9=Path('/root/doom-r9/runs')
REPORTS={'MOTOR_REFERENCE_REPRODUCTION.md','MOTOR_CIRCUIT_MAPPING.md','FULL_CNS_MOTOR_VALIDATION.md',
         'WORKING_POINT_CAUSAL_AUDIT.md','TASK_STATUS.md','NEXT_DECISION.md'}


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git','-C',str(HERE),*args],text=True).strip()


def run(runs,out):
    assert {p.name for p in HERE.glob('*.md')}==REPORTS
    assert git('rev-parse','HEAD')==BASE
    files={p.name:p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.json','.sh') and p.name!='manifest.json'}
    for p in runs.rglob('*'):
        if not p.is_file():
            continue
        rel=p.relative_to(runs)
        if rel.parts[0]=='evidence':
            continue
        if p.suffix in ('.json','.jsonl','.npz','.gif','.csv','.log') or p.name.endswith('_deadline_epoch'):
            files[f'evidence/{rel.as_posix()}']=p
    external=runs.parent/'external'
    for filename in ('commit_direct.json','tree.json','raw_errors.log','git_retry.log','codeload.log','W_range_headers.txt'):
        p=external/filename
        if p.is_file():
            files[f'author_provenance/{filename}']=p
    for filename in ('default.yaml','neuron_default.yaml','DNg100_Stim_CoreCPG.yaml','DNg100_Stim.yaml'):
        files[f'author_provenance/{filename}']=external/'files'/filename
    for split in ('dev','test'):
        for case in ('far_large','near_large','empty','black'):
            name=f'{split}_{case}'
            for suffix in ('.npz','.json'):
                p=R9/'acquire'/f'{name}{suffix}'
                files[f'r9_reused/{p.name}']=p
    for name in ('turn_left','turn_right','turn_black','turn_empty'):
        p=R9/'experiment_matched/turn'/f'{name}.json'
        files[f'r9_reused/{p.name}']=p
    logs={}
    for p in sorted(runs.glob('*_resources.jsonl')):
        rows=[json.loads(l) for l in p.read_text().splitlines()]
        assert rows[-1]['event'] in ('exit','stop'),f'Unclosed stage {p}'
        sample=[v for v in rows if v['event']=='sample']
        logs[p.stem]={'command':next((x['command'] for x in rows if x['event']=='start'),None),'terminal':rows[-1],
                      'minimum_gpu_free_MiB':min(a['free_gpu_mib'] for a in sample),
                      'minimum_ram_MiB':min(a['available_ram_mib'] for a in sample),
                      'minimum_disk_GiB':min(a['free_disk_gib'] for a in sample)}
    now=datetime.now().astimezone()
    started=json.loads((HERE/'protocol.json').read_text())['start_epoch_local']
    author=read_mapping(runs)
    provenance={name:sha(external/name) for name in ('nature.html','supp_1.pdf','supp_2.pdf')}
    manifest={'schema':'MaleCNS-R10-review/1','base_commit':BASE,'branch':git('branch','--show-current'),
              'started_at':datetime.fromtimestamp(started,now.tzinfo).isoformat(),'sealed_at':now.isoformat(),
              'elapsed_wall_s':now.timestamp()-started,'experiment_cutoff_epoch':int((runs/'experiment_deadline_epoch').read_text()),
              'overall_cutoff_epoch':int((runs/'overall_deadline_epoch').read_text()),'author_data':author,
              'publisher_input_hashes':provenance,'stages':logs,'guard_sha256':sha(HERE.parent/'2026-12-01-gpu-gameplay-r6'/'guard.py'),
              'files':{label:{'sha256':sha(p),'bytes':p.stat().st_size} for label,p in sorted(files.items())}}
    assert now.timestamp()<manifest['overall_cutoff_epoch']
    m=HERE/'manifest.json'
    with m.open('x',encoding='utf-8') as handle:
        json.dump(manifest,handle,ensure_ascii=False,indent=2)
        handle.write('\n')
    files[m.name]=m
    out.mkdir(parents=True,exist_ok=False)
    archive=out/'REVIEW_PACKAGE_R10.zip'
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=5) as p:
        for label,payload in sorted(files.items()):
            p.write(payload,label)
    with ZipFile(archive) as p:
        assert set(p.namelist())==set(files) and p.testzip() is None
        for label,expected in manifest['files'].items():
            with p.open(label) as fp:
                assert hashlib.file_digest(fp,'sha256').hexdigest()==expected['sha256']
    (out/'SHA256SUMS.txt').write_text(f'{sha(archive)}  {archive.name}\n')
    print(f'{len(files)} reviewed files, {archive.stat().st_size} bytes, {manifest["elapsed_wall_s"]:.1f} wall seconds',flush=True)


def read_mapping(runs):
    return json.loads((runs/'anatomy/mapping.json').read_text())['source']


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
