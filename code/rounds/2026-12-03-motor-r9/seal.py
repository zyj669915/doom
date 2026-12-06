"""Package the R9 sources, reports, measured data and the reused R8 provenance."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

HERE=Path(__file__).resolve().parent
R8=Path('/root/doom-r8/runs')
R7=Path('/root/doom-r7/runs')
BASE='fc746c4518c853f5264d176d834209cab955ff4a'
REPORTS={'MOTOR_READOUT_AUDIT.md','CAUSAL_MOTOR_PATHWAYS.md','TASK_STATUS.md','NEXT_DECISION.md'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git','-C',str(HERE),*args],text=True).strip()


def run(runs,output):
    assert {p.name for p in HERE.glob('*.md')}==REPORTS
    assert git('rev-parse','HEAD')==BASE
    files={p.name:p for p in HERE.iterdir() if p.suffix in ('.md','.py','.json','.sh') and p.name!='manifest.json'}
    files.update({f'evidence/{p.relative_to(runs).as_posix()}':p for p in runs.rglob('*')
                  if p.is_file() and (p.suffix in ('.json','.jsonl','.npz','.wad','.log') or p.name.endswith('_deadline_epoch'))})
    # Calibration and prior outcomes used in R9 are kept as separate provenance.
    for folder,globs in {'channels':['forward_readout.npz','far_live.*','near_live.*','far_black.*','near_black.*','results.json'],
                         'collect_final':['dev_static_*.json','groups.npz'],
                         'readout':['VP_ridge.npz'],'closed':['positive.json','VP_*_live.json'],
                         'verification':['engineering_checks.json']}.items():
        for pattern in globs:
            for p in (R8/folder).glob(pattern):
                if p.suffix in ('.json','.npz'):
                    files[f'r8_reused/{p.relative_to(R8).as_posix()}']=p
    for p in (R7/'full_e2/stimuli.npz',R7/'full_e2/action_readouts.npz'):
        files[f'r7_reused/{p.name}']=p
    logs={}
    for p in sorted(runs.glob('*_resources.jsonl')):
        rows=[json.loads(line) for line in p.read_text().splitlines()]
        final=rows[-1]
        assert final['event'] in ('exit','stop'),f'Active stage {p.name}'
        command=next((row['command'] for row in rows if row['event']=='start'),None)
        sample=[x for x in rows if x['event']=='sample']
        logs[p.stem]={'command':command,'terminal':final,'minimum_free_gpu_MiB':min(x['free_gpu_mib'] for x in sample),
                      'minimum_available_ram_MiB':min(x['available_ram_mib'] for x in sample),
                      'minimum_disk_GiB':min(x['free_disk_gib'] for x in sample)}
    started=1796277897
    now=datetime.now().astimezone()
    manifest={'schema':'MaleCNS-R9-review/1','branch':git('branch','--show-current'),'base':BASE,
              'start_local':datetime.fromtimestamp(started,now.tzinfo).isoformat(),'created_at':now.isoformat(),
              'elapsed_wall_s':now.timestamp()-started,'experiment_cutoff_epoch':int((runs/'experiment_deadline_epoch').read_text()),
              'overall_cutoff_epoch':int((runs/'overall_deadline_epoch').read_text()),
              'official_graph_manifest_sha256':json.loads((runs/'verification/gate.json').read_text())['official_graph_manifest_sha256'],
              'resource_guard_sha256':sha(HERE.parent/'2026-12-01-gpu-gameplay-r6'/'guard.py'),
              'stages':logs,'files':{k:{'sha256':sha(v),'bytes':v.stat().st_size} for k,v in sorted(files.items())}}
    assert now.timestamp()<manifest['overall_cutoff_epoch']
    location=HERE/'manifest.json'
    with location.open('x',encoding='utf-8') as stream:
        json.dump(manifest,stream,indent=2,ensure_ascii=False)
        stream.write('\n')
    files[location.name]=location
    output.mkdir(parents=True,exist_ok=False)
    path=output/'REVIEW_PACKAGE_R9.zip'
    with ZipFile(path,'x',compression=ZIP_DEFLATED,compresslevel=5) as package:
        for name,p in sorted(files.items()):
            package.write(p,name)
    with ZipFile(path) as z:
        assert set(z.namelist())==set(files) and z.testzip() is None
        for k,check in manifest['files'].items():
            with z.open(k) as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==check['sha256']
    (output/'SHA256SUMS.txt').write_text(f'{sha(path)}  {path.name}\n')
    print(f'{len(files)} package members, {path.stat().st_size} bytes, {manifest["elapsed_wall_s"]:.1f} wall seconds',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
