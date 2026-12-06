"""Create a checksummed R8 review archive from fixed, read-only inputs."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
R7 = Path('/root/doom-r7/runs')
R5 = Path('/root/doom/diagnostics/2026-12-01-full-vision-r5')
REPORTS = {'FULL_BRAIN_CONTROL.md','INTERNAL_LEARNING_RESULTS.md','CAUSAL_CONTROLS.md','TASK_STATUS.md','NEXT_DECISION.md'}
EVIDENCE_DIRS = {'audit','ideal','collect','collect_reference','collect_final','readout','closed','channels','center',
                 'micro','shadow','engineering','engineering_fixed_inputs','verification'}
R7_REUSED = ['full_e2/stimuli.npz','full_e2/action_readouts.npz','full_e2/report.json','full_e2/spikes_fp64.npz',
             'full_e2_closed/fp32_VP.json','e2_closed_resources.jsonl']
GIFS = {
    'closed/VNC_ridge_history_primary_static_00_live.gif',
    'closed/VP_ridge_primary_static_00_live.gif',
    'closed/VP_ridge_extension_static_00_live.gif',
    'channels/near_live.gif',
    'engineering_fixed_inputs/before/evaluation/test_static_00.gif',
    'engineering_fixed_inputs/aligned/evaluation/test_static_00.gif',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()


def seal(runs,delivery):
    if {p.name for p in HERE.glob('*.md')}!=REPORTS:
        raise ValueError('Five core reports must be present before sealing')
    files = {}
    for path in HERE.rglob('*'):
        if path.is_file() and path.suffix in {'.py','.sh','.json','.md'} and path.name!='manifest.json':
            files[path.relative_to(HERE).as_posix()] = path
    for path in runs.rglob('*'):
        if not path.is_file():
            continue
        rel = path.relative_to(runs)
        accepted_top = len(rel.parts)==1 and (path.name.endswith(('_resources.jsonl','_console.log')) or path.name=='experiment_deadline_epoch')
        accepted_evidence = rel.parts[0] in EVIDENCE_DIRS and path.suffix in {'.json','.jsonl','.npz','.wad'}
        if accepted_top or accepted_evidence or rel.as_posix() in GIFS:
            files[f'evidence/{rel.as_posix()}'] = path
    for filename in R7_REUSED:
        files[f'r7_reused/{filename}'] = R7/filename
    files['r7_reused/published_SHA256SUMS.txt'] = R7.parent/'delivery/SHA256SUMS.txt'
    outcomes = {}
    guards = {}
    for path in sorted(runs.glob('*_resources.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        begin = next((row for row in rows if row['event']=='start'),None)
        last = rows[-1]
        if last['event'] not in ('stop','exit'):
            raise ValueError(f'Run is still active or unsealed: {path}')
        if begin:
            guards[path.stem] = begin['command']
        outcomes[path.stem] = last
    parent = git(HERE,'rev-parse','HEAD')
    base = '9df1d144021aec155716f33ce313ee1ae7028e54'
    if parent!=base and git(HERE,'rev-parse','HEAD^')!=base:
        raise ValueError('Unexpected R8 commit ancestry')
    manifest = {'format':'MaleCNS-R8-review/1','created_at':datetime.now().astimezone().isoformat(),
                'r7_base':base,'r8_branch':git(HERE,'branch','--show-current'), 'checkout_head_at_seal':parent,
                'server_checkout':'/root/doom-r8','graph_manifest_sha256':sha(R5/'compiled/manifest.json'),
                'r6_guard_sha256':sha(HERE.parent/'2026-12-01-gpu-gameplay-r6'/'guard.py'),
                'r8_started_local_time':'2026-12-03T13:38:05+08:00',
                'max_wall_clock_minutes':60,'experiment_cutoff_epoch':int((runs/'experiment_deadline_epoch').read_text()),
                'stage_commands':guards,'stage_outcomes':outcomes,
                'files':{name:{'sha256':sha(path),'bytes':path.stat().st_size} for name,path in sorted(files.items())}}
    blob = json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'
    manifest_path = HERE/'manifest.json'
    with manifest_path.open('x',encoding='utf-8') as stream:
        stream.write(blob)
    files[manifest_path.name] = manifest_path
    delivery.mkdir(parents=True,exist_ok=False)
    archive = delivery/'REVIEW_PACKAGE_R8.zip'
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=6) as out:
        for name,path in sorted(files.items()):
            out.write(path,name)
    with ZipFile(archive) as package:
        if set(package.namelist())!=set(files) or package.testzip() is not None:
            raise RuntimeError('Archive inventory or CRC mismatch')
        for name,expected in manifest['files'].items():
            with package.open(name) as member:
                if hashlib.file_digest(member,'sha256').hexdigest()!=expected['sha256']:
                    raise RuntimeError(f'Archive content hash mismatch: {name}')
    (delivery/'SHA256SUMS.txt').write_text(f'{sha(archive)}  {archive.name}\n')
    print(f'{archive} with {len(files)} members and {archive.stat().st_size} bytes',flush=True)


if __name__=='__main__':
    seal(Path(sys.argv[1]),Path(sys.argv[2]))
