"""Package the scripts, decision, resource evidence, and immutable references."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

from metrics import HERE, P, R10, R11, dump

ROOT = HERE.parent.parent
RUNS = ROOT/'runs'
STAGES = ('T73', 'T74', 'boundary_audit', 'T75', 'T76', 'T77', 'T76_verified', 'T77_verified')
DATA_DIRS = ('T73', 'T74', 'topology', 'T75', 'T76', 'T77', 'T76_verified', 'T77_verified')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def seal():
    base = R11.parent/'diagnostics'/'2026-12-03-motor-boundary-r11'/'manifest.json'
    inherited = json.loads(base.read_text())
    official = {'compiled_manifest_sha256': Path('/root/doom/diagnostics/2026-12-01-full-vision-r5/compiled/manifest.json'),
                'annotation_sha256': Path('/root/doom/data-reference/brain-snapshot-v0/annotations.feather')}
    official_hashes = {key: sha(path) for key, path in official.items()}
    if official_hashes != inherited['frozen_asset_hashes']:
        raise RuntimeError('Frozen input hashes differ from R11')
    package_files = {p.name: p for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'manifest.json'}
    for directory in DATA_DIRS:
        package_files.update({f'evidence/{directory}/{p.name}': p for p in sorted((RUNS/directory).glob('*')) if p.is_file()})
    stages, samples = {}, []
    for stage in STAGES:
        console = RUNS/f'{stage}_console.log'
        resource = RUNS/f'{stage}_resources.jsonl'
        package_files[f'evidence/{console.name}'] = console
        package_files[f'evidence/{resource.name}'] = resource
        events = [json.loads(line) for line in resource.read_text().splitlines()]
        if events[-1]['event'] != 'exit' or events[-1]['status'] != 0:
            raise RuntimeError(f'Unadjudicated stage exit {stage}')
        actual = next(x['command'] for x in events if x['event'] == 'start')
        stages[stage] = dict(command=actual, exit=events[-1], resource_sample_count=sum(e['event'] == 'sample' for e in events))
        samples.extend(e for e in events if e['event'] == 'sample')
    refs = {
        'R11_manifest.json': base,
        'R11_capture.npz': R11/'tape/capture.npz',
        'R11_boundary_edges.npz': R11/'tape/boundary_edges.npz',
        'R11_reset_state.npz': R11/'tape/reset_state.npz',
        'R11_signed_arrivals.npz': R11/'replay_verified/arrival_inputs.npz',
        'R11_metrics.json': R11/'replay_verified/results.json',
        'R10_MANC_published_duration.npz': R10/'local/MANC_published_duration.npz',
        'R10_MANC_extended.npz': R10/'local/MANC_extended.npz',
        'R10_MaleCNS_reference.npz': R10/'reference_followup/current_MaleCNS_v10.npz',
        'author_lif_dynamics.py': R10.parent/'external/files/lif_dynamics.py',
    }
    if sha(refs['author_lif_dynamics.py']) != inherited['source_oracle_sha256']:
        raise RuntimeError('Author source hash differs from R11')
    for name, path in refs.items():
        package_files[f'reference/{name}'] = path
    started = int((RUNS/'start_epoch').read_text())
    now = time.time()
    finalized = json.loads((RUNS/'T76_verified'/'boundary.json').read_text())
    integration = json.loads((RUNS/'T77_verified'/'candidate.json').read_text())
    manifest = dict(schema='MaleCNS-R12-rhythm/1', branch='research/r12-rhythm-mechanism',
                    base_commit=P['base_commit'], author_commit=P['author_commit'],
                    started_at=datetime.fromtimestamp(started).astimezone().isoformat(),
                    seal_started_at=datetime.fromtimestamp(now).astimezone().isoformat(),
                    elapsed_to_seal_s=now-started, wall_budget_s=1500,
                    experiment_cutoff_epoch=int((RUNS/'experiment_deadline_epoch').read_text()),
                    frozen_asset_hashes=official_hashes, stage=stages,
                    verified_expansion='T76_verified', verified_integration_fixture='T77_verified',
                    first_pass_superseded=['T76', 'T77'],
                    corrected_internal_edges=finalized['excluded_now_internal_edges'],
                    corrected_internal_events=finalized['excluded_now_internal_events'],
                    mixed_solver_executed=integration['live_mixed_solver'], internal_weight_updates=0,
                    minimum_reserves={key: min(row[key] for row in samples) for key in
                                      ('free_gpu_mib', 'available_ram_mib', 'free_disk_gib')},
                    files={name: dict(bytes=path.stat().st_size, sha256=sha(path)) for name, path in package_files.items()})
    manifest_path = HERE/'manifest.json'
    dump(manifest_path, manifest)
    package_files['manifest.json'] = manifest_path
    delivery = ROOT/'delivery'
    delivery.mkdir(exist_ok=True)
    shutil.copy2(manifest_path, delivery/manifest_path.name)
    package = delivery/'REVIEW_PACKAGE_R12.zip'
    with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in sorted(package_files.items()):
            archive.write(path, name)
    with zipfile.ZipFile(package) as archive:
        for name, path in package_files.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != sha(path):
                    raise RuntimeError(f'Archive member failed verification {name}')
    (delivery/f'{package.name}.sha256').write_text(f'{sha(package)}  {package.name}\n')
    print(f'{len(package_files)} members passed SHA256 verification. Scientific stages sealed after {now-started:.1f} s.', flush=True)


if __name__ == '__main__':
    seal()
