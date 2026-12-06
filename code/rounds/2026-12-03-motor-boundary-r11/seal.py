"""Produce the review package and verify its byte integrity."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = ROOT/'runs'
R10 = Path('/root/doom-r10')
P = json.loads((HERE/'protocol.json').read_text())
STAGES = ('capture', 'replay', 'replay_verified', 'switch', 'seal')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def plot(path):
    source = RUNS/'replay_verified'
    result = json.loads((source/'results.json').read_text())
    tape = np.load(RUNS/'tape'/'capture.npz')
    edges = np.load(RUNS/'tape'/'boundary_edges.npz')
    dn_column = np.flatnonzero(edges['source_body_ids'] == P['right_dn_body_id']).item()
    dn = tape['source_step'][tape['source_col'] == dn_column]*float(tape['dt_ms'])/1000
    fig, (top, raster, voltage) = plt.subplots(3, 1, sharex=True, figsize=(9.4, 5.0),
                                               height_ratios=(1, 3, 3), layout='constrained')
    fig.suptitle('Left foreleg module under matched DNg100 boundary inputs', x=.06, ha='left', weight='bold')
    top.vlines(dn, 0, 1, color='#25344a', linewidth=.9)
    top.axvline(result['extra_right_dn_steps'][0]*float(tape['dt_ms'])/1000, color='#d75f41', linewidth=1.8)
    top.set_yticks([])
    top.set_ylabel('DNg100', rotation=0, ha='right', va='center')
    arms = (('E2_full', '#154f73', 'E2'), ('paper_full', '#bf562c', 'Paper LIF'))
    for index, (key, color, label) in enumerate(arms):
        with np.load(source/f'{key}.npz') as full, np.load(source/f'{key.removesuffix("_full")}_right_only.npz') as right:
            spikes = full['spike_step']*float(full['dt_s'])
            lane = full['spike_unit']+(.14 if index == 0 else -.14)
            raster.scatter(spikes, lane, marker='|', color=color, s=29, label=label)
            for run, style in ((full, '-'), (right, ':')):
                stride = round(.001/float(run['dt_s']))
                mv = run['v_mV'][::stride, 3]
                voltage.plot(np.arange(len(mv))*.001, mv, color=color, linestyle=style, linewidth=.8)
    raster.set_yticks(np.arange(4), P['module_labels'])
    raster.set_ylim(-.45, 3.45)
    raster.invert_yaxis()
    raster.legend(loc='upper right', frameon=False, ncols=2)
    voltage.axhline(-52, color='0.5', linewidth=.6, linestyle='--')
    voltage.set_ylabel('MN voltage (mV)')
    voltage.set_xlabel('Model time (s)')
    voltage.set_title('Solid: full boundary input    Dotted: right DNg100 only', loc='left', fontsize=9)
    for ax in (top, raster, voltage):
        ax.axvspan(.6, 1.9, color='#e9eff4', zorder=-2)
        ax.axvspan(2.2, 2.5, color='#eceee8', zorder=-2)
        ax.spines[['top', 'right']].set_visible(False)
    voltage.set_xlim(0, 2.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stage_provenance():
    details, all_samples = {}, []
    for stage in STAGES:
        events = [json.loads(line) for line in (RUNS/f'{stage}_resources.jsonl').read_text().splitlines()]
        samples = [x for x in events if x['event'] == 'sample']
        all_samples.extend(samples)
        begin = next(x for x in events if x['event'] == 'start')
        details[stage] = dict(command=begin['command'], final_record=events[-1],
                              samples=len(samples), stopped=any(x['event'] == 'stop' for x in events))
    if any(x['stopped'] for x in details.values()):
        raise RuntimeError('Experiment resource stop has not been adjudicated')
    return details, {key: min(row[key] for row in all_samples)
                     for key in ('free_gpu_mib', 'available_ram_mib', 'free_disk_gib')}


def seal():
    historical = json.loads((R10/'diagnostics'/'2026-12-03-sensorimotor-r10'/'manifest.json').read_text())
    official = {'compiled_manifest_sha256': Path('/root/doom/diagnostics/2026-12-01-full-vision-r5/compiled/manifest.json'),
                'annotation_sha256': Path('/root/doom/data-reference/brain-snapshot-v0/annotations.feather')}
    hashes = {key: digest(path) for key, path in official.items()}
    if any(historical['author_data'][key] != sha for key, sha in hashes.items()):
        raise RuntimeError('The official frozen data no longer match R10')
    out = ROOT/'delivery'
    out.mkdir(exist_ok=True)
    figure = out/'boundary_timing.png'
    plot(figure)
    evidence = {}
    for directory in ('tape', 'replay', 'replay_verified', 'switch'):
        for path in sorted((RUNS/directory).glob('*')):
            if path.is_file():
                evidence[f'evidence/{directory}/{path.name}'] = path
    for stage in STAGES:
        for suffix in ('_console.log', '_resources.jsonl'):
            name = stage+suffix
            evidence[f'evidence/{name}'] = RUNS/name
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name != 'manifest.json':
            evidence[path.name] = path
    reference = {'DNg100_right.npz': R10/'runs'/'recruited'/'DNg100_right.npz',
                 'locked_protocol.json': R10/'runs'/'recruited'/'locked_protocol.json',
                 'motor_graph.npz': R10/'runs'/'anatomy'/'motor_graph.npz',
                 'lif_dynamics.py': R10/'external'/'files'/'lif_dynamics.py'}
    for name, path in reference.items():
        evidence[f'r10_reference/{name}'] = path
    author_tree = json.loads((R10/'external'/'tree.json').read_text())
    entry, = [row for row in author_tree['tree'] if row['path'] == 'src/lif_model/lif_dynamics.py']
    contents = reference['lif_dynamics.py'].read_bytes()
    author_sha = hashlib.sha256(contents).hexdigest()
    author_blob = hashlib.sha1(f'blob {len(contents)}\0'.encode()+contents).hexdigest()
    if author_tree['sha'] != P['author_commit'] or entry['sha'] != author_blob or entry['size'] != len(contents):
        raise RuntimeError('The paper oracle differs from the verified R10 Git tree')
    evidence[figure.name] = figure
    stages, reserve = stage_provenance()
    timestamp = time.time()
    started = int((RUNS/'start_epoch').read_text())
    manifest = dict(schema='MaleCNS-R11-boundary/1', base_commit=P['base_commit'],
                    branch='research/r11-ventral-motor-boundary', author_commit=P['author_commit'],
                    started_at=datetime.fromtimestamp(started, timezone.utc).astimezone().isoformat(),
                    seal_started_at=datetime.fromtimestamp(timestamp, timezone.utc).astimezone().isoformat(),
                    elapsed_to_seal_s=timestamp-started, overall_cap_s=P['overall_cap_s'],
                    experiment_cutoff_epoch=int((RUNS/'experiment_deadline_epoch').read_text()),
                    frozen_asset_hashes=hashes, source_oracle_sha256=author_sha, source_oracle_git_entry=entry,
                    stages=stages, minimum_reserves=reserve,
                    evidence={name: dict(bytes=path.stat().st_size, sha256=digest(path)) for name, path in evidence.items()})
    manifest_path = HERE/'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    shutil.copy2(manifest_path, out/manifest_path.name)
    evidence['manifest.json'] = manifest_path
    package = out/'REVIEW_PACKAGE_R11.zip'
    with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in sorted(evidence.items()):
            archive.write(path, name)
    with zipfile.ZipFile(package) as archive:
        for name, path in evidence.items():
            with archive.open(name) as member:
                if hashlib.file_digest(member, 'sha256').hexdigest() != digest(path):
                    raise RuntimeError(f'Package verification failed on {name}')
    (out/'REVIEW_PACKAGE_R11.zip.sha256').write_text(f'{digest(package)}  {package.name}\n')
    print(f'Verified {len(evidence)} package entries. Minimum reserves: {reserve}', flush=True)


if __name__ == '__main__':
    seal()
