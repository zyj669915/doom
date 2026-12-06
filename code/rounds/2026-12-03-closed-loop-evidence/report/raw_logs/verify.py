"""Verify raw control logs and export a side-by-side matched replay."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from upstream_bci import NeuralControls

ARMS = ('live', 'readout_zero', 'execution_zero')


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frame_sequence(path):
    frames = []
    with Image.open(path) as gif:
        for j in range(gif.n_frames):
            gif.seek(j)
            frames.extend([gif.convert('RGB')]*max(round(gif.info.get('duration', 100)/100), 1))
    return frames


def render(path, videos, rows):
    sequences = [frame_sequence(video) for video in videos]
    pictures = []
    panel_width, panel_height = sequences[0][0].size
    for i in range(len(rows[0])+1):
        canvas = Image.new('RGB', (panel_width*2, panel_height+47), '#10222f')
        draw = ImageDraw.Draw(canvas)
        for lane, (sequence, log, label) in enumerate(zip(sequences, rows, ('Live four-cell readout', 'Matched control: motor commands blocked'), strict=True)):
            x = lane*panel_width
            canvas.paste(sequence[min(i,len(sequence)-1)], (x,24))
            draw.text((x+7,6), label, fill='white')
            if i < len(log):
                turn, forward, _, fire = log[i]['actual']
                message = f'Tic {i+1:02d}    turn {turn:+.2f}    forward {forward:.2f}    fire {int(fire)}'
            else:
                message = 'Final frame'
            draw.text((x+7,panel_height+29), message, fill='#f2d39b')
        pictures.append(canvas)
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=130, loop=0)


def verify(run, out):
    out.mkdir(exist_ok=False)
    summary = json.loads((run/'results.json').read_text())
    resource = json_lines(run/'resources.jsonl')
    if resource[-1].get('status') != 0:
        raise RuntimeError('The resource-supervised run did not exit cleanly')
    data = run/'trials'
    checked = {}
    by_layout = {}
    endpoint = []
    for layout in summary['layouts']:
        by_layout[layout] = {}
        for arm in ARMS:
            key = f'{layout}_{arm}'
            rows = json_lines(data/f'{key}.jsonl')
            reset = json.loads((data/f'{key}_reset.json').read_text())
            if reset['k'] != 0 or reset['seed'] != 0:
                raise RuntimeError(f'Invalid reset {key}')
            with np.load(data/f'{key}_retina.npz') as raw:
                values = raw['intensity']
            if len(rows) != 30 or len(values) != len(rows):
                raise RuntimeError(f'Incomplete trajectory {key}')
            decoder = NeuralControls(summary['readout'], mode='bci')
            for j, (row, frame) in enumerate(zip(rows, values, strict=True)):
                if digest(frame) != row['retina_sha256'] or row['neural_ms'] != (j+1)*100:
                    raise RuntimeError(f'Observation provenance mismatch {key}, tic {j+1}')
                np.testing.assert_array_equal(np.asarray(row['spikes_25ms']).sum(0), row['spikes'])
                fed = [0]*4 if arm == 'readout_zero' else row['spikes']
                np.testing.assert_array_equal(fed, row['supplied_spikes'])
                decoded = decoder.decode(np.asarray(fed), .1)
                output = (decoded['turn'], decoded['forward'], 0., float(decoded['attack']))
                np.testing.assert_array_equal(output, row['predicted'])
                np.testing.assert_allclose(row['actual'], row['submitted'], rtol=0, atol=1e-9)
                expected = [0.]*4 if arm == 'execution_zero' else output
                np.testing.assert_array_equal(expected, row['submitted'])
                if j and rows[j-1]['next_frame_sha256'] != row['frame_sha256']:
                    raise RuntimeError(f'Game frame handoff mismatch {key}, tic {j+1}')
            checked[key] = len(rows)
            by_layout[layout][arm] = rows
            if arm == 'live':
                endpoint.append(dict(layout=layout, total_abs_yaw=sum(abs(row['yaw_delta']) for row in rows),
                                     total_displacement=sum(row['move_delta'] for row in rows),
                                     ammo_spent=sum(row['shots'] for row in rows), attack_tics=sum(bool(row['actual'][3]) for row in rows)))
    suitable = [key for key, info in summary['layouts'].items() if info['feedback_verified']]
    if suitable:
        # Show a validated scenario, preferring one with physical movement and firing.
        representative = max(suitable, key=lambda name: (summary['layouts'][name]['actual_ammo_spent'] > 0,
                                                          summary['layouts'][name]['actual_displacement']))
        render(out/'closed_loop.gif', [data/f'{representative}_{arm}.gif' for arm in ('live', 'execution_zero')],
               [by_layout[representative][arm] for arm in ('live', 'execution_zero')])
    else:
        representative = None
    report = dict(trials=checked, total_ticks=sum(checked.values()), layouts_with_feedback_chain=suitable,
                  representative=representative, physical_outcomes=endpoint,
                  wall_s=resource[-1]['elapsed_s'], resource_exit=resource[-1]['status'])
    (out/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    files = [run/'results.json', run/'console.log', run/'resources.jsonl', out/'verification.json',
             *sorted(data.glob('*.jsonl')), *sorted(data.glob('*_retina.npz')), *sorted(data.glob('*_reset.json')),
             *sorted((run/'wads').glob('*.wad'))]
    archive_path = out/'action_logs.zip'
    with zipfile.ZipFile(archive_path, 'x', zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        for f in files:
            archive.write(f, str(f.relative_to(run)) if f.is_relative_to(run) else f.name)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Invalid archive CRC')
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    verify(a.run, a.output)
