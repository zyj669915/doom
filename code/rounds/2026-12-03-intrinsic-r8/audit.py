"""R7 read-only action audit. R8 bindings never change R7 evidence."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


R7 = Path('/root/doom-r7/runs')


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    files = [R7/'full_e2'/name for name in ('action_readouts.npz','stimuli.npz','report.json','spikes_fp64.npz')]
    files.extend([R7/'full_e2_closed/fp32_VP.json', R7/'e2_closed_resources.jsonl'])
    rows = json.loads(files[-2].read_text())
    cases = []
    for row in rows:
        x = np.asarray(row['trace'])
        pre = np.r_[row['initial'], x[:-1, 1]]
        correct = int(np.count_nonzero(x[:, 0]*pre < 0))
        cases.append(dict(initial=row['initial'], final=row['final'], n=len(x), success=row['success'],
                          correct_turns=correct, max_abs_command=float(abs(x[:, 0]).max()),
                          saturated=int(np.count_nonzero(abs(x[:, 0])>=4.999)),
                          near_zero=int(np.count_nonzero(abs(x[:, 0])<.5)),
                          first_abs_confidence=float(abs(x[0, 2])), late_median_abs_confidence=float(np.median(abs(x[1:, 2]))),
                          max_command_yaw_residual=float(np.max(abs(x[:, 1]-pre-x[:, 0])))))
    with np.load(files[0]) as raw, np.load(files[1]) as stimuli:
        angles = stimuli['angles'].astype(float)
        probe = {}
        for key in [k for k in raw.files if k.startswith('fp64_')]:
            x = raw[key].astype(float)
            left, right = x[:10:2].mean(0), x[1:10:2].mean(0)
            score = (x[10:]-(left+right)/2) @ (right-left)
            probe[key] = dict(shape=x.shape, correct=int((np.sign(score)==np.sign(angles[10:])).sum()),
                              scores=score.tolist())
    data = dict(sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                fp32_actual_loop=cases, original_open_loop=probe,
                stop=json.loads(files[-1].read_text().splitlines()[-1]),
                initialization=['1 s gray graded baseline only', 'fresh LIF and zero rate per episode'],
                same_first_window=True, continuous_state_only_in_r7_closed=True,
                stimulus_labels_nominal_angles=angles.tolist())
    (output/'audit.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
