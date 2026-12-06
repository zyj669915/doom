"""Matched event replay with the pinned author LIF update and a timed somatic drive."""
from pathlib import Path
import sys

import numpy as np

from metrics import HERE, P, R10, R11, dump, measure

sys.path.insert(0, str(HERE.parent/'2026-12-03-motor-boundary-r11'))
from replay import quantify

DT = .00001
NT = round(P['seconds']/DT)
DELAY = 180
WINDOW = [round(t/DT) for t in P['drive_s']]


def inputs():
    with np.load(R11/'tape/capture.npz') as tape, np.load(R11/'tape/boundary_edges.npz') as edge, np.load(R11/'tape/reset_state.npz') as initial:
        ordered = np.r_[P['driver_body_id'], P['body_ids']]
        source_col = np.flatnonzero(edge['source_body_ids'] == ordered[0]).item()
        step = tape['source_step'][tape['source_col'] == source_col]*10
        if len(step) != 49 or np.any(tape['bridge_g_mV']) or np.any(initial['pending_indices']):
            raise RuntimeError('Measured input or initial-state mismatch')
        with np.load(R10/'reference_followup/current_MaleCNS_v10.npz') as native:
            if not np.array_equal(ordered, native['body_ids']):
                raise RuntimeError('Archived body order mismatch')
            weights = native['weights'].T*.275
        if not np.array_equal(weights[1:, 1:], edge['internal_mV']):
            raise RuntimeError('Measured native and author reference disagree on core edges')
        idx = initial['module_indices']
        if np.any(initial['g'][idx] != 0) or np.any(initial['v'][idx] != -52) or np.any(initial['last'][idx] >= 0):
            raise RuntimeError('R11 initial state differs from author rest/empty queue')
        return weights, step


def simulate(weights, jumps, current_mV=None, delay=DELAY):
    """Batch arms over equal-sized circuits, with causal, independent delay lines."""
    # Author source uses V throughout. Slots in jumps are g jumps already due.
    w = weights/1000
    jump = jumps/1000
    dim = jump.shape[1:]
    current = np.zeros((len(jump), *dim)) if current_mV is None else current_mV/1000
    v, g = np.full(dim, -.052), np.zeros(dim)
    refractory = np.zeros(dim, dtype=np.int32)
    spikes = np.zeros(jump.shape, dtype=bool)
    voltage, g_out = np.empty_like(jump), np.empty_like(jump)
    with np.errstate(over='raise', invalid='raise'):
        for k in range(len(jump)):
            blocked = refractory > 0
            v[blocked] = -.052
            refractory[blocked] -= 1
            fired = v >= -.045
            v[fired] = -.052
            refractory[fired] = int(.0022/DT)
            g *= 1-DT/.005
            if k >= delay:
                g += spikes[k-delay] @ w
            g += jump[k]
            g[fired] = 0.
            v += (g-(v+.052)+current[k])*DT/.020
            spikes[k], voltage[k], g_out[k] = fired, v, g
    if not np.isfinite(voltage).all() or not np.isfinite(g_out).all() or np.max(np.abs(voltage)) >= 1.:
        raise RuntimeError('Model left finite voltage range')
    return dict(spikes=spikes, v_mV=voltage*1000, g_mV=g_out*1000)


def dn_arrivals(times, weights):
    x = np.zeros((NT, len(weights)))
    due = times+DELAY
    np.add.at(x, due[due < NT], weights)
    return x


def arm(result, name, path, driver, ids=None):
    idx, cell = np.nonzero(result['spikes'])
    m = measure(idx, cell, DT, NT, result['spikes'].shape[1], v=result['v_mV'], g=result['g_mV'])
    q, _ = quantify(result, DT, -52.)
    keep = (driver >= WINDOW[0]) & (driver < WINDOW[1])
    m.update(biological_gate=q['gate_pass'], gate_details=q['gates'], input_count=int(keep.sum()),
             driver_mean_hz=float(keep.sum()/np.diff(P['drive_s'])[0]),
             driver_isi_cv=float(np.std(np.diff(driver[keep]))/np.mean(np.diff(driver[keep]))))
    np.savez_compressed(path/f'{name}.npz', spike_step=idx.astype(np.int32), spike_unit=cell.astype(np.int16),
                        driver_step=driver, v_mV_0p1ms=result['v_mV'][::10], g_mV_0p1ms=result['g_mV'][::10],
                        dt_s=DT, state_dt_s=10*DT, body_ids=P['body_ids'] if ids is None else ids)
    return m


def positive(out):
    out.mkdir(exist_ok=False, parents=True)
    w, measured = inputs()
    constants = np.zeros((NT, 2, len(w)))
    stimulus_mV = 1000*P['author_current_nA']/P['membrane_conductance_nS']
    constants[:, 0, 0] = stimulus_mV
    constants[slice(*WINDOW), 1, 0] = stimulus_mV
    archive = simulate(w, np.zeros_like(constants[:, 0]), constants[:, 0], delay=int(.0018/DT))
    with np.load(R10/'reference_followup/current_MaleCNS_v10.npz') as old:
        ticks, units = np.nonzero(archive['spikes'][:249999])
        if not np.array_equal(ticks, old['spike_step']) or not np.array_equal(units, old['spike_unit']):
            raise RuntimeError('T74 author numerical positive failed')
    reference = simulate(w, np.zeros_like(constants[:, 1]), constants[:, 1])
    author = np.flatnonzero(reference['spikes'][:, 0])
    start, end = WINDOW
    uniform = (np.rint((start+(np.arange(len(measured))+.5)*(end-start)/len(measured))/10)*10).astype(int)
    drivers = (author, measured, uniform)
    ext = np.stack([dn_arrivals(row, w[0, 1:]) for row in drivers], axis=1)
    replay = simulate(w[1:, 1:], ext)
    if not np.array_equal(reference['spikes'][:, 1:], replay['spikes'][:, 0]):
        raise RuntimeError('Author spikes do not reproduce the directly driven local reference')
    seam_error = float(max(np.max(np.abs(reference[key][:, 1:]-replay[key][:, 0])) for key in ('v_mV', 'g_mV')))
    if seam_error > 1.e-6:
        raise RuntimeError('Author-soma to replay voltage/synaptic seam mismatch')
    m = dict(numerical_source_positive=True, author_soma_replay_max_error_mV=seam_error, drive_mV_equivalent=stimulus_mV,
             dn_jump_mV=w[0, 1:].tolist(), module_to_dn_mV=w[1:, 0].tolist(), arms={})
    for col, (name, driver) in enumerate(zip(('author', 'measured', 'uniform49'), drivers, strict=True)):
        values = {key: value[:, col] for key, value in replay.items()}
        m['arms'][name] = arm(values, name, out, driver)
        m['arms'][name]['total_dn_arrival_mV'] = ext[:, col].sum(0).tolist()
        print(name, m['arms'][name]['driver_mean_hz'], m['arms'][name]['per_unit_author_score_freq'], flush=True)
    dump(out/'positive.json', m)


if __name__ == '__main__':
    positive(Path(sys.argv[1]))
