"""Recompute historical and new endpoints on the same clock and window."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
R10 = Path('/root/doom-r10/runs')
R11 = Path('/root/doom-r11/runs')
sys.path.insert(0, str(HERE.parent/'2026-12-03-sensorimotor-r10'))
from rhythm import phase, score

P = json.loads((HERE/'protocol.json').read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def measure(step, unit, dt, nt, n, *, window=None, v=None, g=None, withdrawal=True):
    start, end = P['analysis_s'] if window is None else window
    edges = [round(t*1000) for t in (start, end)]
    t = step*dt
    win = (t >= start) & (t < end)
    bins = np.zeros((round(nt*dt*1000), n))
    np.add.at(bins, (np.minimum(np.floor(t*1000+1.e-9).astype(int), len(bins)-1), unit), 1)
    activity = gaussian_filter1d(bins*1000., 8, axis=0)[slice(*edges)]
    per = [score(col, .001) for col in activity.T]
    means = np.bincount(unit[win], minlength=n)/(end-start)
    pooled = activity.mean(1)
    value, frequency = score(pooled, .001)
    half = len(activity)//2
    phase_a = phase(activity[:half], .001, per[0][1])
    phase_b = phase(activity[half:], .001, per[0][1])
    phase_diff = [None if a is None or b is None else float(abs((a-b+180)%360-180))
                  for a, b in zip(phase_a, phase_b, strict=True)]
    power = np.abs(np.fft.rfft((pooled-pooled.mean())*np.hanning(len(pooled))))
    freqs = np.fft.rfftfreq(len(pooled), .001)
    valid = (freqs >= 2) & (freqs <= 50)
    nominal = freqs[valid][np.argmax(power[valid])] if valid.any() and np.ptp(pooled) > 1.e-6 else 0.
    peaks = find_peaks(pooled, prominence=max(.2*np.ptp(pooled), 1.e-6), distance=40)[0]
    intervals = np.diff(peaks)
    result = dict(window_s=[start, end], fft_resolution_hz=1/(end-start), mean_spike_hz=means.tolist(),
                  per_unit_author_score_freq=per, pooled_author_score=value, pooled_author_hz=frequency,
                  pooled_fft_hz=float(nominal), pooled_p95_p05_hz_per_cell=float(np.diff(np.percentile(pooled, [5, 95]))[0]),
                  pooled_phase_deg=phase(activity, .001, per[0][1]), phase_change_deg=phase_diff,
                  pooled_peak_cycles=len(intervals), pooled_peak_interval_median_ms=float(np.median(intervals)) if len(intervals) else None,
                  pooled_peak_interval_cv=float(np.std(intervals)/np.mean(intervals)) if len(intervals) > 1 else None,
                  baseline_spikes=np.bincount(unit[t < P['baseline_s'][1]], minlength=n).tolist(), recovery=None)
    if withdrawal and v is not None and g is not None:
        state_t = np.arange(len(v))*dt
        lower = P['drive_s'][1]
        recover = state_t >= lower
        near_rest = (np.max(np.abs(v+52), axis=1) <= .1) & (np.max(np.abs(g), axis=1) <= .1)
        last_bad = np.flatnonzero(recover & ~near_rest)
        from_i = last_bad[-1]+1 if len(last_bad) else round(lower/dt)
        dwell = round(P['recovery_dwell_ms']/1000/dt)
        stable = float(state_t[from_i]-lower) if from_i+dwell <= len(v) else None
        lo, hi = P['recovery_s']
        mask = (state_t >= lo) & (state_t < hi)
        off_t = t[(t >= lower) & (t < nt*dt)]
        result['recovery'] = dict(settling_ms=None if stable is None else stable*1000,
                                  last_spike_latency_ms=float((off_t[-1]-lower)*1000) if len(off_t) else None,
                                  late_spikes=int(((t >= lo) & (t < hi)).sum()),
                                  late_max_v_offset_mV=float(np.max(np.abs(v[mask]+52))),
                                  late_max_abs_g_mV=float(np.max(np.abs(g[mask]))))
    return result


def historical(out):
    out.mkdir(exist_ok=False, parents=True)
    result = {}
    cases = [('R10_MANC_300ms', R10/'local/MANC_published_duration.npz', [0.03, .30], .00001, 30000, 1),
             ('R10_MANC_2p5s_original_window', R10/'local/MANC_extended.npz', [.03, 2.499], .00001, 250000, 1),
             ('R10_MANC_2p5s_common_window', R10/'local/MANC_extended.npz', [.6, 1.9], .00001, 250000, 1),
             ('R10_MaleCNS_v10', R10/'reference_followup/current_MaleCNS_v10.npz', [.6, 1.9], .00001, 250000, 0),
             ('R11_paper_full', R11/'replay_verified/paper_full.npz', [.6, 1.9], .00001, 250000, None),
             ('R11_paper_right_only', R11/'replay_verified/paper_right_only.npz', [.6, 1.9], .00001, 250000, None),
             ('R11_E2_full', R11/'replay_verified/E2_full.npz', [.6, 1.9], .0001, 25000, None),
             ('R11_E2_right_only', R11/'replay_verified/E2_right_only.npz', [.6, 1.9], .0001, 25000, None)]
    for name, path, window, dt, nt, driver in cases:
        with np.load(path) as raw:
            step, unit, ids = raw['spike_step'], raw['spike_unit'], raw['body_ids']
            keep = np.ones(len(ids), dtype=bool)
            if driver is not None:
                if name.startswith('R10_MANC'):
                    driver = np.flatnonzero(ids == 10093).item()
                keep[driver] = False
            count = int(keep.sum())
            take = keep[unit]
            v = raw['v_mV'] if 'v_mV' in raw else None
            g = raw['g_mV'] if 'g_mV' in raw else None
            result[name] = measure(step[take], (np.cumsum(keep)-1)[unit[take]], dt, nt, count,
                                   window=window, v=v, g=g, withdrawal=driver is None)
            result[name]['body_ids'] = ids[keep].tolist()
            if driver is not None:
                result[name]['driver_mean_spike_hz'] = float(np.count_nonzero((unit == driver)&(step*dt >= window[0])&(step*dt < window[1]))/np.diff(window)[0])
    tape = np.load(R11/'tape/capture.npz')
    edges = np.load(R11/'tape/boundary_edges.npz')
    col = np.flatnonzero(edges['source_body_ids'] == 10056).item()
    dn = tape['source_step'][tape['source_col'] == col]*float(tape['dt_ms'])/1000
    result['R11_driver'] = {key: float(np.count_nonzero((dn >= lo)&(dn < hi))/(hi-lo))
                            for key, (lo, hi) in [('mean_drive_hz', P['drive_s']), ('mean_analysis_hz', P['analysis_s'])]}
    result['R11_driver']['count'] = len(dn)
    dump(out/'historical_metrics.json', result)
    for name, row in result.items():
        print(name, row.get('per_unit_author_score_freq', row), flush=True)


if __name__ == '__main__':
    historical(Path(sys.argv[1]))
