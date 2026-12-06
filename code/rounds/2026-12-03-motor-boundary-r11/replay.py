"""Compare native and author LIF dynamics under a fixed measured boundary tape."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
R10 = Path('/root/doom-r10')
sys.path.insert(0, str(HERE.parent/'2026-12-03-sensorimotor-r10'))
from rhythm import phase, score

P = json.loads((HERE/'protocol.json').read_text())


def signed_tape(capture, edges, only_dn=False):
    """Signed unfiltered arrival opportunities, before recipient-specific gating."""
    size, n = capture['native_spikes'].shape
    delay = int(capture['delay_steps'])
    arrival = np.zeros((size, 2, n))
    per_edge = np.zeros(len(edges['inbound_mV']), dtype=np.int64)
    for i, (source, target, weight) in enumerate(zip(edges['inbound_source'], edges['inbound_target'], edges['inbound_mV'], strict=True)):
        if only_dn and edges['source_body_ids'][source] != P['right_dn_body_id']:
            continue
        due = capture['source_step'][capture['source_col'] == source]+delay
        due = due[due < size]
        arrival[due, int(weight < 0), target] += weight
        per_edge[i] = len(due)
    return arrival, per_edge


def native(external, bridge, weights, initial_v, initial_g, initial_last, refractory, capture):
    v, g, last = initial_v.copy(), initial_g.copy(), initial_last.copy()
    spikes = np.zeros(external.shape, bool)
    voltage = np.empty_like(external)
    conductance = np.empty_like(external)
    delay = int(capture['delay_steps'])
    a, b, c = [float(capture[key]) for key in ('a', 'b', 'c')]
    rest, reset, threshold = [float(capture[key]) for key in ('v_rest_mV', 'v_reset_mV', 'v_threshold_mV')]
    for k, incoming in enumerate(external):
        available = k-last >= refractory
        v[available] = rest + (v[available]-rest)*a + g[available]*c
        g[available] *= b
        fired = available & (v > threshold)
        last[fired] = k
        available[fired] = False
        internal = spikes[k-delay] @ weights if k >= delay else 0.
        g += (internal+incoming)*available
        g += bridge[k]*available
        v[fired] = reset
        g[fired] = 0.
        spikes[k], voltage[k], conductance[k] = fired, v, g
    return dict(spikes=spikes, v_mV=voltage, g_mV=conductance)


def paper(external_mV, weights_mV, initial_v_mV, initial_g_mV, *, dt_s, delay, constant_V=0.):
    """Author step order, using a lossless input seam at the g delivery stage."""
    v, g = initial_v_mV.copy()/1000, initial_g_mV.copy()/1000
    weights = weights_mV/1000
    refractory = np.zeros(len(v), dtype=np.int64)
    ref_ticks = int(.0022/dt_s)
    spikes = np.zeros(external_mV.shape, bool)
    voltage = np.empty_like(external_mV)
    conductance = np.empty_like(external_mV)
    external_V = external_mV/1000
    for k, incoming in enumerate(external_V):
        blocked = refractory > 0
        v[blocked] = -.052
        refractory[blocked] -= 1
        fired = v >= -.045
        v[fired] = -.052
        refractory[fired] = ref_ticks
        g *= 1-dt_s/.005
        if k >= delay:
            g += spikes[k-delay] @ weights
        g += incoming
        g[fired] = 0.
        v += (g-(v+.052)+constant_V)*dt_s/.020
        spikes[k], voltage[k], conductance[k] = fired, v, g
    return dict(spikes=spikes, v_mV=voltage*1000, g_mV=conductance*1000)


def author_oracle(weights, dn_weights):
    source = R10/'external'/'files'/'lif_dynamics.py'
    spec = importlib.util.spec_from_file_location('published_lif', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    combined = np.zeros((5, 5))
    combined[0, 1:] = dn_weights
    combined[1:, 1:] = weights
    dt = P['paper_dt_s']
    settings = dict(V_rest=-.052, V_reset=-.052, V_thresh=-.045, t_refractory=.0022,
                    tau_membrane=.020, tau_synaptic=.005, w_synaptic=.000275,
                    t_delay=.0018, membrane_conductance=10e-9, V_init=-.052,
                    dt=dt, simulation_time=.3, network_input=.15e-9,
                    network_size=5, network_weights=combined.T/.275)
    drive = np.r_[1., np.zeros(4)]
    voltage, spikes = module.run_LIF_network(settings, drive)
    delay = int(settings['t_delay']/dt)
    local = paper(np.zeros_like(voltage), combined, np.full(5, -52.), np.zeros(5),
                  dt_s=dt, delay=delay, constant_V=drive*settings['network_input']/settings['membrane_conductance'])
    mismatches = int(np.count_nonzero(spikes != local['spikes']))
    # The unmodified author code appends each voltage array by reference.
    # The following iteration can reset entries in that same array in place.
    # Compare both the raw substep history and this exact published observable.
    true_v = local['v_mV']
    author_view = true_v.copy()
    tick = np.arange(len(spikes))[:, None]
    last = np.maximum.accumulate(np.where(local['spikes'], tick, -10**9), axis=0)
    overwritten = ((tick[:-1]+1-last[:-1]) <= int(settings['t_refractory']/dt)) | local['spikes'][1:]
    author_view[:-1][overwritten] = settings['V_reset']*1000
    error = float(np.max(np.abs(voltage*1000-author_view)))
    return dict(spike_mismatches=mismatches, max_voltage_error_mV=error,
                raw_substep_vs_aliased_voltage_error_mV=float(np.max(np.abs(voltage*1000-true_v))),
                author_aliased_voltage_entries=int(np.count_nonzero(overwritten)),
                spikes=spikes.sum(0).tolist(), published_delay_ticks=delay,
                passed=mismatches == 0 and error < P['max_native_error_mV'])


def quantify(result, dt, rest):
    spikes = result['spikes']
    t = np.arange(len(spikes))*dt
    start, end = P['analysis_s']
    baseline = (t >= P['baseline_s'][0]) & (t < P['baseline_s'][1])
    recover = (t >= P['recovery_s'][0]) & (t < P['recovery_s'][1])
    active = (t >= start) & (t < end)
    per_ms = round(.001/dt)
    rates = gaussian_filter1d(spikes.reshape(-1, per_ms, spikes.shape[1]).sum(1)*1000., 8, axis=0)
    window = rates[round(start*1000):round(end*1000)]
    per_unit = np.asarray([score(x, .001) for x in window.T])
    pooled = score(window.sum(1), .001)
    mid = round(P['block_duration_s']*1000)
    reference = per_unit[0, 1]
    first = phase(window[:mid], .001, reference)
    second = phase(window[mid:], .001, reference)
    phase_change = [None if a is None or b is None else float(abs((b-a+180)%360-180))
                    for a, b in zip(first, second, strict=True)]
    counts = spikes[active].sum(0)
    baseline_counts, recovery_counts = spikes[baseline].sum(0), spikes[recover].sum(0)
    recovery_v = float(np.max(np.abs(result['v_mV'][recover]-rest)))
    recovery_g = float(np.max(np.abs(result['g_mV'][recover])))
    lo, hi = P['frequency_hz']
    checks = dict(recruitment=bool(np.all(counts >= P['minimum_drive_spikes_per_node'])),
                  frequency=bool(np.all((per_unit[:, 1] >= lo) & (per_unit[:, 1] <= hi))),
                  shared_period=bool(np.ptp(per_unit[:, 1]) <= P['max_frequency_difference_hz']),
                  rhythm_score=bool(np.all(per_unit[:, 0] >= P['min_author_score'])),
                  phase_stability=all(x is not None and x <= P['max_block_phase_shift_deg'] for x in phase_change),
                  no_baseline_spikes=not baseline_counts.any(),
                  recovery=not recovery_counts.any() and recovery_v <= .1 and recovery_g <= .1)
    return dict(drive_spikes=counts.tolist(), baseline_spikes=baseline_counts.tolist(),
                recovery_spikes=recovery_counts.tolist(), scores=per_unit[:, 0].tolist(),
                frequency_hz=per_unit[:, 1].tolist(), pooled_score=pooled[0], pooled_frequency_hz=pooled[1],
                reference_frequency_hz=float(reference), phase_latest_deg=phase(window, .001, reference),
                phase_left_deg=first, phase_right_deg=second, phase_change_deg=phase_change,
                recovery_max_v_offset_mV=recovery_v, recovery_max_abs_g_mV=recovery_g,
                gates=checks, gate_pass=all(checks.values())), rates


def run(tape, out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(tape/'capture.npz') as fh:
        cap = dict(fh)
    with np.load(tape/'boundary_edges.npz') as fh:
        edges = dict(fh)
    with np.load(tape/'reset_state.npz') as fh:
        ids = fh['module_indices']
        initial = {key: fh[key][ids] for key in ('v', 'g', 'last', 'refractory')}
        if len(fh['pending_indices']) or int(fh['k']) or int(fh['seed']) != P['seed']:
            raise RuntimeError('Replay reset-state mismatch')
    if np.any(cap['bridge_g_mV'] != 0):
        raise RuntimeError('Paper bridge calibration required for a nonzero graded input')
    r10_runs = R10/'runs'
    locked = json.loads((r10_runs/'recruited'/'locked_protocol.json').read_text())
    dn_column = np.flatnonzero(edges['source_body_ids'] == P['right_dn_body_id']).item()
    dn_steps = cap['source_step'][cap['source_col'] == dn_column]
    with np.load(r10_runs/'anatomy'/'motor_graph.npz') as mapping, np.load(r10_runs/'recruited'/'DNg100_right.npz') as historical:
        old_dn_steps = historical['step'][historical['spike_unit'] == mapping['DNg100'][1]]
        old_counts_match = np.array_equal(cap['global_spikes'], historical['global_spikes'])
    requested = np.asarray(locked['schedule_steps'])+1
    dn_exact = np.array_equal(dn_steps, old_dn_steps) and np.isin(requested, dn_steps).all()
    if not old_counts_match or not dn_exact or len(cap['native_spikes']) != round(P['seconds']*1000/float(cap['dt_ms'])):
        raise RuntimeError('Capture did not match the R10 full-length intervention')
    external, edge_events = signed_tape(cap, edges)
    dn_only, dn_edge_events = signed_tape(cap, edges, only_dn=True)
    np.savez_compressed(out/'arrival_inputs.npz', signed_mV=external, right_only_signed_mV=dn_only,
                        per_inbound_edge_events=edge_events, right_only_per_inbound_edge_events=dn_edge_events)
    dt_native = float(cap['dt_ms'])/1000
    dt_paper = P['paper_dt_s']
    ratio = round(dt_native/dt_paper)
    if not np.isclose(ratio*dt_paper, dt_native):
        raise RuntimeError('Boundary clocks are incommensurate')
    weights = edges['internal_mV']
    zero_bridge = cap['bridge_g_mV']
    dn_weights = np.zeros(len(ids))
    dn_edges = edges['inbound_source'] == dn_column
    np.add.at(dn_weights, edges['inbound_target'][dn_edges], edges['inbound_mV'][dn_edges])
    oracle = author_oracle(weights, dn_weights)
    native_result = native(external.sum(1), zero_bridge, weights, *initial.values(), cap)
    parity = dict(spike_mismatches=int(np.count_nonzero(native_result['spikes'] != cap['native_spikes'])),
                  max_voltage_error_mV=float(np.max(np.abs(native_result['v_mV']-cap['native_v_mV']))),
                  max_g_error_mV=float(np.max(np.abs(native_result['g_mV']-cap['native_g_mV']))))
    parity['passed'] = parity['spike_mismatches'] == 0 and max(parity['max_voltage_error_mV'], parity['max_g_error_mV']) < P['max_native_error_mV']
    result = dict(native_oracle=parity, paper_oracle=oracle, r10_exact=True,
                  scheduled_spikes=len(requested), actual_right_dn_spikes=len(dn_steps),
                  extra_right_dn_steps=np.setdiff1d(dn_steps, requested).tolist(),
                  inbound_per_module_signed_event_count=[np.bincount(edges['inbound_target'][edges['inbound_mV']*sign>0],
                      weights=edge_events[edges['inbound_mV']*sign>0], minlength=len(ids)).astype(int).tolist() for sign in (1, -1)],
                  right_dn_g_mV=dn_weights.tolist(), arms={})
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    if not parity['passed'] or not oracle['passed']:
        raise RuntimeError('A numerical oracle failed; result retained, paper replay not interpreted')
    for name, drive, paper_solver, internal_delay in (
        ('E2_full', external, False, None),
        ('paper_full', external, True, int(cap['delay_steps'])*ratio),
        ('paper_full_original_truncation', external, True, oracle['published_delay_ticks']),
        ('E2_right_only', dn_only, False, None),
        ('paper_right_only', dn_only, True, int(cap['delay_steps'])*ratio),
    ):
        if paper_solver:
            fine = np.zeros((len(drive)*ratio, len(ids)))
            fine[::ratio] = drive.sum(1)
            values = paper(fine, weights, initial['v'], initial['g'], dt_s=dt_paper, delay=internal_delay)
            dt = dt_paper
        else:
            values = native_result if name == 'E2_full' else native(drive.sum(1), zero_bridge, weights, *initial.values(), cap)
            dt = dt_native
        stats, rates = quantify(values, dt, float(cap['v_rest_mV']))
        step, unit = np.nonzero(values['spikes'])
        np.savez_compressed(out/f'{name}.npz', spike_step=step, spike_unit=unit, v_mV=values['v_mV'],
                            g_mV=values['g_mV'], dt_s=dt, rates_1ms=rates, body_ids=edges['module_body_ids'])
        result['arms'][name] = stats
        (out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(name, stats['drive_spikes'], stats['frequency_hz'], stats['gate_pass'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tape', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.tape, args.output)
