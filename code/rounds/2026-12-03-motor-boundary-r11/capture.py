"""Record an exact boundary tape with the unchanged R10 E2 integrator."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
import torch

HERE = Path(__file__).resolve().parent
R10 = Path('/root/doom-r10/runs')
sys.path.insert(0, str(HERE.parent/'2026-12-03-sensorimotor-r10'))
from full_motor import MotorProbe

PROTOCOL = json.loads((HERE/'protocol.json').read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def boundary(net, ids):
    weights = csr_matrix((net.lif_weights_mv, net.lif_indices, net.lif_indptr),
                         shape=(net.n_spiking, net.n_spiking))
    internal = weights[ids][:, ids].toarray()
    inbound = weights[:, ids].tocoo()
    keep = (~np.isin(inbound.row, ids)) & (inbound.data != 0)
    src = inbound.row[keep]
    sources = np.unique(src)
    outbound = weights[ids].tocoo()
    out_keep = (~np.isin(outbound.col, ids)) & (outbound.data != 0)
    return dict(internal_mV=internal, source_indices=sources,
                inbound_source=np.searchsorted(sources, src), inbound_target=inbound.col[keep],
                inbound_mV=inbound.data[keep], outbound_source=outbound.row[out_keep],
                outbound_target_index=outbound.col[out_keep], outbound_mV=outbound.data[out_keep])


def archive_reset(path, brain, ids):
    state = brain.lif
    if any(x.numel() for x in state.pending) or state.drive.events or len(state.act_np) or len(state.mod_np):
        raise RuntimeError('Unexpected initial spike queue or active drive')
    if state.k or state.adaptation.count_nonzero() or state.mute.count_nonzero():
        raise RuntimeError('Unexpected reset phase, adaptation or presynaptic mute mask')
    arrays = {name: getattr(state, name).cpu().numpy() for name in ('v', 'g', 'last', 'refractory', 'adaptation', 'mute')}
    arrays.update(graded=brain.graded.cpu().numpy(), graded_baseline=brain.baseline.cpu().numpy(),
                  rate=brain.rate.cpu().numpy(), seed=state.seed, k=state.k, module_indices=ids,
                  pending_indptr=np.zeros(len(state.pending)+1, dtype=np.int32),
                  pending_indices=np.empty(0, dtype=np.int32))
    np.savez_compressed(path, **arrays)


def capture(out, switch_reference=None):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    probe = MotorProbe(R10/'anatomy')
    brain, sim, net = probe.brain, probe.sim, probe.net
    params = net.params
    brain.reset()
    bodies = probe.setup.graph['neuron_body_id'][net.spiking_neuron]
    ids = np.asarray([np.flatnonzero(bodies == body).item() for body in PROTOCOL['module_body_ids']])
    dn = int(probe.dns[1])
    if int(bodies[dn]) != PROTOCOL['right_dn_body_id'] or dn in ids:
        raise RuntimeError('Right DNg100 mapping mismatch')
    edge = boundary(net, ids)
    edge.update(source_body_ids=bodies[edge['source_indices']],
                outbound_target_body_ids=bodies[edge['outbound_target_index']], module_body_ids=bodies[ids])
    archive_reset(out/'reset_state.npz', brain, ids)
    np.savez_compressed(out/'boundary_edges.npz', **edge)
    schedule = np.asarray(json.loads((R10/'recruited'/'locked_protocol.json').read_text())['schedule_steps'])
    frame_count = round(PROTOCOL['seconds']/sim.dt_graded)
    n = frame_count * sim.steps_per_graded
    gray = np.full(net.graded.n_columns, 0.5)
    src_gpu = torch.as_tensor(edge['source_indices'], device='cuda')
    ids_gpu = torch.as_tensor(ids, device='cuda')
    dn_gpu = torch.as_tensor([dn], device='cuda')
    router = None
    if switch_reference is not None:
        from routing import NativeBoundarySwitch

        cut_targets = torch.as_tensor(np.unique(edge['outbound_target_index']), device='cuda')
        start, end = [round(t*1000/params.dt_ms) for t in PROTOCOL['e2_switch_s']]
        router = NativeBoundarySwitch(sim.lif, ids_gpu, cut_targets, start, end)
    step_model = sim.lif.advance if router is None else router.advance
    journal = torch.empty((n, len(src_gpu)), dtype=torch.bool, device='cuda')
    state = torch.empty((n, 3, len(ids)), dtype=torch.float64, device='cuda')
    native_spikes = torch.empty((n, len(ids)), dtype=torch.bool, device='cuda')
    global_counts = np.empty(n, dtype=np.int32)
    corrections = []
    slots = set(schedule.tolist())
    a, _, c = params.decay()
    k = streak = 0
    sample_steps = round(100/params.dt_ms)
    print(f'FP64 ready: {len(ids)} module cells, {len(src_gpu)} presynaptic neurons, {n} steps', flush=True)
    with torch.inference_mode():
        for _ in range(frame_count):
            feedback = sim._feedback(brain.rate)/net.bridge_gain_hz
            brain.graded = sim.source.step(brain.graded, gray, feedback)
            direct = sim._bridge(sim._relu(brain.graded)-brain.baseline)*sim.dt_lif_s
            for _ in range(sim.steps_per_graded):
                fired = step_model(brain.lif, direct)
                brain.lif.spikes.pop()
                if k in slots:
                    available = (k+1-brain.lif.last[dn_gpu]) >= brain.lif.refractory[dn_gpu]
                    prediction = params.v0_mv+(brain.lif.v[dn_gpu]-params.v0_mv)*a+brain.lif.g[dn_gpu]*c
                    addition = ((params.v_th_mv+.1-prediction)/a).clamp_min(0)*available
                    brain.lif.v.index_add_(0, dn_gpu, addition)
                    corrections.append([k, addition.item()])
                brain.rate = sim._add_spikes(brain.rate*sim.decay, fired, 1./sim.tau_filter_s)
                journal[k] = brain.lif.last[src_gpu] == k
                native_spikes[k] = brain.lif.last[ids_gpu] == k
                state[k, 0] = brain.lif.v[ids_gpu]
                state[k, 1] = brain.lif.g[ids_gpu]
                state[k, 2] = direct[ids_gpu]
                global_counts[k] = fired.numel()
                k += 1
            if k % sample_steps == 0:
                hz = global_counts[k-sample_steps:k].sum()/(0.1*net.n_spiking)
                streak = streak+1 if hz > PROTOCOL['global_stop_hz'] else 0
                if streak == 2:
                    break
    src = journal[:k].cpu().numpy()
    local = native_spikes[:k].cpu().numpy()
    trace = state[:k].cpu().numpy()
    src_step, src_col = np.nonzero(src)
    np.savez_compressed(out/'capture.npz', source_step=src_step.astype(np.int32), source_col=src_col.astype(np.int32),
                        native_spikes=local, native_v_mV=trace[:, 0], native_g_mV=trace[:, 1], bridge_g_mV=trace[:, 2],
                        global_spikes=global_counts[:k], clamp_corrections=np.asarray(corrections), dt_ms=params.dt_ms,
                        n_lif=net.n_spiking, delay_steps=params.delay_steps, refractory_steps=params.refractory_steps,
                        a=a, b=params.decay()[1], c=c, v_rest_mV=params.v0_mv, v_reset_mV=params.v_rst_mv,
                        v_threshold_mV=params.v_th_mv, tau_m_ms=params.t_mbr_ms, tau_syn_ms=params.tau_ms)
    dn_col = np.flatnonzero(edge['source_body_ids'] == PROTOCOL['right_dn_body_id']).item()
    observed = np.flatnonzero(src[:, dn_col])
    with np.load(R10/'recruited'/'DNg100_right.npz') as old:
        old_global_equal = np.array_equal(global_counts[:k], old['global_spikes'])
        old_dn = old['step'][old['spike_unit'] == probe.data['DNg100'][1]]
        old_dn_equal = np.array_equal(observed, old_dn)
    result = dict(steps=k, expected_steps=n, burst_stop=streak == 2, native_spikes=local.sum(0).tolist(),
                  matched_dn_spikes=int(np.isin(schedule+1, observed).sum()), requested_dn_spikes=len(schedule),
                  observed_dn_spikes=observed.tolist(), source_count=len(src_gpu),
                  r10_dn_spikes_exact=bool(old_dn_equal), nonscheduled_dn_spikes=np.setdiff1d(observed, schedule+1).tolist(),
                  input_edges=len(edge['inbound_mV']), output_edges=len(edge['outbound_mV']),
                  bridge_abs_max_mV=float(np.abs(trace[:, 2]).max()), r10_global_counts_exact=bool(old_global_equal),
                  max_global_100ms_hz=float(global_counts[:k-k%sample_steps].reshape(-1, sample_steps).sum(1).max()/(.1*net.n_spiking)),
                  runtime_s=time.perf_counter()-started)
    write_json(out/'capture_summary.json', result)
    print({key: value for key, value in result.items() if key != 'observed_dn_spikes'}, flush=True)
    if k != n or not np.isin(schedule+1, observed).all() or not old_dn_equal or not old_global_equal:
        raise RuntimeError('Full E2 trace incomplete or does not reproduce the R10 intervention')
    if router is not None:
        check_switch(out, switch_reference, edge, router, src_step, src_col, local, trace)


def check_switch(out, reference, edges, router, src_step, src_col, local, trace):
    start, end = router.start, router.end
    delay = router.params.delay_steps
    with np.load(reference/'capture.npz') as baseline:
        checks = dict(source_step_equal=bool(np.array_equal(baseline['source_step'], src_step)),
                      source_ids_equal=bool(np.array_equal(baseline['source_col'], src_col)),
                      module_spikes_equal=bool(np.array_equal(baseline['native_spikes'], local)),
                      max_v_error_mV=float(np.max(np.abs(baseline['native_v_mV']-trace[:, 0]))),
                      max_g_error_mV=float(np.max(np.abs(baseline['native_g_mV']-trace[:, 1]))))
    target_free = torch.stack(router.target_free).cpu().numpy()
    targets = router.targets.cpu().numpy()
    pre_step, pre_unit = np.nonzero(local)
    inbound, outbound, inbound_accepted, outbound_accepted = [np.zeros(2, dtype=int) for _ in range(4)]
    last = np.maximum.accumulate(np.where(local, np.arange(len(local))[:, None], -10**9), axis=0)
    module_free = np.arange(len(local))[:, None]-last >= router.params.refractory_steps
    for source, target, weight in zip(edges['inbound_source'], edges['inbound_target'], edges['inbound_mV'], strict=True):
        due = src_step[src_col == source]+delay
        due = due[(due >= start) & (due < end)]
        inbound[int(weight < 0)] += len(due)
        inbound_accepted[int(weight < 0)] += module_free[due, target].sum()
    for source, target, weight in zip(edges['outbound_source'], edges['outbound_target_index'], edges['outbound_mV'], strict=True):
        due = pre_step[pre_unit == source]+delay
        due = due[(due >= start) & (due < end)]
        outbound[int(weight < 0)] += len(due)
        outbound_accepted[int(weight < 0)] += target_free[due-start, np.searchsorted(targets, target)].sum()
    checks['passed'] = (checks['source_step_equal'] and checks['source_ids_equal'] and checks['module_spikes_equal']
                        and max(checks['max_v_error_mV'], checks['max_g_error_mV']) < PROTOCOL['max_native_error_mV']
                        and inbound_accepted.sum() > 0 and outbound_accepted.sum() > 0
                        and len(router.transitions) == 2 and not router.enabled)
    np.savez_compressed(out/'switch_receptivity.npz', target_indices=targets, target_free=target_free,
                        start_step=start, end_step=end, module_free=module_free[start:end])
    checks.update(transitions=router.transitions, inbound_events_by_sign=inbound.tolist(),
                  outbound_events_by_sign=outbound.tolist(), inbound_accepted_by_sign=inbound_accepted.tolist(),
                  outbound_accepted_by_sign=outbound_accepted.tolist())
    write_json(out/'switch_summary.json', checks)
    print({key: val for key, val in checks.items() if key != 'transitions'}, flush=True)
    if not checks['passed']:
        raise RuntimeError('Live reversible E2 ownership check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--switch-reference', type=Path)
    args = parser.parse_args()
    capture(args.output, args.switch_reference)
