"""Test matched driver-by-context conditions and source-preserving timing controls."""
import argparse
from pathlib import Path

import numpy as np

from metrics import P, R11, dump
from model import DELAY, DT, NT, WINDOW, arm, dn_arrivals, inputs, simulate


class Context:
    def __init__(self):
        with np.load(R11/'tape/capture.npz') as tape, np.load(R11/'tape/boundary_edges.npz') as edge:
            self.bodies = edge['source_body_ids']
            self.driver = np.flatnonzero(self.bodies == P['driver_body_id']).item()
            self.trains = []
            for col in range(len(self.bodies)):
                ticks = tape['source_step'][tape['source_col'] == col]*10+DELAY
                self.trains.append(ticks[ticks < NT] if col != self.driver else np.zeros(0, dtype=int))
            self.source = edge['inbound_source']
            self.target = edge['inbound_target']
            self.weight = edge['inbound_mV']
        self.lo, self.hi = (tick//10 for tick in WINDOW)

    def transform(self, mode, seed, mask=None):
        rng = np.random.default_rng(seed)
        lo, hi = self.lo, self.hi
        span = hi-lo
        max_phase = round(P['phase_only_max_shift_ms']*10)
        transformed = []
        for i, times in enumerate(self.trains):
            middle = (times >= lo*10) & (times < hi*10)
            if not middle.any() or (mask is not None and not mask[i]):
                transformed.append(times.copy())
                continue
            native = times[middle]//10-lo
            if mode == 'count_shuffle':
                changed = np.sort(rng.choice(span, len(native), replace=False))
            else:
                phase = rng.integers(1, span) if mode == 'circular' else rng.integers(-max_phase, max_phase+1)
                changed = np.sort((native+phase)%span)
                before = np.sort(np.diff(np.r_[native, native[0]+span]))
                after = np.sort(np.diff(np.r_[changed, changed[0]+span]))
                np.testing.assert_array_equal(before, after)
            shifted = times.copy()
            shifted[middle] = (changed+lo)*10
            np.testing.assert_array_equal(shifted[~middle], times[~middle])
            if np.unique(shifted).size != times.size or np.any((shifted[middle] < lo*10) | (shifted[middle] >= hi*10)):
                raise RuntimeError('Reordering lost, duplicated or moved a drive-window event')
            transformed.append(shifted)
        return transformed

    def assemble(self, trains, omit_edge=None, omit_times=None):
        signed = np.zeros((NT, 2, len(P['body_ids'])))
        for j, (source, target, weight) in enumerate(zip(self.source, self.target, self.weight, strict=True)):
            due = trains[source]
            if omit_edge is not None and omit_edge[j]:
                due = due[~omit_times(due)]
            signed[due, int(weight < 0), target] += weight
        return signed

    def totals(self, timeline):
        start, end = WINDOW
        return timeline[start:end].sum(0)


def extract(positive):
    for name in ('measured', 'author'):
        with np.load(positive/f'{name}.npz') as raw:
            yield name, raw['driver_step']


def test(positive, topo, out):
    import json

    control = json.loads((positive/'positive.json').read_text())
    if not control['numerical_source_positive'] or not (topo/'topology.npz').is_file():
        raise RuntimeError('Numerical reference or structural audit not complete')
    out.mkdir(parents=True, exist_ok=False)
    weights, _ = inputs()
    drivers = dict(extract(positive))
    context = Context()
    full = context.assemble(context.trains)
    with np.load(R11/'replay_verified/arrival_inputs.npz') as actual:
        expected = actual['signed_mV']-actual['right_only_signed_mV']
        if not np.allclose(full[::10], expected, rtol=0, atol=1.e-9):
            raise RuntimeError('Context ledger did not recover the original signed R11 tape')
    net_bg = full.sum(1)
    empty = np.zeros_like(net_bg)
    dng = {name: dn_arrivals(ticks, weights[0, 1:]) for name, ticks in drivers.items()}
    results = dict(drivers={name: len(ticks) for name, ticks in drivers.items()}, base={}, randomized={}, context_totals_mV=context.totals(full).tolist())
    base_names = [(key, name) for key in dng for name in ('none', 'actual')]
    base = simulate(weights[1:, 1:], np.stack([dng[key]+(net_bg if name == 'actual' else empty) for key, name in base_names], axis=1))
    for col, (key, name) in enumerate(base_names):
        local = {field: values[:, col] for field, values in base.items()}
        if (key, name) == ('measured', 'actual'):
            with np.load(R11/'replay_verified/paper_full.npz') as old:
                step, unit = np.nonzero(local['spikes'])
                if not np.array_equal(step, old['spike_step']) or not np.array_equal(unit, old['spike_unit']):
                    raise RuntimeError('Factorial measured full does not reproduce R11')
        tag = f'{key}_{name}'
        results['base'][tag] = arm(local, tag, out, drivers[key])
    dump(out/'factorial.json', results)
    for seed in P['seeds']:
        controls = {}
        for mode in ('circular', 'count_shuffle', 'phase_only'):
            times = context.transform(mode, seed)
            shifted = context.assemble(times)
            np.testing.assert_allclose(context.totals(shifted), context.totals(full), rtol=0, atol=1.e-8)
            start, end = WINDOW
            np.testing.assert_array_equal(shifted[:start], full[:start])
            np.testing.assert_array_equal(shifted[end:], full[end:])
            controls[mode] = shifted.sum(1)
            np.savez_compressed(out/f'input_{mode}_{seed}.npz', indptr=np.r_[0, np.cumsum(list(map(len, times)))],
                                due_step=np.concatenate(times), source_body_ids=context.bodies,
                                signed_total_mV=context.totals(shifted))
        names = [(key, mode) for key in dng for mode in controls]
        raw = simulate(weights[1:, 1:], np.stack([dng[key]+controls[mode] for key, mode in names], axis=1))
        for col, (key, mode) in enumerate(names):
            tag = f'{key}_{mode}_{seed}'
            local = {field: values[:, col] for field, values in raw.items()}
            results['randomized'][tag] = arm(local, tag, out, drivers[key])
        dump(out/'factorial.json', results)
        print(seed, [(mode, results['randomized'][f'measured_{mode}_{seed}']['pooled_author_score']) for mode in controls], flush=True)
    base_score = {key: m['pooled_author_score'] for key, m in results['base'].items()}
    results['score_interaction'] = ((base_score['author_actual']-base_score['author_none'])-
                                    (base_score['measured_actual']-base_score['measured_none']))
    effects = {}
    for key in dng:
        for mode in ('circular', 'count_shuffle', 'phase_only'):
            base = base_score[f'{key}_actual']
            delta = [results['randomized'][f'{key}_{mode}_{seed}']['pooled_author_score']-base for seed in P['seeds']]
            limit = P['context_effect_author_score']
            effects[f'{key}_{mode}'] = dict(delta=delta, reproducible_at_margin=all(x >= limit for x in delta) or all(x <= -limit for x in delta))
    results['timing_effects'] = effects
    dump(out/'factorial.json', results)
    print('interaction', results['score_interaction'], 'timing', effects, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('positive', type=Path)
    parser.add_argument('topology', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    test(args.positive, args.topology, args.output)
