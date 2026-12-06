"""Audit signed source contributions and test one matched topology expansion."""
import argparse
import json
from pathlib import Path

import numpy as np

from factorial import Context, extract
from metrics import P, dump
from model import NT, WINDOW, arm, dn_arrivals, simulate


def source_rank(context, categories):
    lo, hi = WINDOW
    count = np.asarray([np.count_nonzero((times >= lo) & (times < hi)) for times in context.trains])
    rows = []
    for category in np.unique(categories):
        for sign in (-1, 1):
            mask = (categories[context.source] == category) & (np.sign(context.weight) == sign)
            drives = count[context.source[mask]]*context.weight[mask]
            rows.append(dict(group=category, sign=sign, contact_edges=int(mask.sum()),
                             source_count=len(np.unique(context.source[mask])),
                             drive_edge_events=int(count[context.source[mask]].sum()),
                             jump_sum_mV=float(drives.sum())))
    return sorted(rows, key=lambda row: -abs(row['jump_sum_mV']))


def run(positive, topo, factorial, out):
    out.mkdir(exist_ok=False, parents=True)
    results75 = json.loads((factorial/'factorial.json').read_text())
    context = Context()
    with np.load(topo/'topology.npz') as graph:
        if not np.array_equal(context.bodies, graph['category_body_ids']):
            raise RuntimeError('Annotated source set differs from the event tape')
        group = graph['category']
        w = graph['weights_mV']
        ids = graph['body_ids']
    rank = source_rank(context, group)
    result = dict(source_contributions=rank, targeted={}, expansion={})
    drivers = dict(extract(positive))
    # The added cells now generate their own output. Discard their historical
    # outgoing events before replaying the remaining fixed boundary into the core.
    owned = np.isin(context.bodies[context.source], ids[5:])
    full = context.assemble(context.trains, owned, lambda times: np.ones(len(times), dtype=bool)).sum(1)
    result['excluded_now_internal_edges'] = int(owned.sum())
    result['excluded_now_internal_events'] = int(sum(len(context.trains[source]) for source in context.source[owned]))
    material = {key.split('_')[0] for key, val in results75['timing_effects'].items() if val['reproducible_at_margin']}
    if material:
        strongest = rank[0]
        mask = ((group[context.source] == strongest['group']) & (np.sign(context.weight) == strongest['sign']))
        chosen = np.isin(np.arange(len(group)), context.source[mask])
        shifted = context.transform('circular', P['seeds'][0], chosen)
        measured = {
            'dominant_shift': context.assemble(shifted).sum(1),
            'dominant_omit_drive': context.assemble(context.trains, mask, lambda t: (t >= WINDOW[0]) & (t < WINDOW[1])).sum(1),
            'dominant_omit_recovery': context.assemble(context.trains, mask, lambda t: t >= WINDOW[1]).sum(1),
        }
        for key, ticks in drivers.items():
            if key not in material:
                continue
            drives = np.stack([dn_arrivals(ticks, w[0, 1:5])+x for x in measured.values()], axis=1)
            values = simulate(w[1:5, 1:5], drives)
            for col, name in enumerate(measured):
                tag = f'{key}_{name}'
                result['targeted'][tag] = arm({field: array[:, col] for field, array in values.items()}, tag, out, ticks)
    else:
        result['targeted_status'] = 'NOT_RUN: no timing contrast repeated at the prespecified effect margin'
    dump(out/'boundary.json', result)
    closed = w[1:, 1:]
    opened = closed.copy()
    opened[4:, :4] = 0.
    labels = [(key, background) for key in drivers for background in ('none', 'actual')]
    arrivals = np.stack([dn_arrivals(drivers[key], w[0, 1:]) for key, _ in labels], axis=1)
    for col, (_, background) in enumerate(labels):
        if background == 'actual':
            arrivals[:, col, :4] += full
    # With the returning edges blocked the four observed cells must now follow a
    # four-node reference under exactly the retained (ownership-filtered) input.
    expected_core = simulate(closed[:4, :4], arrivals[:, :, :4])['spikes']
    for kind, weights in (('feedback_open', opened), ('feedback_intact', closed)):
        values = simulate(weights, arrivals)
        for col, (key, background) in enumerate(labels):
            tag = f'{key}_{background}_{kind}'
            subset = {field: array[:, col, :4] for field, array in values.items()}
            step, unit = np.nonzero(subset['spikes'])
            if kind == 'feedback_open':
                if not np.array_equal(subset['spikes'], expected_core[:, col]):
                    raise RuntimeError('Opening relay feedback must reproduce the matched four-node core')
                if background == 'none':
                    with np.load(factorial/f'{key}_{background}.npz') as old:
                        if not np.array_equal(step, old['spike_step']) or not np.array_equal(unit, old['spike_unit']):
                            raise RuntimeError('Single-source open feedback does not reproduce T75')
            group_stats = arm(subset, tag, out, drivers[key])
            relay_step, relay_unit = np.nonzero(values['spikes'][:, col, 4:])
            np.savez_compressed(out/f'{tag}_relay.npz', body_ids=ids[5:], spike_step=relay_step,
                                spike_unit=relay_unit, v_mV_0p1ms=values['v_mV'][::10, col, 4:],
                                g_mV_0p1ms=values['g_mV'][::10, col, 4:])
            result['expansion'][tag] = group_stats | dict(relay_spikes=np.bincount(relay_unit, minlength=len(ids)-5).tolist())
            print(tag, group_stats['pooled_author_hz'], group_stats['pooled_author_score'], group_stats['biological_gate'], flush=True)
        dump(out/'boundary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('positive', 'topology', 'factorial', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.positive, args.topology, args.factorial, args.output)
