"""Audit the mixed-clock handoff on genuine cut edges and recorded event times."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from metrics import R11, dump
from model import DELAY
from topology import GRAPH


def cut(matrix, nodes):
    inbound = matrix[:, nodes].tocoo()
    keep = (~np.isin(inbound.row, nodes)) & (inbound.data != 0)
    outer_to_inner = (inbound.row[keep], nodes[inbound.col[keep]], inbound.data[keep])
    outbound = matrix[nodes].tocoo()
    keep = (~np.isin(outbound.col, nodes)) & (outbound.data != 0)
    inner_to_outer = (nodes[outbound.row[keep]], outbound.col[keep], outbound.data[keep])
    return outer_to_inner, inner_to_outer


def batch(edges, spikes, e2_recipient):
    src, dst, g = edges
    events = []
    for edge, (source, recipient, jump) in enumerate(zip(src, dst, g, strict=True)):
        release = spikes.get(source, np.zeros(0, dtype=np.int64))
        due = release+DELAY
        delivery = (due+9)//10*10 if e2_recipient else due
        events.extend(zip(release, due, delivery, np.full(len(due), edge), np.full(len(due), recipient),
                          np.full(len(due), jump), strict=True))
    return np.asarray(events, dtype=np.float64).reshape(-1, 6)


def test(topology, boundary, out):
    out.mkdir(parents=True, exist_ok=False)
    result = json.loads((boundary/'boundary.json').read_text())
    baseline = result['expansion']['measured_none_feedback_intact']
    contextual = result['expansion']['measured_actual_feedback_intact']
    if not baseline['biological_gate']:
        dump(out/'candidate.json', dict(live_mixed_solver=False, blocked='Expanded isolated reference failed'))
        return
    graph = read_compiled(GRAPH, verify=True)
    net = build_hybrid(graph, build_optic_lobe(graph, load_ensemble(), model=0), LIFParams(), bridge_gain_hz=100)
    ids = graph['neuron_body_id'][net.spiking_neuron]
    lookup = {body: i for i, body in enumerate(ids)}
    with np.load(topology/'topology.npz') as meta:
        moved_ids = meta['body_ids'][1:]
    module = np.asarray([lookup[body] for body in moved_ids])
    if np.unique(module).size != len(moved_ids) or net.params.delay_steps*10 != DELAY:
        raise RuntimeError('Ownership or physical delay mismatch')
    matrix = csr_matrix((net.lif_weights_mv, net.lif_indices, net.lif_indptr), shape=(len(ids), len(ids)))
    routes_in, routes_out = cut(matrix, module)
    tag = 'measured_none_feedback_intact'
    outer = {}
    with np.load(R11/'tape/boundary_edges.npz') as edge, np.load(R11/'tape/capture.npz') as tape:
        for col, body in enumerate(edge['source_body_ids']):
            if body not in moved_ids:
                outer[lookup[body]] = tape['source_step'][tape['source_col'] == col]*10
    inner = {}
    for labels, filename in ((module[:4], f'{tag}.npz'), (module[4:], f'{tag}_relay.npz')):
        with np.load(boundary/filename) as trace:
            for col, index in enumerate(labels):
                inner[index] = trace['spike_step'][trace['spike_unit'] == col]
    if set(inner).intersection(outer):
        raise RuntimeError('Both engines supplied spikes for the same cell')
    events_a = batch(routes_in, outer, False)
    events_b = batch(routes_out, inner, True)
    event_sets = (events_a, events_b)
    for stream in event_sets:
        if len(stream) == 0 or not np.all(stream[:, 1]-stream[:, 0] == DELAY):
            raise RuntimeError('Missing cut direction or wrong physical delay')
        if np.unique(stream[:, [0, 3]], axis=0).shape[0] != len(stream):
            raise RuntimeError('Duplicate edge delivery from one presynaptic spike')
    if not np.all(events_b[:, 2]%10 == 0) or np.any((events_b[:, 2]-events_b[:, 1]) >= 10):
        raise RuntimeError('Invalid recipient-grid timestamp')
    streams = np.concatenate([np.c_[np.full(len(stream), i), stream] for i, stream in enumerate(event_sets)])
    ordering = np.lexsort((streams[:, 4], streams[:, 0], streams[:, 3]))
    ordered = streams[ordering]
    split = 60000
    published = ordered[ordered[:, 3] < split]
    pending = ordered[(ordered[:, 1] < split) & (ordered[:, 3] >= split)]
    future_release = ordered[ordered[:, 1] >= split]
    if not len(pending):
        raise RuntimeError('Snapshot did not exercise in-flight events')
    restored = np.concatenate((pending.copy(), future_release))
    restored = restored[np.lexsort((restored[:, 4], restored[:, 0], restored[:, 3]))]
    np.testing.assert_array_equal(np.concatenate((published, restored)), ordered)
    np.savez_compressed(out/'candidate_queue.npz', columns=['direction', 'release_tick', 'physical_due_tick', 'dispatch_tick',
                                                           'local_edge', 'recipient_index', 'jump_mV'],
                        scheduled=ordered, pending_at_600ms=pending, ordered_body_ids=ids)
    incoming_source_ids = np.unique(routes_in[0])
    missing = incoming_source_ids[~np.isin(incoming_source_ids, list(outer))]
    report = dict(moved_body_ids=moved_ids.tolist(), fixture_pass=True, all_native_nodes_plus_module=len(ids),
                  core_only_real_context_pass=contextual['biological_gate'], isolated_pass=baseline['biological_gate'],
                  routing_events_by_direction=[len(x) for x in event_sets], pending_restored=len(pending),
                  e2_recipient_max_quantization_us=int((events_b[:, 2]-events_b[:, 1]).max()*10),
                  graph_edges_in=len(routes_in[0]), graph_edges_out=len(routes_out[0]),
                  inbound_source_ids_without_event_tape=len(missing),
                  unmapped_graded_input_edges=int(np.isin(net.bridge_target, module).sum()),
                  graded_feedback_edges=int(np.isin(net.feedback_source, module).sum()),
                  live_mixed_solver=False, reason='Concept fixture only. Real-context local reference failed and the new relay boundary source tape is incomplete.')
    dump(out/'candidate.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('topology', 'boundary', 'output'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    test(a.topology, a.boundary, a.output)
