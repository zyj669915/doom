"""Whole CNS E2 validation using the official bidirectional HybridTorch."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import HybridReference, HybridTorch, LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe

from backend import load_r5
from bench import publish


def run(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    _, _, _, az, _, _ = load_r5(args.r5)
    args.output.mkdir(parents=True, exist_ok=False)
    graph = read_compiled(args.r5 / "compiled", verify=True)
    lobe = build_optic_lobe(graph, load_ensemble(), model=0)
    with np.load(args.r5 / "optic_lobe_r5_net.npz", allow_pickle=False) as r5:
        for key, result in [("source", lobe.network.source), ("target", lobe.network.target),
                            ("weight", lobe.network.weight), ("bias", lobe.network.bias),
                            ("tau", lobe.network.time_const_s)]:
            assert np.array_equal(r5[key], result), f"official graph R5 identity failed for {key}"
    network = build_hybrid(graph, lobe, LIFParams(), bridge_gain_hz=100)
    types = np.asarray(graph.strings["type"])[graph["neuron_type"][network.spiking_neuron]]
    classes = np.asarray(graph.strings["superclass"])[graph["neuron_superclass"][network.spiking_neuron]]
    eyes = graph["neuron_side"][network.spiking_neuron]
    neuropils = graph["neuron_partition"][network.spiking_neuron]
    groups = {
        "vp_left": np.flatnonzero((classes == "visual_projection") & (eyes == 1)),
        "vp_right": np.flatnonzero((classes == "visual_projection") & (eyes == 2)),
        "DNa02": np.flatnonzero(np.char.startswith(types, "DNa02")),
        "DNp20": np.flatnonzero(np.char.startswith(types, "DNp20")),
        "LC10": np.flatnonzero(np.char.startswith(types, "LC10")),
        "other_descending": np.flatnonzero(np.char.startswith(classes, "descending_neuron")
                                           & ~np.char.startswith(types, "DNa02")
                                           & ~np.char.startswith(types, "DNp20")),
        "vnc_motor": np.flatnonzero(classes == "vnc_motor"),
    }
    if "partition" in graph.strings:
        partitions = np.asarray(graph.strings["partition"])[neuropils]
        assert np.all(partitions[groups["vnc_motor"]] == "nerve_cord")
    assert all(len(ids) for ids in groups.values()), {name: len(ids) for name, ids in groups.items()}
    samples = np.unique(np.concatenate([chosen[:32] for chosen in groups.values()]))
    if args.backend == "cuda":
        engine = HybridTorch(network, 0.005, device="cuda:0")
        residency = {name: str(t.device) for name, t in {
            "graded_bias": engine.graded.bias, "graded_indices": engine.graded.source,
            "graded_weights": engine.graded.weight, "lif_weights": engine.lif.weights,
            "lif_indices": engine.lif.indices, "bridge": engine.bridge, "feedback": engine.feedback,
        }.items()}
        assert all(value == "cuda:0" for value in residency.values())
        sync = torch.cuda.synchronize
    else:
        engine = HybridReference(network, 0.005)
        residency = {"all": "cpu NumPy float64"}
        sync = lambda: None
    b, c = network.bridge_source, network.bridge_target
    assert len(b) and len(c) and len(network.feedback_source)
    publish(args.output, "network.json", network.report | {
        "compiled_cells": graph.n_neurons, "groups": {k: len(v) for k, v in groups.items()},
        "class_names": sorted(set(classes)), "residency": residency, "trace_neurons": samples.tolist(),
    })
    gray = np.full((20, len(az)), 0.5)
    conditions = {"gray": gray, "flash": gray.copy(), "left": gray.copy(),
                  "right": gray.copy(), "moving_edge": gray.copy()}
    conditions["flash"][:15] = 1
    with np.load(args.bench / "parity_stimuli.npz", allow_pickle=False) as panels:
        conditions["left"][:] = panels["r5_left_panel"]
        conditions["right"][:] = panels["r5_right_panel"]
    for f, angle in enumerate(np.linspace(-25, 25, 20)):
        conditions["moving_edge"][f] = np.where(az <= angle, 1, 0)
    np.savez_compressed(args.output / "stimuli.npz", **conditions)
    for name, stimulus in conditions.items():
        sync()
        ts = time.perf_counter()
        result = engine.run(stimulus, seed=0, t_pre_s=1.0, grey=0.5,
                            record_graded=np.unique(network.bridge_source)[::32],
                            trace_spiking=samples)
        sync()
        seconds = time.perf_counter() - ts
        spikes = result.spikes.spike_counts()
        ticks, neurons = result.spikes.spike_times()
        np.savez_compressed(args.output / f"{name}.npz", spike_counts=spikes, spike_tick=ticks,
                            spike_neuron=neurons, graded=result.graded, graded_units=result.graded_units,
                            lif_trace=result.spikes.traces_mv, trace_units=samples)
        publish(args.output, f"{name}.json", {"seconds_including_gray": seconds,
                  "total_spikes": int(spikes.sum()), "spiking_cells": int((spikes != 0).sum()),
                  "groups": {k: int(spikes[ids].sum()) for k, ids in groups.items()}})
        print(args.backend, name, seconds, spikes.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "cuda"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    parser.add_argument("--bench", type=Path, default=Path("../../runs/bench"))
    run(parser.parse_args())
