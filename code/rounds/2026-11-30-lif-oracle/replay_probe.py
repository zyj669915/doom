"""Bounded replay of fixed frames using the production Numba LIF states."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np
import pyarrow.feather as feather

from drive_wakeup import wake_nonquiescent

ROOT = Path(r"D:\doom")
VENDOR = Path(r"D:\fly\doomfly")
DATA = VENDOR / "connectome_data/malecns_v1/normalized/neurons.feather"
sys.path.insert(0, str(ROOT / "code"))
from live import brain as brain_module
from live import loop
from live.retina import Retina
from live.readout import MeasuredReadout, load_manifest

SEED = 41073
FRAME_MS = 100.0
DT = 0.1
WARM = 3
N_FRAMES = 8


@njit(cache=True)
def arrivals(ptr, post, weight, refractory, queue, queue_count, slot, e_in, i_in):
    """Sum writes eligible at delivery, before the production step runs."""
    for q in range(queue_count[slot]):
        source = queue[slot, q]
        for edge in range(ptr[source], ptr[source + 1]):
            target = post[edge]
            if refractory[target] > 1:
                continue
            value = weight[edge]
            if value > 0:
                e_in[target] += value
            elif value < 0:
                i_in[target] -= value


@njit(cache=True)
def fired_this_tick(queue, queue_count, slot, tick, first_spike):
    for q in range(queue_count[slot]):
        cell = queue[slot, q]
        if first_spike[cell] < 0:
            first_spike[cell] = tick


@njit(cache=True)
def instrumented_steps(ptr, post, weight, v, g, refractory, drive, queue,
                       queue_count, cursor, steps, dt, counts, active, flags, size,
                       e_in, i_in, first_spike):
    delay = int(round(1.8 / dt))
    for _ in range(steps):
        arrivals(ptr, post, weight, refractory, queue, queue_count,
                 cursor % len(queue), e_in, i_in)
        fired_at = cursor
        cursor = brain_module_advance(ptr, post, weight, v, g, refractory, drive,
                                     queue, queue_count, cursor, 1, dt, counts,
                                     active, flags, size)
        fired_this_tick(queue, queue_count, (fired_at + delay) % len(queue), fired_at, first_spike)
    return cursor


brain_module_advance = brain_module.advance


def state_dict(brain):
    keys = ("v", "g", "drive", "refractory", "queue", "queue_count", "counts", "luminance",
            "active", "active_flag", "nactive", "stim", "cursor", "total_spikes", "sim_ms")
    return {k: getattr(brain, k) for k in keys}


def checksum(*fields):
    h = hashlib.sha256()
    for field in fields:
        a = np.asarray(field)
        h.update(str(a.dtype).encode())
        h.update(repr(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def make_frames():
    black = np.zeros((480, 640, 3), np.uint8)
    gray = np.full_like(black, 128)
    phase = []
    for p in range(N_FRAMES):
        stripe = np.where((np.arange(640) - 8 * p) % 64 < 32, 230, 25).astype(np.uint8)
        phase.append(np.broadcast_to(stripe[None, :, None], black.shape).copy())
    shuffled = np.random.default_rng(SEED).permutation(N_FRAMES).tolist()
    if shuffled in [list(range(N_FRAMES)), [0, *range(N_FRAMES - 1, 0, -1)]]:
        raise ValueError("degenerate shuffle")
    replay = {"black": [black] * N_FRAMES, "gray": [gray] * N_FRAMES,
              "right": phase, "left": [phase[i] for i in [0, *range(N_FRAMES-1, 0, -1)]],
              "shuffle": [phase[i] for i in shuffled]}
    return replay, shuffled


def target_set(brain, manifest):
    nodes = feather.read_table(DATA, columns=["source_id", "cell_type", "neurotransmitter"],
                               memory_map=True).to_pandas()
    if not np.array_equal(brain.ids, nodes.source_id):
        raise ValueError("node type join does not match graph order")
    types = nodes.cell_type.fillna("").astype(str).to_numpy(dtype=str)
    nt = nodes.neurotransmitter.fillna("").astype(str).to_numpy(dtype=str)
    sc = brain.superclass
    layers = {label: np.flatnonzero(mask) for label, mask in (
        ("R1_R6_mapped", np.isin(np.arange(brain.n), brain.retina)),
        ("R1_R6_unmapped", (types == "R1-R6") & ~np.isin(np.arange(brain.n), brain.retina)),
        ("L1", types == "L1"), ("L2", types == "L2"), ("L3", types == "L3"),
        ("Mi1", types == "Mi1"), ("Tm3", types == "Tm3"),
        ("T4", np.char.startswith(types, "T4")), ("T5", np.char.startswith(types, "T5")),
        ("visual_projection", sc == "visual_projection"), ("descending", sc == "descending_neuron"),
        ("cb_intrinsic", sc == "cb_intrinsic"), ("vnc_intrinsic", sc == "vnc_intrinsic"),
        ("vnc_motor", sc == "vnc_motor"), ("cb_motor", sc == "cb_motor"),
    )}
    rng = np.random.default_rng(SEED)
    degree = np.diff(brain.ptr)
    inc_degree = np.bincount(brain.post, minlength=brain.n)
    early = int(layers["L1"][len(layers["L1"]) // 2])
    late = next(e["index"] for e in manifest["readouts"]
                if e["type"] == "DNpe017" and e["side"] == "R")
    matches = {}
    for label, core in (("early", early), ("late", late)):
        other = np.flatnonzero((sc == sc[core]) & (nt == nt[core])
                               & (types != types[core]) & (degree > 0))
        if not len(other):
            raise ValueError(f"no matched control for {label}")
        distance = (abs(np.log1p(degree[other]) - np.log1p(degree[core]))
                    + abs(np.log1p(inc_degree[other]) - np.log1p(inc_degree[core])))
        best = other[np.argsort(distance, kind="stable")[:10]]
        matches[f"pulse_{label}_target"] = core
        matches[f"pulse_{label}_matched"] = int(rng.choice(best))
    representatives = {e["index"] for e in manifest["readouts"]} | set(matches.values())
    for idx in layers.values():
        if len(idx):
            representatives.add(int(idx[len(idx) // 2]))
    for i in sorted(representatives):
        layers[f"cell_{i}"] = np.array([i])
    rows = {str(i): {"body_id": str(brain.ids[i]), "type": str(types[i]),
                     "superclass": str(sc[i]), "transmitter": str(nt[i]),
                     "out_degree": int(degree[i]), "in_degree": int(inc_degree[i])}
            for i in sorted(representatives)}
    return layers, matches, rows


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def run(output, check_limits):
    brain = brain_module.StimBrain(loop.GRAPH)
    manifest = load_manifest(loop.MANIFEST)
    layers, pulse_targets, representatives = target_set(brain, manifest)
    frames, shuffled = make_frames()
    retina = Retina(brain.uv, mode="lattice", viewport="upstream")
    modes = [(p, "B", 1, None) for p in ("black", "gray", "right", "left", "shuffle")]
    modes += [("right", "A", 1, None), ("right", "B", 20, None), ("left", "B", 20, None)]
    modes += [("black", "B", 1, name) for name in pulse_targets]
    stimulus = {
        "split": "exploratory validation, no held-out test executed", "seed": SEED,
        "clock": {"dt_ms": DT, "frame_ms": FRAME_MS, "frame_hz_in_brain_time": 10,
                  "warm_black_frames": WARM, "measurement_frames": N_FRAMES},
        "patterns": {p: [checksum(frame) for frame in series] for p, series in frames.items()},
        "shuffle_phase_order": shuffled,
        "rgb": {"gray": 128, "motion_low": 25, "motion_high": 230, "period_px": 64,
                "phase_delta_px": 8, "shape": [480, 640, 3]},
        "model": {"lamina_bias_equivalent_mv": 12, "sugar": False, "retina": "lattice/upstream",
                  "adapt_tau_frames": retina.adapt_tau, "adapt_beta": retina.adapt_beta,
                  "no_vizdoom_or_actions": True},
        "runs": [{"pattern": p, "solver": mode, "gain": gain, "pulse": name}
                 for p, mode, gain, name in modes],
        "pulse_targets_graph_index": pulse_targets, "pulse_equivalent_mv": 30,
        "pulse_duration_ms": FRAME_MS, "cells": representatives,
        "layer_membership": {name: {"n": len(idx), "sha256": checksum(idx)} for name, idx in layers.items()},
    }
    for _ in range(WARM):
        brain.step(retina.step(frames["black"][0]), FRAME_MS,
                   retina_gain_vec=retina.rgain, lamina_bias=12.0)
        check_limits()
    snapshot = {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in state_dict(brain).items()}
    e_in = np.zeros(brain.n)
    i_in = np.zeros(brain.n)
    first_spike = np.full(brain.n, -1, dtype=np.int32)
    stimulus["warm_state_sha256"] = checksum(*snapshot.values(), retina.adapt)
    warm_retina = retina.adapt.copy()
    write_json(output / "stimulus_manifest.json", stimulus)
    state_hashes = {}
    scope = {"wakeup": False}

    def traced_advance(*args):
        ptr, post, weight, v, g, refractory, drive, queue, qcount, cursor, steps, dt, counts, active, flags, size = args
        if scope["wakeup"]:
            wake_nonquiescent(active, flags, size, drive, v, g, refractory)
        e_in.fill(0)
        i_in.fill(0)
        first_spike.fill(-1)
        return instrumented_steps(ptr, post, weight, v, g, refractory, drive, queue, qcount,
                                  cursor, steps, dt, counts, active, flags, size,
                                  e_in, i_in, first_spike)

    brain_module.advance = traced_advance
    response_sums = {}
    try:
        with (output / "propagation.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run", "pattern", "solver", "gain", "pulse", "frame", "end_neural_ms",
                             "layer", "n", "active_count", "spiking_count", "spikes", "mean_hz",
                             "v_mean_mv", "v_min_mv", "v_max_mv", "net_g_mean_mv", "drive_mean_eq_mv",
                             "drive_max_eq_mv", "accepted_e_sum_eq_mv", "accepted_i_abs_sum_eq_mv",
                             "first_spike_ms_from_probe", "near_threshold_sample_fraction",
                             "nonfinite_fraction", "fixed_turn", "fixed_forward", "fixed_attack"])
            for pattern, mode, gain, pulse in modes:
                check_limits()
                label = pulse or f"{mode}_{gain}_{pattern}"
                for key, value in snapshot.items():
                    setattr(brain, key, value.copy() if isinstance(value, np.ndarray) else value)
                retina.adapt[:] = warm_retina
                scope["wakeup"] = mode == "B"
                readout = MeasuredReadout(manifest, None, brain.n)
                hashes = []
                total_spikes = np.zeros(brain.n, dtype=np.int64)
                for frame_index, frame in enumerate(frames[pattern]):
                    check_limits()
                    brain.clear_stim()
                    if pulse and frame_index == 0:
                        brain.add_stim([pulse_targets[pulse]], 30)
                    counts, _ = brain.step(retina.step(frame), FRAME_MS,
                                           retina_gain_vec=gain * retina.rgain, lamina_bias=12.0)
                    action = readout.decode(counts, FRAME_MS / 1000)
                    hashes.append(checksum(*state_dict(brain).values(), e_in, i_in, first_spike))
                    total_spikes += counts
                    for layer, idx in layers.items():
                        if not len(idx):
                            continue
                        v, g, d = brain.v[idx], brain.g[idx], brain.drive[idx]
                        ticks = first_spike[idx]
                        valid = ticks[ticks >= 0]
                        latency = round((valid.min() - snapshot["cursor"]) * DT, 6) if len(valid) else ""
                        writer.writerow([label, pattern, mode, gain, pulse or "", frame_index,
                                         (frame_index + 1) * FRAME_MS, layer, len(idx),
                                         int(brain.active_flag[idx].sum()), int((counts[idx] > 0).sum()),
                                         int(counts[idx].sum()), counts[idx].mean() * 10,
                                         v.mean(), v.min(), v.max(), g.mean(), d.mean(), d.max(),
                                         e_in[idx].sum(), i_in[idx].sum(), latency,
                                         (v >= -46).mean(), (~np.isfinite(v) | ~np.isfinite(g)).mean(),
                                         action["turn"], action["forward"], int(action["attack"])])
                    stream.flush()
                state_hashes[label] = hashes
                response_sums[label] = total_spikes
                print(label, "spikes", int(total_spikes.sum()), "final active", int(brain.nactive[0]), flush=True)
                if label == "A_1_right" and hashes != state_hashes["B_1_right"]:
                    write_json(output / "propagation_summary.json",
                               {"status": "INVALID", "reason": "A/B diverged under ordinary input",
                                "completed": list(state_hashes), "per_frame_hashes": state_hashes})
                    return 3
    finally:
        brain_module.advance = brain_module_advance
    dsi = {}
    for gain in (1, 20):
        left, right = (response_sums[f"B_{gain}_{p}"] for p in ("left", "right"))
        dsi[str(gain)] = {}
        for name, idx in layers.items():
            ls, rs = int(left[idx].sum()), int(right[idx].sum())
            dsi[str(gain)][name] = {"left_spikes": ls, "right_spikes": rs,
                                   "signed_pooled_dsi": (rs - ls) / (rs + ls) if ls + rs else None}
    write_json(output / "propagation_summary.json",
               {"status": "PASS", "ordinary_a_b_hash_match": state_hashes["A_1_right"] == state_hashes["B_1_right"],
                "per_frame_hashes": state_hashes, "dsi": dsi})
    return 0
