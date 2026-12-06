"""Stepwise comparison of the installed Numba path and independent Brian2."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import brian2 as b2

from drive_wakeup import advance_with_wakeup

sys.path.insert(0, r"D:\fly\doomfly")
from doom.engine import advance


TOL = 0.002
DT_VALUES = (0.1, 0.05)
MODEL = """
dv/dt = (-52*mV - v + external + g)/(20*ms) : volt (unless refractory)
dg/dt = -g/(5*ms) : volt (unless refractory)
external : volt
"""


@dataclass(frozen=True)
class Case:
    name: str
    split: str
    n: int
    # Integer milliseconds at drive boundaries and hold lengths.
    phases: tuple
    edges: tuple = ()
    active: tuple = ()
    initial_v: tuple = ()
    initial_g: tuple = ()
    seed: int | None = None

    def initial_state(self):
        v = np.full(self.n, -52, dtype=np.float32)
        g = np.zeros(self.n, dtype=np.float32)
        for i, value in self.initial_v:
            v[i] = value
        for i, value in self.initial_g:
            g[i] = value
        return v, g


def random_case(seed, split, name):
    rng = np.random.default_rng(seed)
    # Keep neuron 19 isolated so the second phase specifically tests drive-only entry.
    mask = rng.random((19, 19)) < 0.11
    pre, post = mask.nonzero()
    weights = rng.choice([-35, -20, 14, 29, 41], size=len(pre))
    edges = tuple((int(i), int(j), int(w)) for i, j, w in zip(pre, post, weights))
    return Case(name, split, 20,
                ((15, ((0, 24), (2, 30))), (20, ((19, 25),)), (15, ())),
                edges, (0, 2), seed=seed)


def test_cases():
    return [
        Case("rest", "calibration", 1, ((25, ()),)),
        Case("inactive_subthreshold", "calibration", 1, ((30, ((0, 3),)),)),
        Case("inactive_suprathreshold", "calibration", 1, ((45, ((0, 30),)),)),
        Case("late_drive", "calibration", 1, ((12, ()), (30, ((0, 30),)))),
        Case("initial_voltage", "calibration", 1, ((20, ()),), initial_v=((0, -48),)),
        Case("initial_synaptic_state", "calibration", 1, ((20, ()),), initial_g=((0, 8),)),
        Case("restart_after_idle", "validation", 1,
             ((6, ((0, 30),)), (80, ()), (8, ((0, 30),))), active=(0,)),
        Case("exc_event", "calibration", 2, ((18, ()),), ((0, 1, 40),), (0,), ((0, -44),)),
        Case("inh_event", "calibration", 2, ((18, ()),), ((0, 1, -40),), (0,), ((0, -44),)),
        # Probe an autapse and peer arrival during refractoriness, then a
        # separate driven source arriving after the target has recovered.
        Case("coincident_refractory", "validation", 4,
             ((2, ()), (2, ((2, 160),)), (12, ())),
             ((0, 0, 100), (0, 1, 40), (0, 3, 40), (2, 1, 30), (2, 3, -22)),
             (0, 1, 2), ((0, -44), (1, -44))),
        Case("simultaneous_ei", "validation", 4, ((12, ()),),
             ((0, 3, 40), (1, 3, -20)), (0, 1), ((0, -44), (1, -44))),
        random_case(41073, "validation", "mixed20"),
        *(random_case(s, "test", f"heldout20_{s}") for s in (41083, 41093, 41103)),
    ]


def source_queue(spikes, step, dt):
    """Pending source/due-step pairs inferred from independent spike timestamps."""
    delay = round(1.8 / dt)
    return tuple((fired + delay, int(i))
                 for fired in range(max(0, step - delay + 1), step + 1)
                 for i in np.flatnonzero(spikes[fired]))


def reference(case, dt):
    b2.start_scope()
    b2.prefs.codegen.target = "numpy"
    clock = b2.Clock(dt=dt * b2.ms)
    neurons = b2.NeuronGroup(case.n, MODEL, method="exact", clock=clock,
                            threshold="v > -45*mV", reset="v=-52*mV; g=0*mV",
                            refractory=2.2 * b2.ms)
    initial_v, initial_g = case.initial_state()
    neurons.v = initial_v * b2.mV
    neurons.g = initial_g * b2.mV
    components = [neurons]
    if case.edges:
        pre, post, weight = (np.asarray(column) for column in zip(*case.edges))
        synapses = b2.Synapses(neurons, neurons, "w : volt", on_pre="g += w",
                              delay=1.8 * b2.ms, clock=clock)
        synapses.connect(i=pre, j=post)
        synapses.w = weight * b2.mV
        components.append(synapses)
    spike = b2.SpikeMonitor(neurons)
    state = b2.StateMonitor(neurons, ["v", "g", "lastspike"], record=True, when="end")
    network = b2.Network(*components, spike, state)
    for duration, currents in case.phases:
        drive = np.zeros(case.n)
        for i, value in currents:
            drive[i] = value
        neurons.external = drive * b2.mV
        network.run(duration * b2.ms)
    spikes = np.zeros((len(state.t), case.n), dtype=np.int32)
    spikes[np.rint(np.asarray(spike.t / b2.ms) / dt).astype(int), np.asarray(spike.i)] = 1
    last = np.asarray(state.lastspike / b2.ms).T
    refractory = np.zeros_like(spikes)
    seen = np.isfinite(last)
    age = np.broadcast_to(np.arange(len(state.t))[:, None], spikes.shape)[seen]
    age = age - np.rint(last[seen] / dt).astype(int)
    refractory[seen] = np.maximum(0, round(2.2 / dt) - age)
    return {
        "v": np.asarray(state.v / b2.mV).T, "g": np.asarray(state.g / b2.mV).T,
        "spikes": spikes, "refractory": refractory,
        "flags": np.ones_like(spikes), "drive": drives(case, dt),
        "queue": [source_queue(spikes, step, dt) for step in range(len(spikes))],
    }


def drives(case, dt):
    rows = np.zeros((sum(round(ms / dt) for ms, _ in case.phases), case.n),
                    dtype=np.float32)
    start = 0
    for duration, phase in case.phases:
        end = start + round(duration / dt)
        for i, value in phase:
            rows[start:end, i] = value
        start = end
    return rows


def sparse_result(case, dt, wakeup, batched=False):
    edges = sorted(case.edges, key=lambda e: e[0])
    pre = np.asarray([i for i, _, _ in edges], dtype=np.int64)
    post = np.asarray([j for _, j, _ in edges], dtype=np.int32)
    weight = np.asarray([w for _, _, w in edges], dtype=np.float32)
    ptr = np.r_[0, np.cumsum(np.bincount(pre, minlength=case.n))].astype(np.int64)
    v, g = case.initial_state()
    refractory = np.zeros(case.n, dtype=np.int16)
    flags = np.zeros(case.n, dtype=np.uint8)
    active = np.zeros(case.n, dtype=np.int32)
    active[:len(case.active)] = case.active
    flags[list(case.active)] = 1
    size = np.array([len(case.active)], dtype=np.int32)
    delay = round(1.8 / dt)
    queue = np.zeros((delay + 1, case.n), dtype=np.int32)
    queue_count = np.zeros(len(queue), dtype=np.int32)
    counts = np.zeros(case.n, dtype=np.int32)
    curr = drives(case, dt)
    result = {key: [] for key in ("v", "g", "spikes", "refractory", "flags", "queue")}
    phase_sizes = [round(duration / dt) for duration, _ in case.phases]
    if not batched:
        phase_sizes = [1] * len(curr)
    kernel = advance
    if wakeup:
        def kernel(*args):
            return advance_with_wakeup(advance, *args)
    cursor = 0
    for steps in phase_sizes:
        counts.fill(0)
        cursor = kernel(ptr, post, weight, v, g, refractory, curr[cursor], queue,
                        queue_count, cursor, steps, dt, counts, active, flags, size)
        for key, value in (("v", v), ("g", g), ("spikes", counts),
                           ("refractory", refractory), ("flags", flags)):
            result[key].append(value.copy())
        pending = []
        for due in range(cursor, cursor + delay):
            slot = due % len(queue)
            pending.extend((due, int(i)) for i in queue[slot, :queue_count[slot]])
        result["queue"].append(tuple(sorted(pending)))
    return {key: values if key == "queue" else np.asarray(values)
            for key, values in result.items()} | {"drive": curr}


def compare(actual, expected):
    scores = {}
    first = None
    for key in ("v", "g", "spikes", "refractory", "queue"):
        a, b = actual[key], expected[key]
        if key in ("v", "g"):
            err = np.abs(a - b)
            delta = err > TOL
            scores[f"max_abs_{key}_mv"] = float(err.max())
            scores[f"max_relative_{key}"] = float((err / np.maximum(np.abs(b), 1e-6)).max())
        elif key == "queue":
            delta = np.array([x != y for x, y in zip(a, b)])
        else:
            delta = a != b
        if delta.any():
            index = tuple(int(x) for x in np.argwhere(delta)[0])
            if first is None or index[0] < first["tick"]:
                tick = index[0]
                cell = index[1] if len(index) > 1 else None
                first = {"tick": tick, "cell": cell, "field": key,
                         "actual": a[tick] if cell is None else float(a[tick, cell]),
                         "reference": b[tick] if cell is None else float(b[tick, cell])}
        scores[f"{key}_mismatches"] = int(delta.sum())
    return {"status": "FAIL" if first else "PASS", "first": first, **scores}


def batch_compare(batched, single, case, dt):
    sizes = [round(duration / dt) for duration, _ in case.phases]
    ends = np.cumsum(sizes) - 1
    spikes = np.stack([x.sum(axis=0) for x in np.split(single["spikes"], ends[:-1] + 1)])
    return bool(
        all(np.array_equal(batched[key], single[key][ends]) for key in ("v", "g", "refractory", "flags"))
        and np.array_equal(batched["spikes"], spikes)
        and batched["queue"] == [single["queue"][i] for i in ends]
    )


def write_rows(writer, case, dt, outputs):
    for mode, result in outputs.items():
        nsteps = len(result["spikes"])
        for step in range(nsteps):
            queue = ";".join(f"{due}:{cell}" for due, cell in result["queue"][step])
            for i in range(case.n):
                writer.writerow([case.name, case.split, case.seed, dt, mode, step,
                                 round(step * dt, 6), round((step + 1) * dt, 6), i,
                                 float(result["drive"][step, i]), float(result["v"][step, i]),
                                 float(result["g"][step, i]), int(result["spikes"][step, i]),
                                 int(result["refractory"][step, i]), int(result["flags"][step, i]), queue])


def convergence(results, pass_b):
    summary = {}
    for name in ("rest", "inactive_subthreshold", "initial_synaptic_state",
                 "exc_event", "inh_event", "inactive_suprathreshold"):
        summary[name] = {"by_backend": {}}
        for mode, coarse in results[(name, 0.1)].items():
            fine = results[(name, 0.05)][mode]
            if mode == "A":
                continue
            if name in ("rest", "inactive_subthreshold", "initial_synaptic_state"):
                error = max(float(np.abs(coarse[k] - fine[k][1::2]).max()) for k in ("v", "g"))
                metrics = {"max_shared_time_error_mv": error, "status": "PASS" if error <= TOL else "FAIL"}
            elif name.endswith("event"):
                clocks = [(np.flatnonzero(r["spikes"][:, 0]), np.flatnonzero(r["g"][:, 1]))
                          for r in (coarse, fine)]
                if any(len(s) != 1 or len(g) == 0 for s, g in clocks):
                    metrics = {"status": "FAIL", "reason": "missing or repeated source/arrival"}
                else:
                    s0, g0 = clocks[0][0][0], clocks[0][1][0]
                    s1, g1 = clocks[1][0][0], clocks[1][1][0]
                    error = max(abs(s0 * .1 - s1 * .05), abs(g0 * .1 - g1 * .05))
                    metrics = {"max_event_clock_difference_ms": error,
                               "status": "PASS" if error <= .10000001 else "FAIL"}
            else:
                s0 = np.flatnonzero(coarse["spikes"][:, 0])[:5] * .1
                s1 = np.flatnonzero(fine["spikes"][:, 0])[:5] * .05
                if len(s0) != 5 or len(s1) != 5:
                    metrics = {"status": "FAIL", "reason": "fewer than five spikes"}
                else:
                    error = float(np.abs(s0 - s1).max())
                    metrics = {"max_first_five_spike_shift_ms": error,
                               "status": "PASS" if error <= .50000001 else "FAIL"}
            summary[name]["by_backend"][mode] = metrics
        summary[name]["status"] = ("PASS" if pass_b and all(
            m["status"] == "PASS" for m in summary[name]["by_backend"].values()) else "FAIL")
    return summary


def run(output, check_limits):
    start = time.perf_counter()
    cases = test_cases()
    summary = {"tolerance_mv": TOL, "results": [], "tests_skipped": []}
    validation = {}
    pass_b = True
    with (output / "solver_trace.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split", "seed", "dt_ms", "mode", "tick", "event_time_ms",
                         "sample_end_ms", "cell", "drive_equiv_mv", "v_mv", "g_mv",
                         "spike", "refractory_ticks", "active_flag", "pending_due_tick_source"])
        for case in cases:
            if case.split == "test" and not pass_b:
                summary["tests_skipped"].append(case.name)
                continue
            for dt in DT_VALUES:
                check_limits()
                c = reference(case, dt)
                a = sparse_result(case, dt, False)
                b = sparse_result(case, dt, True)
                outputs = {"A": a, "B": b, "C": c}
                entry = {"case": case.name, "n": case.n, "split": case.split, "seed": case.seed,
                         "dt_ms": dt, "A": compare(a, c), "B": compare(b, c),
                         "A_batch_matches_ticks": batch_compare(
                             sparse_result(case, dt, False, batched=True), a, case, dt),
                         "B_batch_matches_ticks": batch_compare(
                             sparse_result(case, dt, True, batched=True), b, case, dt),
                         "spikes_per_mode": {k: int(x["spikes"].sum()) for k, x in outputs.items()},
                         "final_active_per_mode": {k: int(x["flags"][-1].sum()) for k, x in outputs.items()}}
                if case.name == "mixed20":
                    repeat = {"A": sparse_result(case, dt, False), "B": sparse_result(case, dt, True),
                              "C": reference(case, dt)}
                    entry["repeat_exact"] = {mode: all(
                        values[key] == repeat[mode][key] if key == "queue" else
                        np.array_equal(values[key], repeat[mode][key])
                        for key in values) for mode, values in outputs.items()}
                pass_b &= bool(entry["B"]["status"] == "PASS" and entry["B_batch_matches_ticks"]
                               and all(entry.get("repeat_exact", {}).values()))
                if case.split != "test":
                    validation[(case.name, dt)] = outputs
                summary["results"].append(entry)
                write_rows(writer, case, dt, outputs)
                f.flush()
                print(case.name, dt, entry["A"]["status"], entry["B"]["status"],
                      entry["spikes_per_mode"], flush=True)
            if case.name == "mixed20":
                summary["dt_convergence"] = convergence(validation, pass_b)
                pass_b &= all(item["status"] == "PASS" for item in summary["dt_convergence"].values())
        check_limits()
    summary["status_A"] = "FAIL" if any(x["A"]["status"] == "FAIL" for x in summary["results"]) else "PASS"
    summary["status_B"] = "PASS" if pass_b else "FAIL"
    summary["wall_seconds"] = time.perf_counter() - start
    with (output / "solver_summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return 0
