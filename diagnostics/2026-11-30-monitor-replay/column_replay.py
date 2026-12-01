"""Capture full-graph deliveries and replay selected column targets with fixed background."""
import csv
import itertools
import json
import math

import numpy as np
from numba import njit

from prepare_copies import CONFIG, GRAPH, load_arm, write_json
from factorial import black, digest, grating, gray
from continuation_inputs import load_static

brain_module = load_arm("D", "brain")
retina_class = load_arm("D", "retina").Retina
production_advance = brain_module.advance
DT = CONFIG["dt_ms"]
FRAME_STEPS = round(CONFIG["frame_ms"] / DT)
DELAY = round(1.8 / DT)
REFRACTORY = round(2.2 / DT)
TOTAL = CONFIG["measurement_frames"] * FRAME_STEPS
FREQ = 2.5
TOL = CONFIG["oracle_atol_mv"]


@njit(cache=True)
def record_advance(ptr, post, weight, v, g, ref, drive, queue, queue_count,
                   cursor, steps, dt, counts, active, flags, size, offset,
                   target_idx, target_slot, l1_slot, arrival_l1, backgrounds, states, integers):
    delay = round(1.8 / dt)
    duration = round(2.2 / dt)
    for row in range(offset, offset + steps):
        slot = cursor % len(queue)
        for q in range(queue_count[slot]):
            src = queue[slot, q]
            channel = l1_slot[src]
            if channel >= 0:
                arrival_l1[row, channel] = 1
                continue  # handled exactly once later via immutable L1-target edge matrix
            for e in range(ptr[src], ptr[src + 1]):
                target = target_slot[post[e]]
                if target < 0:
                    continue
                w = weight[e]
                if w >= 0:
                    backgrounds[row, target, 0] += w
                else:
                    backgrounds[row, target, 1] -= w
        cursor = production_advance(ptr, post, weight, v, g, ref, drive, queue, queue_count,
                                   cursor, 1, dt, counts, active, flags, size)
        for i, cell in enumerate(target_idx):
            states[row, i, 0] = v[cell]
            states[row, i, 1] = g[cell]
            states[row, i, 2] = drive[cell]
            integers[row, i, 0] = ref[cell]
            integers[row, i, 1] = ref[cell] == duration
            integers[row, i, 2] = flags[cell]
    return cursor


@njit(cache=True)
def integrate_offered(background, path_e, path_i, drive, v0, g0, ref0, dt):
    """Independent all-target ODE solution with offered deliveries and reset."""
    nt, n = drive.shape
    state = np.empty((nt, n, 4), np.float32)
    discrete = np.empty((nt, n, 2), np.int16)
    v = v0.copy()
    g = g0.copy()
    ref = ref0.copy()
    av, ag = math.exp(-dt / 20), math.exp(-dt / 5)
    for k in range(nt):
        for i in range(n):
            if ref[i] > 0:
                ref[i] -= 1
            fired = False
            e, inh = 0.0, 0.0
            if ref[i] == 0:
                # Closed-form solution of the two first-order equations.
                steady = -52.0 + drive[k, i]
                v[i] = steady + (v[i] - steady) * av + g[i] * (av - ag) / 3.0
                g[i] = g[i] * ag
                fired = v[i] > -45
                e = background[k, i, 0] + path_e[k, i]
                inh = background[k, i, 1] + path_i[k, i]
                g[i] = g[i] + e - inh
            if fired:
                v[i], g[i], ref[i] = -52.0, 0.0, round(2.2 / dt)
            state[k, i, 0], state[k, i, 1] = v[i], g[i]
            state[k, i, 2], state[k, i, 3] = e, inh
            discrete[k, i, 0], discrete[k, i, 1] = ref[i], fired
    return state, discrete


def npz(path, **data):
    with path.open("xb") as f:
        np.savez_compressed(f, **data)


def positive_fixture(out):
    targets = np.array([2, 3], dtype=np.int32)
    slots = np.array([-1, -1, 0, 1], dtype=np.int32)
    l1_slot = np.array([0, -1, -1, -1], dtype=np.int32)
    ptr = np.array([0, 1, 2, 2, 2], dtype=np.int64)
    post = np.array([2, 3], dtype=np.int32)
    weights = np.array([-5, 3], dtype=np.float32)
    v = np.array([-44, -44, -52, -52], dtype=np.float32)
    g = np.zeros(4, dtype=np.float32)
    ref = np.zeros(4, dtype=np.int16)
    drive = g.copy()
    queue = np.zeros((DELAY + 1, 4), dtype=np.int32)
    queue_count = np.zeros(DELAY + 1, dtype=np.int32)
    counts = np.zeros(4, dtype=np.int32)
    active = np.arange(4, dtype=np.int32)
    flags = np.ones(4, dtype=np.uint8)
    size = np.array([4], dtype=np.int32)
    steps = 300
    l1 = np.zeros((steps, 1), dtype=np.uint8)
    bg = np.zeros((steps, 2, 2), dtype=np.float64)
    state = np.empty((steps, 2, 3), dtype=np.float32)
    discrete = np.empty((steps, 2, 3), dtype=np.int16)
    record_advance(ptr, post, weights, v, g, ref, drive, queue, queue_count, 0, steps, DT, counts,
                   active, flags, size, 0, targets, slots, l1_slot, l1, bg, state, discrete)
    ref_t = np.maximum(0, np.arange(len(l1)) - DELAY) * DT
    exact = -52 + (np.exp(-ref_t / 20) - np.exp(-ref_t / 5))[:, None] * np.array([-5, 3]) / 3
    path_i = np.c_[l1[:, 0] * 5., np.zeros(steps)]
    replay, re_discrete = integrate_offered(bg, np.zeros((steps, 2)), path_i, state[:, :, 2],
                           np.full(2, -52, "f4"), np.zeros(2, "f4"), np.zeros(2, "i2"), DT)
    trace_mae = float(np.abs(state[:, :, 0] - exact).max())
    replay_mae = float(np.abs(replay[:, :, 0] - exact).max())
    times = np.flatnonzero(l1[:, 0]).tolist()
    bg_times = np.flatnonzero(bg[:, 1, 0]).tolist()
    ok = (times == bg_times == [DELAY] and bg[DELAY, 1, 0] == 3 and trace_mae <= TOL and replay_mae <= TOL
          and np.array_equal(re_discrete, discrete[:, :, :2]))
    npz(out / "instrument_E.npz", l1=l1, background=bg, production_state=state,
        production_discrete=discrete, replay_state=replay, analytic_v=exact)
    return {"status": "PASS" if ok else "FAILED", "l1_ticks": times, "background_e_ticks": bg_times,
            "production_max_abs_mv": trace_mae, "replay_max_abs_mv": replay_mae}


def plan_edges(brain, mapping):
    columns, targets, meta = [], [], []
    for block in mapping["blocks"]:
        cols = block["columns"]
        for c, row in enumerate(cols):
            col_id = len(columns)
            pair_id = 2 * block["block"] + c // 2
            columns.append(row | {"col_id": col_id, "pair": pair_id, "split": block["split"],
                                  "block": block["block"]})
            for type_ in ("mi1", "tm3"):
                i = row[type_]
                targets.append(i)
                meta.append({"pair": pair_id, "block": block["block"], "split": block["split"],
                             "eye": row["eye"], "column": col_id, "target_type": type_,
                             "target_index": i, "cell_id": row[f"{type_}_body_id"]})
    target_idx = np.array(targets, dtype=np.int32)
    if len(np.unique(target_idx)) != len(targets):
        raise ValueError("duplicate targets across columns")
    target_slot = np.full(brain.n, -1, dtype=np.int32)
    target_slot[target_idx] = np.arange(len(targets))
    edges = {}
    for source in map(int, mapping["l1_source_groups"]):
        sl = slice(brain.ptr[source], brain.ptr[source + 1])
        dst = target_slot[brain.post[sl]]
        hits = dst >= 0
        if hits.any():
            edges[source] = list(zip(dst[hits], brain.weight[sl][hits]))
    l1_idx = np.array(sorted(edges), dtype=np.int32)
    l1_slot = np.full(brain.n, -1, dtype=np.int32)
    l1_slot[l1_idx] = np.arange(len(l1_idx))
    w = np.zeros((len(l1_idx), len(targets)), dtype=np.float64)
    n = np.zeros_like(w, dtype=np.int32)
    for source, values in edges.items():
        for dst, weight in values:
            w[l1_slot[source], dst] += weight
            n[l1_slot[source], dst] += 1
    if not np.all(n <= 1):
        raise ValueError("duplicated edges in selected path; replay requires one event per source-target edge")
    if not all(l1_slot[c["l1"]] >= 0 for c in columns):
        raise ValueError("selected L1 missing from actual selected edges")
    return columns, meta, target_idx, target_slot, l1_idx, l1_slot, w, n


def shuffle_offsets(columns, l1_indices, groups):
    rng = np.random.default_rng(CONFIG["shuffle_seed"])
    keys = sorted({tuple(groups[str(i)]) for i in l1_indices}, key=repr)
    shift = {group: int(rng.integers(0, 4)) for group in keys}
    for (block, eye), rows in itertools.groupby(
            sorted(columns, key=lambda c: (c["block"], c["eye"], c["hex"])),
            key=lambda c: (c["block"], c["eye"])):
        a, b = (tuple(groups[str(c["l1"])]) for c in rows)
        if a == b:
            raise ValueError("neighbor columns share the same L1 phase key")
        shift[b] = (shift[a] + int(rng.integers(1, 4))) % 4
    return np.array([shift[tuple(groups[str(i)])] * FRAME_STEPS for i in l1_indices], dtype=np.int32)


def restore(brain, state):
    for k, value in state.items():
        setattr(brain, k, value.copy() if isinstance(value, np.ndarray) else value)


def capture(brain, retina, snapshot, warm_adapt, frames, target_idx, target_slot, l1_idx,
            l1_slot, w, n, columns, check, partial):
    restore(brain, snapshot)
    retina.adapt[:] = warm_adapt
    retina.last_node.fill(0)
    initial_v, initial_g, initial_ref = (a[target_idx].copy() for a in (brain.v, brain.g, brain.refractory))
    bg = np.zeros((TOTAL, len(target_idx), 2), dtype=np.float64)
    l1 = np.zeros((TOTAL, len(l1_idx)), dtype=np.uint8)
    state = np.empty((TOTAL, len(target_idx), 3), dtype=np.float32)
    discrete = np.empty((TOTAL, len(target_idx), 3), dtype=np.int16)
    optical, true_r1 = [], []
    offset = 0

    def trace(*args):
        return record_advance(*args, offset, target_idx, target_slot, l1_slot, l1, bg, state, discrete)

    brain_module.advance = trace
    try:
        for frame in frames:
            check()
            signal = retina.step(frame)
            count, _ = brain.step(signal, CONFIG["frame_ms"],
                                  retina_gain_vec=CONFIG["retina_gain"] * retina.rgain)
            optical.append([float(np.average(signal[[p["slot"] for p in c["retina"]]],
                       weights=[p["contact_count"] for p in c["retina"]])) for c in columns])
            true_r1.append([int(count[[p["index"] for p in c["retina"]]].sum()) for c in columns])
            offset += FRAME_STEPS
    except BaseException:
        if offset:
            npz(partial, background=bg[:offset], l1=l1[:offset], state=state[:offset],
                discrete=discrete[:offset], optical=np.array(optical), r1_spikes=np.array(true_r1),
                initial_v=initial_v, initial_g=initial_g, initial_ref=initial_ref)
        raise
    finally:
        brain_module.advance = production_advance
    if offset != TOTAL or not np.isfinite(state).all():
        raise ValueError("invalid capture length or nonfinite state")
    return dict(background=bg, l1=l1, state=state, discrete=discrete, optical=np.array(optical),
                r1_spikes=np.array(true_r1), initial_v=initial_v, initial_g=initial_g, initial_ref=initial_ref)


def run_replay(data, event_array, w, n):
    orig = data["l1"].sum(axis=0, dtype=np.int64)
    current = event_array.sum(axis=0, dtype=np.int64)
    if not np.array_equal(orig, current):
        raise ValueError("L1 offered arrival counts did not survive time transform")
    source = event_array.astype(np.float64)
    path_e, path_i = source @ np.maximum(w, 0), source @ np.maximum(-w, 0)
    states, discrete = integrate_offered(data["background"], path_e, path_i, data["state"][:, :, 2],
                                         data["initial_v"], data["initial_g"], data["initial_ref"], DT)
    if not np.isfinite(states).all():
        raise ValueError("replay produced a non-finite state")
    return states, discrete, path_e, path_i, (current @ n).astype(int)


def compare_trace(capture_data, replay_result):
    v, ref = replay_result[:2]
    errs = np.abs(capture_data["state"][:, :, :2] - v[:, :, :2])
    equiv_ref = bool(np.array_equal(capture_data["discrete"][:, :, :2], ref))
    return {"max_abs_v_mv": float(errs[:, :, 0].max()), "max_abs_g_mv": float(errs[:, :, 1].max()),
            "discrete_equal": equiv_ref, "pass": bool(errs.max() <= TOL and equiv_ref)}


def harmonic(values):
    x = np.asarray(values)
    phase = np.exp(-2j * np.pi * FREQ * (np.arange(len(x)) + .5) * DT / 1000)
    return 2 * (phase @ x) / len(x)


def fit_polarity(metrics, meta):
    calibrated = {}
    for typ in ("mi1", "tm3"):
        where = np.array([i for i, target in enumerate(meta) if target["split"] == "calibration"
                          and target["target_type"] == typ])
        candidates = []
        for lag, sign in itertools.product(CONFIG["replay_alignment_lags_ms"], (1, -1)):
            rotation = sign * np.exp(2j * np.pi * FREQ * lag / 1000)
            score = float(np.mean([np.real((m["A"][where] * np.conj(local[where])) * rotation).mean()
                           for m, local in metrics]))
            candidates.append((score, -lag, sign))
        value, neg_lag, sign = max(candidates)
        calibrated[typ] = {"lag_ms": -neg_lag, "sign": sign, "training_alignment_mv": value}
    return calibrated


def fill_results(out, meta, columns, metrics_data, captures_static, static_result, calibration, l1_slot, offsets):
    fields = ["condition", "stimulus", *meta[0], "local_input_harmonic", "local_phase_deg",
              "v_harmonic_mv", "v_projection_mv", "v_PHASE_deg", "phase_residual_deg",
              "neighbor_phase_error_deg", "v_mean_mv", "v_peak_to_peak_mv", "g_mean_mv",
              "spikes", "first_spike_ms", "l1_events", "first_l1_arrival_ms", "l1_source_harmonic_hz",
              "l1_source_phase_deg", "first_any_offered_arrival_ms", "first_v_deviation_0p05_ms",
              "first_v_deviation_polarity", "l1_offered_e_mv_eq", "l1_offered_i_mv_eq",
              "accepted_e_mv_eq", "accepted_i_mv_eq", "r1_spikes",
              "calibrated_lag_ms", "calibrated_polarity"]
    by_pair = {}
    with (out / "replay_results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, capture_data, results in metrics_data:
            local = harmonic(np.repeat(capture_data["optical"], FRAME_STEPS, axis=0))
            if np.any(np.abs(local) <= 1e-8):
                raise ValueError("column optical template has no meaningful harmonic")
            local = local / np.abs(local)
            modes = results | {"D": static_result}
            for mode, (states, discrete, path_e, path_i, event_count) in modes.items():
                source_data = captures_static if mode == "D" else capture_data
                v = states[:, :, 0]
                wave = harmonic(v)
                optical = harmonic(np.repeat(capture_data["optical"], FRAME_STEPS, axis=0))
                for j, m in enumerate(meta):
                    col = m["column"]
                    peer_col = next(c["col_id"] for c in columns if c["eye"] == m["eye"]
                                    and c["block"] == m["block"] and c["col_id"] != col)
                    peer = next(i for i, t in enumerate(meta) if t["column"] == peer_col
                                and t["target_type"] == m["target_type"])
                    ca = calibration[m["target_type"]]
                    rotate = ca["sign"] * np.exp(2j * np.pi * FREQ * ca["lag_ms"] / 1000)
                    resid = wave[j] * np.conj(local[col]) * rotate
                    neighbor = wave[j] * np.conj(wave[peer]) * np.conj(local[col]) * local[peer]
                    fired = np.flatnonzero(discrete[:, j, 1])
                    delivered = np.flatnonzero(path_e[:, j] + path_i[:, j])
                    any_arrival = np.flatnonzero(path_e[:, j] + path_i[:, j]
                                                 + source_data["background"][:, j, :].sum(axis=1))
                    if mode != "D":
                        dev = v[:, j] - static_result[0][:, j, 0]
                        hit = np.flatnonzero(np.abs(dev) >= .05)
                    else:
                        dev, hit = np.zeros(TOTAL), np.empty(0, dtype=int)
                    local_l1 = int(l1_slot[columns[col]["l1"]])
                    seq = source_data["l1"][:, local_l1]
                    if mode == "B":
                        seq = seq[::-1]
                    elif mode == "C":
                        seq = np.roll(seq, offsets[local_l1])
                    source_harmonic = harmonic(seq) * 1000 / DT
                    projection = float(resid.real)
                    writer.writerow({"condition": mode, "stimulus": label, **m,
                        "local_input_harmonic": abs(optical[col]), "local_phase_deg": np.angle(local[col], deg=True),
                        "v_harmonic_mv": abs(wave[j]), "v_projection_mv": projection,
                        "v_PHASE_deg": np.angle(wave[j], deg=True), "phase_residual_deg": np.angle(resid, deg=True),
                        "neighbor_phase_error_deg": abs(np.angle(neighbor, deg=True)), "v_mean_mv": v[:, j].mean(),
                        "v_peak_to_peak_mv": np.ptp(v[:, j]), "g_mean_mv": states[:, j, 1].mean(),
                        "spikes": len(fired), "first_spike_ms": fired[0] * DT if len(fired) else "",
                        "l1_events": event_count[j], "first_l1_arrival_ms": delivered[0] * DT if len(delivered) else "",
                        "l1_source_harmonic_hz": abs(source_harmonic),
                        "l1_source_phase_deg": np.angle(source_harmonic, deg=True),
                        "first_any_offered_arrival_ms": any_arrival[0] * DT if len(any_arrival) else "",
                        "first_v_deviation_0p05_ms": hit[0] * DT if len(hit) else "",
                        "first_v_deviation_polarity": int(np.sign(dev[hit[0]])) if len(hit) else "",
                        "l1_offered_e_mv_eq": path_e[:, j].sum(), "l1_offered_i_mv_eq": path_i[:, j].sum(),
                        "accepted_e_mv_eq": states[:, j, 2].sum(), "accepted_i_mv_eq": states[:, j, 3].sum(),
                        "r1_spikes": source_data["r1_spikes"][:, col].sum(),
                        "calibrated_lag_ms": ca["lag_ms"], "calibrated_polarity": ca["sign"]})
                    by_pair.setdefault((m["split"], m["pair"], m["target_type"], mode), []).append(projection)
    paired = []
    for split, pair, typ in sorted({k[:3] for k in by_pair}):
        score = {mode: float(np.mean(by_pair[split, pair, typ, mode])) for mode in ("A", "B", "C", "D")}
        vote = score["A"] - score["C"] >= CONFIG["replay_minimum_increment_mv"] and (
            score["A"] > score["B"] and score["A"] > score["D"])
        paired.append({"split": split, "pair": pair, "type": typ, "scores_mv": score,
                       "A_minus_C_mv": score["A"] - score["C"], "passes_exploratory_threshold": vote})
    return paired


def run(out, check):
    prerequisites = {}
    for phase, file in (("oracle", "oracle_regression.json"), ("factorial", "factorial_summary.json"),
                        ("mapping", "column_mapping.json")):
        path = out / file
        prerequisites[phase] = json.loads(path.read_text(encoding="utf-8"))["status"] if path.exists() else "UNVERIFIED"
    if not all(s == "PASS" for s in prerequisites.values()):
        write_json(out / "replay_summary.json", {"status": "UNVERIFIED", "prerequisites": prerequisites})
        return 3
    mapping = json.loads((out / "column_mapping.json").read_text(encoding="utf-8"))
    if sum(len(b["columns"]) // 2 for b in mapping["blocks"] if b["split"] == "heldout") < 4:
        write_json(out / "replay_summary.json", {"status": "UNVERIFIED", "reason": "fewer than four heldout pairs"})
        return 3
    raw = out / "replay_raw"
    raw.mkdir(exist_ok=False)
    instrument = positive_fixture(raw)
    check()
    if instrument["status"] != "PASS":
        write_json(out / "replay_summary.json", {"status": "FAILED", "positive_control": instrument})
        return 3
    brain = brain_module.StimBrain(GRAPH)
    retina = retina_class(brain.uv, mode="lattice", viewport="upstream")
    columns, meta, targets, tslot, l1, lslot, weights, edges = plan_edges(brain, mapping)
    offsets = shuffle_offsets(columns, l1, mapping["l1_source_groups"])
    for _ in range(CONFIG["warm_black_frames"]):
        check()
        brain.step(retina.step(black()), CONFIG["frame_ms"],
                   retina_gain_vec=CONFIG["retina_gain"] * retina.rgain)
    keys = ("v", "g", "drive", "refractory", "queue", "queue_count", "counts", "luminance",
            "active", "active_flag", "nactive", "stim", "cursor", "total_spikes", "sim_ms")
    snapshot = {k: (getattr(brain, k).copy() if isinstance(getattr(brain, k), np.ndarray)
                    else getattr(brain, k)) for k in keys}
    adapt = retina.adapt.copy()
    npz(raw / "input_layout.npz", target_graph_indices=targets, l1_graph_indices=l1, weights_mv=weights,
        edge_multiplicity=edges, shuffle_ticks=offsets)
    write_json(raw / "columns.json", {"columns": columns, "targets": meta})
    cert = {"positive_control": instrument, "prerequisites": prerequisites, "natural_comparisons": {},
            "stimuli": {}, "n_l1_sources": len(l1), "n_targets": len(targets),
            "warm_state_sha256": digest(*snapshot.values(), adapt),
            "shuffle_hash": digest(offsets), "seed": CONFIG["shuffle_seed"]}
    fixed_gray = 170
    inputs = {"static_gray": [gray(fixed_gray)] * CONFIG["measurement_frames"]}
    for s, label in ((1, "right"), (-1, "left")):
        for start in (0, 8):
            inputs[f"{label}_{start}"] = grating(s, origin=start, step_px=16)
    records, cal_data = [], []
    trace_closed = True
    static_data = static_result = None
    for label, frames in inputs.items():
        hashes = [digest(frame) for frame in frames]
        if label == "static_gray":
            data, source = load_static(cert, hashes, raw / "input_layout.npz")
            cert["reused_static_capture"] = source
        else:
            data = capture(brain, retina, snapshot, adapt, frames, targets, tslot, l1, lslot,
                           weights, edges, columns, check, raw / f"{label}_partial.npz")
        cert["stimuli"][label] = {"frame_sha256": hashes, "background_sha256": digest(data["background"])}
        npz(raw / f"{label}_capture.npz", **data)
        a = run_replay(data, data["l1"], weights, edges)
        parity = compare_trace(data, a)
        cert["natural_comparisons"][label] = parity
        cert["stimuli"][label]["l1_targets_with_offered_events"] = int(np.count_nonzero(a[-1]))
        print(label, parity, "L1 arrival count", int(data["l1"].sum()), flush=True)
        if not parity["pass"]:
            trace_closed = False
            break
        if label == "static_gray":
            static_data, static_result = data, a
            modes = {"D": a}
        else:
            b = run_replay(data, data["l1"][::-1], weights, edges)
            shuffled = np.column_stack([np.roll(data["l1"][:, j], int(shift))
                                         for j, shift in enumerate(offsets)])
            c = run_replay(data, shuffled, weights, edges)
            if not np.array_equal(a[-1], b[-1]) or not np.array_equal(a[-1], c[-1]):
                raise ValueError("path edge event count invariant failed")
            for i in (2, 3):
                if not (np.allclose(a[i].sum(axis=0), b[i].sum(axis=0), rtol=0, atol=1e-8)
                        and np.allclose(a[i].sum(axis=0), c[i].sum(axis=0), rtol=0, atol=1e-8)):
                    raise ValueError("path weight/sign invariant failed")
            modes = {"A": a, "B": b, "C": c}
            cert["stimuli"][label]["a_b_c_l1_offer_invariant"] = True
            records.append((label, data, modes))
            local_all = harmonic(np.repeat(data["optical"], FRAME_STEPS, axis=0))
            use = local_all[[m["column"] for m in meta]]
            if not np.all(np.abs(use) > 1e-8):
                raise ValueError("invalid local phase denominator")
            cal_data.append(({k: harmonic(x[0][:, :, 0]) for k, x in modes.items()}, use / np.abs(use)))
        for mode, (states, discrete, pe, pi, n) in modes.items():
            npz(raw / f"{label}_{mode}_replay.npz", state=states, discrete=discrete,
                path_offered_e=pe, path_offered_i=pi, offered_target_edge_events=n)
        check()
    if not trace_closed:
        write_json(out / "replay_summary.json", cert | {"status": "FAILED",
                   "reason": "natural trace diverges from independent replay"})
        return 3
    # Coverage gates on motion input only. Static silence is a valid control.
    coverage = {direction: np.logical_or.reduce([r[2]["A"][-1] > 0 for r in records
                                                  if r[0].startswith(direction)])
                for direction in ("left", "right")}
    both = coverage["left"] & coverage["right"]
    eligible = {typ: [pair for pair in sorted({m["pair"] for m in meta if m["split"] == "heldout"})
                       if all(both[j] for j, m in enumerate(meta)
                              if m["target_type"] == typ and m["pair"] == pair)]
                for typ in ("mi1", "tm3")}
    cert["eligible_motion_holdout_pairs"] = eligible
    if any(len(pairs) < 4 for pairs in eligible.values()):
        write_json(out / "replay_summary.json", cert | {"status": "UNVERIFIED",
                   "reason": "fewer than four motion-delivery-qualified heldout pairs for a target type"})
        return 3
    calibration = fit_polarity(cal_data, meta)
    paired = fill_results(out, meta, columns, records, static_data, static_result, calibration, lslot, offsets)
    write_json(out / "replay_summary.json", cert | {"status": "PASS", "calibration": calibration,
                                                   "pairs": paired, "static_gray": fixed_gray})
    return 0




