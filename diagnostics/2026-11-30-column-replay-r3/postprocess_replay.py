"""离线后处理：从已捕获的原始 npz 生成描述性结果表与轨迹表（不改动任何 npz）。"""
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
RAW = RUN / "replay_raw"
FRAME_STEPS = 800
DT = 0.1
FREQ = 2.5
BIN_STEPS = 100  # 10 ms
COMBOS = [("static_gray", "D"), ("right_0", "A"), ("right_0", "B"), ("right_0", "C"),
          ("right_8", "A"), ("right_8", "B"), ("right_8", "C"),
          ("left_0", "A"), ("left_0", "B"), ("left_0", "C"),
          ("left_8", "A"), ("left_8", "B"), ("left_8", "C")]


def harmonic(values):
    x = np.asarray(values, dtype=np.float64)
    phase = np.exp(-2j * np.pi * FREQ * (np.arange(len(x)) + .5) * DT / 1000)
    return 2 * (phase @ x) / len(x)


def load_capture(label):
    with np.load(RAW / f"{label}_capture.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_replay(label, mode):
    with np.load(RAW / f"{label}_{mode}_replay.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def main():
    meta = json.loads((RAW / "columns.json").read_text(encoding="utf-8"))
    columns, targets = meta["columns"], meta["targets"]
    captures = {label: load_capture(label) for label, _ in COMBOS if True}
    fields = ["analysis_status", "condition", "stimulus", "pair", "block", "split", "eye", "column",
              "target_type", "target_index", "cell_id", "local_input_harmonic", "local_phase_deg",
              "v_harmonic_mv", "v_phase_deg", "phase_offset_deg", "peer_v_phase_diff_deg",
              "v_mean_mv", "v_min_mv", "v_max_mv", "v_peak_to_peak_mv", "g_mean",
              "spikes", "first_spike_ms", "l1_events", "first_l1_arrival_ms",
              "l1_offered_e_mv_eq", "l1_offered_i_mv_eq", "drive_integral_mv_eq", "r1_spikes",
              "notes"]
    rows = []
    trace_rows = []
    for label, mode in COMBOS:
        cap = captures[label]
        rep = load_replay(label, mode)
        states = rep["state"]
        discrete = rep["discrete"]
        path_e, path_i = rep["path_offered_e"], rep["path_offered_i"]
        local = harmonic(np.repeat(cap["optical"], FRAME_STEPS, axis=0))
        if np.any(np.abs(local) <= 1e-8):
            raise ValueError(f"{label} 存在无效局部相位")
        local_phase = np.angle(local * 0 + local, deg=True) if False else np.angle(local, deg=True)
        wave = harmonic(states[:, :, 0])
        for j, m in enumerate(targets):
            v = states[:, j, 0]
            fired = np.flatnonzero(discrete[:, j, 1])
            arrival = np.flatnonzero(path_e[:, j] + path_i[:, j])
            col = m["column"]
            offset = np.angle(wave[j], deg=True) - local_phase[col]
            offset = (offset + 180) % 360 - 180
            peer_col = next(c["col_id"] for c in columns
                            if c["eye"] == m["eye"] and c["block"] == m["block"] and c["col_id"] != col)
            peer = next(i for i, t in enumerate(targets) if t["column"] == peer_col
                        and t["target_type"] == m["target_type"])
            peer_diff = np.angle(wave[j] * np.conj(wave[peer]), deg=True)
            rows.append({
                "analysis_status": "DESCRIPTIVE_ONLY_COVERAGE_GATE_NOT_MET",
                "condition": mode, "stimulus": label, **{k: m[k] for k in
                    ("pair", "block", "split", "eye", "column", "target_type", "target_index", "cell_id")},
                "local_input_harmonic": f"{abs(local[col]):.6f}",
                "local_phase_deg": f"{local_phase[col]:.6f}",
                "v_harmonic_mv": f"{abs(wave[j]):.6f}",
                "v_phase_deg": f"{np.angle(wave[j], deg=True):.6f}",
                "phase_offset_deg": f"{offset:.6f}",
                "peer_v_phase_diff_deg": f"{peer_diff:.6f}",
                "v_mean_mv": f"{v.mean():.6f}", "v_min_mv": f"{v.min():.6f}",
                "v_max_mv": f"{v.max():.6f}", "v_peak_to_peak_mv": f"{np.ptp(v):.6f}",
                "g_mean": f"{states[:, j, 1].mean():.6f}",
                "spikes": len(fired),
                "first_spike_ms": f"{fired[0] * DT:.3f}" if len(fired) else "",
                "l1_events": int(rep["offered_target_edge_events"][j]),
                "first_l1_arrival_ms": f"{arrival[0] * DT:.3f}" if len(arrival) else "",
                "l1_offered_e_mv_eq": f"{path_e[:, j].sum():.6f}",
                "l1_offered_i_mv_eq": f"{path_i[:, j].sum():.6f}",
                "drive_integral_mv_eq": f"{states[:, j, 2].sum():.6f}",
                "r1_spikes": int(cap["r1_spikes"][:, col].sum()),
                "notes": "预处理未运行 A/C 判定；本行为描述性记录",
            })
        # 每 10 ms 分箱的类型级轨迹
        for typ in ("mi1", "tm3"):
            idx = [j for j, m in enumerate(targets) if m["target_type"] == typ]
            v = states[:, idx, 0]
            g = states[:, idx, 1]
            arrivals = (path_e[:, idx] + path_i[:, idx]) > 0
            for start in range(0, states.shape[0], BIN_STEPS):
                sl = slice(start, start + BIN_STEPS)
                trace_rows.append({
                    "condition": mode, "stimulus": label, "target_type": typ,
                    "bin_start_ms": f"{start * DT:.1f}", "bin_end_ms": f"{(start + BIN_STEPS) * DT:.1f}",
                    "n_targets": len(idx),
                    "v_mean_mv": f"{v[sl].mean():.6f}", "v_min_mv": f"{v[sl].min():.6f}",
                    "v_max_mv": f"{v[sl].max():.6f}",
                    "g_mean": f"{g[sl].mean():.6f}",
                    "any_arrival_targets": int(arrivals[sl].any(axis=0).sum()),
                    "arrival_events": int(arrivals[sl].sum()),
                })
    with (RUN / "replay_results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    trace_fields = ["condition", "stimulus", "target_type", "bin_start_ms", "bin_end_ms", "n_targets",
                    "v_mean_mv", "v_min_mv", "v_max_mv", "g_mean", "any_arrival_targets", "arrival_events"]
    with (RUN / "replay_trace.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=trace_fields)
        writer.writeheader()
        writer.writerows(trace_rows)
    print(f"结果行 {len(rows)}，轨迹行 {len(trace_rows)}")
    print("零发放:", all(r["spikes"] == 0 for r in rows))
    print("零L1边目标:", sorted({(r["split"], r["pair"], r["target_type"], r["cell_id"])
                              for r in rows if int(r["l1_events"]) == 0}))


if __name__ == "__main__":
    main()
