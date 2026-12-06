"""Measure and compare the original CPU solver, stock CUDA, and CUDA CSR."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from backend import BatchedGraded, DT, GradedReference, load_r5, reference_initial


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())


def publish(where, name, data):
    with (where / name).open("x", encoding="utf-8") as target:
        json.dump(data, target, indent=2, allow_nan=False)
        target.write("\n")


def comparison(reference, result):
    diff = np.abs(reference - result)
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                over_r6=int(np.count_nonzero(diff > P["max_state_abs"])),
                over_flyvis_1e5=int(np.count_nonzero(diff > 1e-5)),
                finite=bool(np.isfinite(result).all()), n=diff.size)


def cpu_columns(v, gray, members, n):
    selected = members >= 0
    return (np.bincount(members[selected], weights=(v - gray)[selected], minlength=n)
            / np.maximum(np.bincount(members[selected], minlength=n), 1))


def cpu_bearing(columns, az):
    thresholded = np.where(columns > 0.06, columns, 0)
    return float((thresholded * az).sum() / max(1e-12, thresholded.sum()))


def fixtures(r5, data, output):
    from visual_bridge_r5 import frame_to_columns
    import render_panel_r5

    render_panel_r5.WAD_DIR = output / "benchmark_wads"
    _, _, directions, az, _, side = data
    n = len(az)
    gray = np.full(n, 0.5)
    left = np.where(side == 1, 1.0, 0.5)
    right = np.where(side == 2, 1.0, 0.5)
    panels = []
    for angle in [-24, 24]:
        game = render_panel_r5.PanelRenderer(9001, angle)
        try:
            for _ in range(7):
                game.act(0)
            panels.append(frame_to_columns(game.pixels(), directions))
        finally:
            game.close()
    frames = {
        "one_step_eye": np.array([left]),
        "gray": np.repeat(gray[None], 20, axis=0),
        "left_eye": np.repeat(left[None], 20, axis=0),
        "right_eye": np.repeat(right[None], 20, axis=0),
        "flash": np.repeat(gray[None], 20, axis=0),
        "r5_left_panel": np.repeat(panels[0][None], 20, axis=0),
        "r5_right_panel": np.repeat(panels[1][None], 20, axis=0),
        "continuous_panels": np.repeat(np.array([gray, *panels, gray, *panels]), 20, axis=0),
    }
    frames["flash"][5:10] = 1
    np.savez_compressed(output / "parity_stimuli.npz", **frames)
    return frames


def validate(engine, ref, state, conditions, members, az):
    checks = {}
    for name, conditions_frames in conditions.items():
        engine.reset()
        actual = []
        expected = []
        v = state.copy()
        for frame in conditions_frames:
            v = ref.step(v, ref.column_current(frame))
            expected.append(v)
            actual.append(engine.integrate(engine.current(engine.tensor(frame[None]))).clone())
        actual = torch.cat(actual, dim=1).T.cpu().numpy()
        expected = np.asarray(expected)
        check = comparison(expected, actual)
        angles = []
        for start in range(0, len(actual), 20):
            mean_ref = expected[start:start + 20].mean(axis=0)
            mean_gpu = engine.tensor(actual[start:start + 20].mean(axis=0)[:, None])
            ref_angle = cpu_bearing(cpu_columns(mean_ref, state, members, len(az)), az)
            gpu_angle = float(engine.readout(engine.columns(mean_gpu))[0, 0].item())
            angles.append(abs(gpu_angle - ref_angle))
        check["max_bearing_error_deg"] = max(angles)
        check["pass"] = (check["finite"] and check["over_r6"] == 0 and
                         check["mean_abs"] <= P["mean_state_abs"] and
                         max(angles) <= P["max_bearing_deg"])
        checks[name] = check
    return checks


def measure(row_sink, backend, batch, item, function, synchronize, reps=3, prepare=None):
    if prepare:
        prepare()
    function()
    synchronize()
    for repetition in range(1, reps + 1):
        if prepare:
            prepare()
        synchronize()
        started = time.perf_counter()
        cpu_started = time.process_time()
        function()
        synchronize()
        elapsed = time.perf_counter() - started
        row_sink.writerow({
            "backend": backend, "batch": batch, "item": item, "rep": repetition,
            "wall_ms": elapsed * 1000, "process_cpu_ms": (time.process_time() - cpu_started) * 1000,
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20 if backend != "cpu_numpy" else 0,
            "aggregate_tic_s": batch / elapsed if item in ("tic_neural", "tic_with_readout") else "",
        })


def run(output, r5):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    probe = torch.Generator(device="cuda").manual_seed(61028)
    x = torch.randn((1024, 1024), generator=probe, device="cuda", requires_grad=True)
    loss = (x @ x.T).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(x.grad).all().item()
    publish(output, "cuda_probe.json", {
        "torch": torch.__version__, "runtime": torch.version.cuda,
        "name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "arch": torch.cuda.get_arch_list(), "free_total_bytes": torch.cuda.mem_get_info(),
        "value": loss.item(), "gradient_device": str(x.grad.device),
        "forward_device": str(loss.device), "finite_gradient": True,
    })
    del x, loss
    data = load_r5(r5)
    net, members, _, az, _, _ = data
    conditions = fixtures(r5, data, output)
    reference = GradedReference(net, DT)
    init = reference_initial(net)
    np.save(output / "r5_reference_gray.npy", init)
    current = reference.column_current(conditions["r5_left_panel"][0])
    publish(output, "network.json", {"neurons": net.n, "edges": len(net.weight),
                                     "columns": net.n_columns, "ordered_edge_weight_dtype": str(net.weight.dtype)})
    with (output / "performance.csv").open("x", newline="", encoding="utf-8") as stream:
        rows = csv.DictWriter(stream, fieldnames=["backend", "batch", "item", "rep", "wall_ms",
                                                 "process_cpu_ms", "peak_gpu_mib", "aggregate_tic_s"])
        rows.writeheader()
        measure(rows, "cpu_numpy", 1, "step", lambda: reference.step(init, current), lambda: None)

        def cpu_tic():
            state = init
            for _ in range(20):
                state = reference.step(state, current)
            return state

        measure(rows, "cpu_numpy", 1, "tic_neural", cpu_tic, lambda: None)
        stream.flush()
        for variant in ["scatter", "csr"]:
            engine = BatchedGraded(net, members, az, 1, variant=variant)
            checks = validate(engine, reference, init, conditions, members, az)
            checks["warmup"] = comparison(init, engine.gray.cpu().numpy())
            passed = (checks["warmup"]["max_abs"] <= P["max_state_abs"] and
                      checks["warmup"]["mean_abs"] <= P["mean_state_abs"] and
                      all(check["pass"] for key, check in checks.items() if key != "warmup"))
            publish(output, f"parity_{variant}.json", {"pass": passed, "checks": checks})
            if not passed:
                raise RuntimeError(f"{variant} failed locked R6 parity")
            del engine

        for variant, batches in [("scatter", [1]), ("csr", P["neural_batches"])]:
            for batch in batches:
                torch.cuda.reset_peak_memory_stats()
                engine = BatchedGraded(net, members, az, batch, variant=variant, initial=init)
                inputs = np.stack([conditions["r5_left_panel" if i % 2 == 0 else "r5_right_panel"][0]
                                   for i in range(batch)])
                frames = engine.tensor(inputs)
                injected = engine.current(frames)
                sync = torch.cuda.synchronize
                name = f"cuda_{variant}"

                def neural_tic():
                    for _ in range(20):
                        engine.integrate(injected)

                measure(rows, name, batch, "step", lambda: engine.integrate(injected), sync, prepare=engine.reset)
                measure(rows, name, batch, "h2d", lambda: engine.tensor(inputs), sync)
                measure(rows, name, batch, "tic_neural", neural_tic, sync, prepare=engine.reset)
                engine.reset()
                mean = engine.tic_mean(injected)
                measure(rows, name, batch, "readout_gpu", lambda: engine.readout(engine.columns(mean)), sync)
                values = engine.readout(engine.columns(mean))
                measure(rows, name, batch, "d2h", values.cpu, sync)
                measure(rows, name, batch, "tic_with_readout", lambda: engine.tic(inputs), sync, prepare=engine.reset)
                stream.flush()
                print(name, batch, "bench complete", flush=True)
                if variant == "csr":
                    scalar = BatchedGraded(net, members, az, 1, initial=init)
                    engine.reset()
                    with torch.inference_mode():
                        actual = engine.tic(inputs)
                        expected = []
                        for selector in [0, min(1, batch - 1)]:
                            scalar.reset()
                            expected.append(scalar.tic(inputs[selector:selector + 1])[0])
                        lanes = engine.state.clone()
                        engine.reset([0])
                        delta = float((lanes[:, 1:] - engine.state[:, 1:]).abs().max().item()) if batch > 1 else 0
                        state_reset = torch.equal(engine.state[:, 0], engine.gray)
                    max_bearing = max(abs(expected[0][0] - actual[0, 0]),
                                      abs(expected[1][0] - actual[min(1, batch - 1), 0]))
                    result = dict(bearing_max_abs_deg=float(max_bearing),
                                  untouched_lane_max_abs=delta, lane_reset_exact=state_reset,
                                  passed=bool(state_reset and delta == 0 and max_bearing <= P["max_bearing_deg"]))
                    publish(output, f"batch_isolation_{batch}.json", result)
                    assert result["passed"], result
                    if batch == 1:
                        from torch.profiler import ProfilerActivity, profile, record_function

                        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                            with record_function("r6_csr_tic"):
                                engine.tic(inputs)
                                sync()
                        (output / "torch_profiler.txt").write_text(
                            profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=20),
                            encoding="utf-8",
                        )
                        profiler.export_chrome_trace(str(output / "torch_profile.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path(os.environ.get(
        "R6_R5", "/root/doom/diagnostics/2026-12-01-full-vision-r5")))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode(False):
        run(args.output, args.r5)
