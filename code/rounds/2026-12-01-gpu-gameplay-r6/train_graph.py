"""Verify actual optimizer updates on synthetic and real fixed-endpoint graphs."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from bench import publish

DEVICE = torch.device("cuda:0")


def real_graph(r5):
    with np.load(r5 / "optic_lobe_r5_net.npz", allow_pickle=False) as z:
        actual = (z["neuron"] >= 0) & ~z["stand_in"]
        source, target = z["source"], z["target"]
        classes = z["unit_class"]
        strength = z["weight"]
        input_ids = z["input_neuron"]
        input_columns = z["input_column"]
    real_edge = actual[source] & actual[target] & (strength != 0)
    has_real_out = np.zeros(len(actual), dtype=bool)
    has_real_out[source[real_edge]] = True
    populated = np.unique(input_columns[has_real_out[input_ids]])
    with np.load(r5 / "eye_directions.npz", allow_pickle=False) as eye:
        good = np.flatnonzero(np.isin(eye["left_column"], populated))
        distance = np.abs(eye["left_az"][good] - 25) + np.abs(eye["left_el"][good])
        front_left = eye["left_column"][good[np.argsort(distance)[:12]]]
    receptors = np.unique(input_ids[np.isin(input_columns, front_left)])
    receptors = receptors[has_real_out[receptors]][:40]
    first = np.flatnonzero(np.isin(source, receptors) & real_edge)
    first_targets = np.setdiff1d(target[first], receptors)
    pool = np.r_[receptors, first_targets[:160]]
    second = np.flatnonzero(np.isin(source, pool) & real_edge)
    second_targets = np.setdiff1d(target[second], pool)
    units = np.r_[pool, second_targets[:512 - len(pool)]]
    if len(receptors) < 2 or not len(first_targets):
        raise ValueError(f"no usable real local circuit, {len(receptors)} driven inputs")
    ids = np.full(len(actual), -1)
    ids[units] = np.arange(len(units))
    edge = real_edge & (ids[source] >= 0) & (ids[target] >= 0)
    readout = np.flatnonzero(~np.isin(units, receptors))
    input_mask = np.isin(units, receptors)
    groups = classes[source[edge]].astype(np.int64) * (int(classes.max()) + 1) + classes[target[edge]]
    _, mapping = np.unique(groups, return_inverse=True)
    return ids[source[edge]], ids[target[edge]], strength[edge], mapping, input_mask, readout, units


class Graph(torch.nn.Module):
    def __init__(self, src, dst, weight, group, sensors, readout):
        super().__init__()
        for name, data, dtype in [
            ("src", src, torch.long), ("dst", dst, torch.long), ("weight", weight, torch.float32),
            ("group", group, torch.long), ("sensors", sensors, torch.float32),
            ("readout", readout, torch.long),
        ]:
            self.register_buffer(name, torch.as_tensor(data, dtype=dtype, device=DEVICE))
        self.gain = torch.nn.Parameter(torch.full((int(self.group.max()) + 1,), .25, device=DEVICE))

    def forward(self, x, coefficients=None):
        weight = self.weight * (self.gain if coefficients is None else coefficients)[self.group]
        initial = x * self.sensors
        state = initial
        for _ in range(2):
            message = torch.zeros_like(state).index_add(1, self.dst, state[:, self.src] * weight)
            state = torch.tanh(state + message)
        return state[:, self.readout]


def synthetic_graph(r5):
    import sys
    sys.path.insert(0, str(r5))
    from train_micro_graph import synthetic

    size, src, dst, n_in, n_hidden, _ = synthetic()
    return (src, dst, np.full(len(src), 0.3), np.arange(len(src)), np.arange(size) < n_in,
            np.arange(n_in + n_hidden, size), np.arange(size))


def train(payload, seed, steps):
    src, dst, weight, group, sensors, readout, _ = payload
    model = Graph(src, dst, weight, group, sensors, readout)
    opt = torch.optim.Adam(model.parameters(), lr=.04)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    device_rand = lambda *size: 2 * torch.rand(size, device=DEVICE, generator=generator) - 1
    scenario = device_rand(len(model.gain)) + 1
    training = device_rand(64, len(sensors))
    holdout = device_rand(32, len(sensors))
    assert len(sensors) >= 10 and sensors.sum() > 1 and len(src) > 10 and len(readout) > 1
    assert all(value.device == DEVICE for value in [training, holdout, *model.parameters(), *model.buffers()])
    with torch.no_grad():
        expected = model(training, scenario)
        target = model(holdout, scenario)
        before = float((model(holdout) - target).square().mean())
    original = model.gain.detach().clone()
    losses = []
    for step in range(steps):
        selected = slice((step % 8) * 8, (step % 8 + 1) * 8)
        loss = (model(training[selected]) - expected[selected]).square().mean()
        opt.zero_grad()
        loss.backward()
        assert model.gain.grad.device == DEVICE
        opt.step()
        losses.append(float(loss.detach()))
    assert torch.isfinite(model.gain).all() and torch.isfinite(model.gain.grad).all()
    with torch.no_grad():
        pred = model(holdout)
        after = float((pred - target).square().mean())
    result = {"nodes": len(sensors), "edges": len(src), "inputs": int(sensors.sum()),
              "readout_nodes": len(readout), "learnable_parameters": model.gain.numel(),
              "loss_before": before, "loss_after": after, "param_delta_max": float((model.gain.detach() - original).abs().max()),
              "gradient_device": str(model.gain.grad.device), "input_device": str(training.device),
              "parameter_device": str(model.gain.device), "steps": steps}
    return model, opt, result, losses, holdout, pred


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with (args.output / "graph_training_curve.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["graph", "step", "loss"])
        for name, load in [("micro", synthetic_graph), ("real_local", real_graph)]:
            start = time.perf_counter()
            payload = load(args.r5)
            model, opt, result, losses, input_, pred = train(payload, 61042, args.steps)
            second, _, _, second_losses, _, _ = train(payload, 61042, args.steps)
            result["reproduction_max_param_difference"] = float((second.gain - model.gain).detach().abs().max())
            result["reproduction_max_loss_difference"] = float(np.max(np.abs(np.array(losses) - second_losses)))
            checkpoint = args.output / f"{name}.pt"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "units": payload[-1].tolist(), "training_steps": args.steps}, checkpoint)
            saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
            recovered = Graph(*payload[:-1])
            recovered.load_state_dict(saved["model"])
            torch.optim.Adam(recovered.parameters(), lr=.04).load_state_dict(saved["optimizer"])
            result["reload_max_prediction_difference"] = float((recovered(input_).detach() - pred).abs().max())
            result["pass"] = (result["param_delta_max"] > 0 and result["loss_after"] < result["loss_before"] * .5
                             and result["reload_max_prediction_difference"] <= 1e-6
                             and result["reproduction_max_loss_difference"] <= 1e-6
                             and result["reproduction_max_param_difference"] <= 2e-4)
            result["seconds"] = time.perf_counter() - start
            writer.writerows([name, i+1, loss] for i, loss in enumerate(losses))
            stream.flush()
            publish(args.output, f"{name}.json", result)
            print(name, json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=range(1, 301), default=200)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    run(parser.parse_args())
