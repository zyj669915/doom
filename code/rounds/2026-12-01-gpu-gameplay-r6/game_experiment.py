"""Reproduce R5 in the new backend, then evaluate locked independent arenas."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np

from game import CONTROL, LOCK, GameBatch, Layout, digest_episode, layout_wad, write_gif


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
FEATURES = ("bearing", "active", "mass", "spread", "peak")


class FrameEncoder:
    """R5 projection with fixed eye geometry and four bilinear taps per column."""

    def __init__(self, directions):
        from visual_bridge_r5 import H, W, perspective_lookup

        u,v,self.visible = perspective_lookup(directions,W,H)
        x, y = np.floor(u).astype(int), np.floor(v).astype(int)
        right, down = np.minimum(x + 1, W - 1), np.minimum(y + 1, H - 1)
        self.x, self.y = np.array([x, right, x, right]), np.array([y, y, down, down])
        self.fx, self.fy = u - x, v - y

    def __call__(self, frame):
        a, b, c, d = frame[self.y, self.x].astype(np.float32).mean(axis=2) / 255.0
        fx, fy = self.fx, self.fy
        value = 0.5 + (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy)
                      + c * (1 - fx) * fy + d * fx * fy - 0.5)
        return np.where(self.visible,value,0.5)


class CPU:
    def __init__(self, net, members, azimuth, init):
        from backend import DT, GradedReference
        self.net, self.members, self.azimuth, self.gray = net, members, azimuth, init
        self.engine = GradedReference(net, DT)
        self.reset()

    def reset(self):
        self.state = self.gray.copy()

    def tic(self, batch, _control):
        from bench import cpu_columns
        current = self.net.column_current(batch[0])
        mean = 0
        for _ in range(20):
            self.state = self.engine.step(self.state, current)
            mean += self.state
        col = cpu_columns(mean / 20, self.gray, self.members, self.net.n_columns)
        weights = np.where(col > 0.06, col, 0)
        count = np.count_nonzero(weights)
        mass = weights.sum()
        bearing = (weights * self.azimuth).sum() / max(1e-12, mass)
        spread = ((weights * (self.azimuth - bearing) ** 2).sum() / max(1e-12, mass)) ** 0.5
        return np.array([[bearing, count, mass, spread, weights.max()]])


def static_layouts(seed, count, prefix):
    rng = np.random.default_rng(seed)
    angles = np.array([-31, -29, -27, -23, -21, -17, -15, -11, -9, -7, 7, 9, 11, 15,
                       17, 21, 23, 27, 29, 31])
    rng.shuffle(angles)
    return [Layout(f"{prefix}_{i:02d}", seed + i, float(angle),
                   width=int(rng.choice([44, 56, 68, 82, 96])),
                   background=int(rng.choice([12, 22, 42, 62])),
                   contrast=int(rng.choice([140, 170, 190])),
                   yaw=int(rng.choice([-9, -5, 0, 5, 9])),
                   target_x=int(rng.choice([352, 384, 416, 448])))
            for i, angle in enumerate(itertools.islice(itertools.cycle(angles), count))]


def layouts_for(experiment):
    if experiment.startswith("r5_"):
        return [Layout(f"r5_{angle:+d}", 9001 + (i % 2), angle)
                for i, angle in enumerate(P["r5_angles"])]
    if experiment == "static":
        return static_layouts(P["static_seed"], P["static_episodes_per_control"], "holdout")
    if experiment.startswith("motion_"):
        kinds = ["left", "right"] if experiment == "motion_simple" else ["return", "random", "occlusion"]
        return [Layout(f"motion_{mode}_{i}", P["motion_seed"] + 10 * j + i, angle, 35,
                       target_x=340, mode=f"motion_{mode}")
                for j, mode in enumerate(kinds) for i, angle in enumerate([-13, 0, 13])]
    if experiment == "attack":
        return [Layout(name, 61038 + i, angle, width=35, target_x=300, mode=mode, target=target)
                for i, (name, angle, mode, target) in enumerate([
                    ("center", 0, "attack", True), ("left", -22, "attack", True),
                    ("right", 22, "attack", True), ("absent", 0, "attack", False),
                    ("blink", 0, "blink", True)])]
    if experiment == "move":
        return [Layout(name, 61039 + i, angle, target_x=384, mode="move", target=target, obstacle=obs)
                for i, (name, angle, target, obs) in enumerate([
                    ("center", 0, True, False), ("left", -22, True, False), ("right", 22, True, False),
                    ("absent", 0, False, False), ("obstacle", 0, True, True),
                ])]
    if experiment == "move_safe":
        return [Layout(name, 61139 + i, angle, width, target_x=x, mode="move_safe", target=target,
                       obstacle=obstacle)
                for i, (name, angle, width, x, target, obstacle) in enumerate([
                    ("new_center", 0, 68, 352, True, False), ("new_left", -16, 63, 416, True, False),
                    ("new_right", 16, 72, 400, True, False), ("new_absent", 0, 68, 384, False, False),
                    ("new_obstacle", 0, 65, 400, True, True),
                ])]
    if experiment == "combined":
        return [Layout(f"combined_{i}", 61040 + i, angle, 35, target_x=360, mode="combined")
                for i, angle in enumerate([-22, -12, 0, 12, 22])]
    raise ValueError(experiment)


def policy(features, mode, previous, control):
    bearing, active, mass, spread, _ = features
    if control == "zero":
        return 0., 0, 0
    if control == "always_fire":
        return 0., 1, 0
    if control == "move_probe":
        return 0., 0, 24 if mode in ("move_safe", "combined") else 1
    if control == "random":
        return float(previous.uniform(-6, 6)), int(previous.random() < .15), 24 * int(previous.random() < .3)
    turn = float(np.clip(-P["r5_gain"] * bearing, -6, 6))
    present = active >= 2 and mass >= 0.25
    if mode in ("attack", "blink", "combined") and control != "turn_only":
        fire = int(present and abs(bearing) <= 2.0 and previous >= 2)
        if mode == "combined":
            fire *= int(spread >= 4.7)
    else:
        fire = 0
    forward = int(mode in ("move", "combined") and control != "turn_only" and present
                  and abs(bearing) <= 4 and spread < 13 and active < 190)
    if mode in ("move_safe", "combined") and control != "turn_only":
        stop_width = 8.0 if mode == "move_safe" else 6.5
        forward = (int(np.clip(12 + 2.0 * (stop_width - spread), 12, 24))
                   if present and abs(bearing) <= 4 and spread < stop_width and active < 130 else 0)
    return turn, fire, forward


def episode_batch(args, settings, arenas, engine, encoder, wads, traces=True, random_gif=False):
    n = len(settings)
    observations = arenas.call("open", [(i, (args.output, layout, wads[layout.name], args.timeout))
                                        for i, layout in enumerate(settings)])
    from visual_bridge_r5 import frame_to_columns
    if not args.bridge_checked:
        baseline = frame_to_columns(observations[0], args.direction)
        assert np.array_equal(baseline, encoder(observations[0]))
        args.bridge_checked = True
    engine.reset()
    frames_out = [[] for _ in settings]
    logs = [[] for _ in settings]
    streak = np.zeros(n, dtype=int)
    randoms = [np.random.default_rng(layout.seed + 97) for layout in settings]
    timings = []
    all_lanes = list(range(n))
    active = all_lanes[:]
    for k in range(LOCK + args.control_tics):
        old = time.perf_counter()
        if k < LOCK:
            readout = np.zeros((engine.batch if hasattr(engine, "batch") else 1, 5))
            encoded = old
            inferred = old
        else:
            inputs = np.full((getattr(engine, "batch", 1), len(args.direction)), 0.5)
            for lane in active:
                inputs[lane] = encoder(observations[lane])
            encoded = time.perf_counter()
            neural_control = args.condition if args.condition in ("black", "gray", "shuffle", "photo") else "neural"
            readout = engine.tic(inputs, neural_control)
            inferred = time.perf_counter()
        movements = []
        for lane in active:
            bearing, count, mass, *_ = readout[lane]
            streak[lane] = streak[lane] + 1 if abs(bearing) <= 2.0 and count >= 2 and mass >= .25 else 0
            action = ((0., 0, 0) if k < LOCK else
                      policy(readout[lane], settings[lane].mode,
                             randoms[lane] if args.condition == "random" else streak[lane], args.condition))
            movements.append((lane, action))
            if traces and (args.gif_all or lane == 0 or random_gif) and k % 3 == 0:
                frames_out[lane].append(observations[lane].copy())
        dispatched = time.perf_counter()
        response = arenas.call("step", movements)
        advanced = time.perf_counter()
        for lane, action in movements:
            observation, score = response[lane]
            observations[lane] = observation
            if k >= LOCK:
                row = dict(tic=k + 1, turn=action[0], attack=action[1], forward=action[2])
                row.update({name: float(value) for name, value in zip(FEATURES, readout[lane])})
                row.update(score)
                logs[lane].append(row)
        active = [lane for lane in active if not response[lane][1]["finished"] and observations[lane] is not None]
        if k >= LOCK:
            timings.append(dict(lanes=len(movements), vision_ms=(encoded - old) * 1000,
                                neural_ms=(inferred - encoded) * 1000, action_ms=(dispatched - inferred) * 1000,
                                process_step_obs_ms=(advanced - dispatched) * 1000, e2e_ms=(advanced - old) * 1000))
        if not active:
            break
    arenas.call("close", all_lanes)
    if not traces:
        return [], timings
    result = []
    for lane, layout in enumerate(settings):
        record = digest_episode(logs[lane], layout)
        result.append(record)
        if frames_out[lane]:
            write_gif(args.output / f"{args.condition}_{layout.name}.gif", frames_out[lane])
    return result, timings


def run(args):
    import torch
    from backend import BatchedGraded, load_r5

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    maps = args.output / "wads"
    maps.mkdir()
    data = load_r5(args.r5)
    net, members, args.direction, az, _, _ = data
    encoder = FrameEncoder(args.direction)
    args.bridge_checked = False
    init = np.load(args.bench / "r5_reference_gray.npy")
    if args.experiment == "benchmark":
        filename = args.output / "gameplay_performance.csv"
        with filename.open("x", newline="") as stream:
            fieldnames = ["batch", "rep", "tic", "lanes", "vision_ms", "neural_ms", "action_ms",
                          "process_step_obs_ms", "e2e_ms"]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            args.condition = "neural"
            for batch in P["game_batches"]:
                engine = BatchedGraded(net, members, az, batch, initial=init)
                settings = [Layout(f"game_b{batch}_{i}", 66000 + i, -17 if i % 2 else 17)
                            for i in range(batch)]
                wads = {layout.name: layout_wad(layout, maps, args.acc) for layout in settings}
                with GameBatch(batch) as arenas:
                    for rep in range(4):
                        _, timings = episode_batch(args, settings, arenas, engine, encoder, wads, traces=False)
                        if rep:
                            writer.writerows(row | {"batch": batch, "rep": rep, "tic": i+1}
                                             for i, row in enumerate(timings))
                            stream.flush()
                print("benchmark", batch, "complete", flush=True)
        return
    settings = layouts_for(args.experiment)
    wads = {layout.name: layout_wad(layout, maps, args.acc) for layout in settings}
    if args.experiment == "r5_cpu":
        engine = CPU(net, members, az, init)
        args.batch = 1
    else:
        engine = BatchedGraded(net, members, az, args.batch, initial=init)
    conditions = args.conditions.split(",")
    with GameBatch(args.batch) as arenas:
        for condition in conditions:
            args.condition = condition
            with (args.output / f"{condition}.jsonl").open("x", encoding="utf-8") as log:
                for i in range(0, len(settings), args.batch):
                    episodes, _ = episode_batch(args, settings[i:i+args.batch], arenas, engine, encoder, wads)
                    for row in episodes:
                        log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
            print(args.experiment, condition, len(settings), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["r5_cpu", "r5_cuda", "static", "benchmark",
                                                "motion_simple", "motion_complex", "attack", "move", "move_safe",
                                                "combined"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path(os.environ.get(
        "R6_R5", "/root/doom/diagnostics/2026-12-01-full-vision-r5")))
    parser.add_argument("--bench", type=Path, default=Path("../../runs/bench"))
    parser.add_argument("--acc", type=Path, default=Path("/root/doom-r6/.r6-acc/acc"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--control-tics", type=int, default=CONTROL)
    parser.add_argument("--timeout", type=int, default=100)
    parser.add_argument("--conditions", default="neural")
    parser.add_argument("--gif-all", action="store_true")
    run(parser.parse_args())
