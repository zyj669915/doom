"""A small CUDA contextual-bandit readout using game reward and frozen vision."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from backend import BatchedGraded, load_r5
from bench import publish
from game import CONTROL, LOCK, GameBatch, digest_episode, layout_wad, write_gif
from game_experiment import FrameEncoder, P, static_layouts

DEVICE = torch.device("cuda:0")
ACTIONS = torch.tensor([0., -6., 6.])
NORMALISERS = (24., 100., 40., 15., 2.)


def features(values):
    tensor = torch.as_tensor(values, dtype=torch.float32, device=DEVICE)
    scale = tensor.new_tensor(NORMALISERS)
    normalized = (tensor / scale).clamp(-5, 5)
    return torch.cat([normalized, normalized[:, :1].abs()], dim=1)


def new_policy(seed):
    torch.manual_seed(seed)
    policy = torch.nn.Sequential(torch.nn.Linear(6, 24), torch.nn.Tanh(), torch.nn.Linear(24, 3)).to(DEVICE)
    with torch.no_grad():
        policy[2].weight.zero_()
        policy[2].bias.zero_()
    return policy


def save_policy(path, policy, optimizer, condition, steps):
    with path.open("xb") as file:
        torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "input": condition,
                    "trained_environment_steps": steps}, file)


def start_batch(arenas, engine, layouts, wads, workspace):
    n = len(layouts)
    lanes = list(range(n))
    observations = arenas.call("open", [
        (i, (workspace, layout, wads[layout.name], 100)) for i, layout in enumerate(layouts)
    ])
    engine.reset()
    scores = None
    for _ in range(LOCK):
        response = arenas.call("step", [(lane, (0., 0, 0)) for lane in lanes])
        observations = {lane: value[0] for lane, value in response.items()}
        scores = {lane: value[1] for lane, value in response.items()}
    return observations, scores


def run_batch(arenas, engine, encoder, layouts, wads, workspace, policy, condition, ticks,
              learn=None, gif=None):
    observations, scores = start_batch(arenas, engine, layouts, wads, workspace)
    n = len(layouts)
    rows = [[] for _ in layouts]
    frames = []
    lane_ids = list(range(n))
    for t in range(ticks):
        begin = time.perf_counter()
        if gif is not None and t % 3 == 0:
            frames.append(observations[0].copy())
        readout = engine.tic(np.stack([encoder(observations[i]) for i in lane_ids]), condition)
        neural_features = features(readout)
        if learn is None:
            with torch.no_grad():
                chosen = policy(neural_features).argmax(dim=1)
        else:
            opt, rng, journal, offset, epsilon = learn
            chosen = policy(neural_features).detach().argmax(dim=1)
            random_selection = rng.random(n) < epsilon
            random_actions = torch.as_tensor(rng.integers(0, 3, size=n), device=DEVICE)
            chosen = torch.where(torch.as_tensor(random_selection, device=DEVICE), random_actions, chosen)
        actions = ACTIONS[chosen.cpu()].numpy()
        response = arenas.call("step", [(i, (actions[i], 0, 0)) for i in lane_ids])
        reward = []
        for lane, (observation, outcome) in response.items():
            observations[lane] = observation
            improvement = abs(scores[lane]["error_deg"]) - abs(outcome["error_deg"])
            turn_penalty = .15 if actions[lane] else 0
            bonus = .15 if abs(outcome["error_deg"]) <= 3 else 0
            # This is the environment's scoring rule. The model input stays neural.
            shaped = float(improvement / 6 - turn_penalty + bonus + outcome["reward"])
            reward.append(shaped)
            scores[lane] = outcome
            rows[lane].append(outcome | {"tic": t + 1, "turn": float(actions[lane]),
                                         "bearing": float(readout[lane, 0]), "active": int(readout[lane, 1]),
                                         "learning_reward": shaped})
        if learn is not None:
            reward = [rows[lane][-1]["learning_reward"] for lane in lane_ids]
            estimated = policy(neural_features).gather(1, chosen[:, None])[:, 0]
            target = torch.tensor(reward, dtype=torch.float32, device=DEVICE)
            loss = torch.nn.functional.smooth_l1_loss(estimated, target)
            opt.zero_grad()
            loss.backward()
            assert next(policy.parameters()).grad.device == DEVICE
            opt.step()
            torch.cuda.synchronize()
            journal.writerow({
                "input": condition, "environment_steps": offset + (t+1)*n, "loss": float(loss.detach()),
                "mean_shaped_reward": np.mean(reward), "aligned_fraction": np.mean([
                    abs(scores[i]["error_deg"]) <= 4.0 for i in lane_ids]),
                "move_left": int((actions < 0).sum()), "move_right": int((actions > 0).sum()),
                "no_turn": int((actions == 0).sum()), "tics_per_sec": n / (time.perf_counter() - begin),
                "episode_length": ticks, "hits": 0, "attack_applicable": False,
            })
    arenas.call("close", lane_ids)
    if gif is not None:
        write_gif(gif, frames)
    return [digest_episode(traces, layout) for traces, layout in zip(rows, layouts)]


def evaluate(arenas, engine, encoder, bank, wads, args, policy, condition, label):
    result = []
    name = f"{condition}_{label}"
    with (args.output / f"{name}.jsonl").open("x", encoding="utf-8") as log:
        for begin in range(0, len(bank), 4):
            batch = run_batch(arenas, engine, encoder, bank[begin:begin+4], wads, args.output,
                              policy, condition, CONTROL,
                              gif=(args.output / f"{name}.gif") if begin == 0 else None)
            for item in batch:
                log.write(json.dumps(item) + "\n")
            log.flush()
            result.extend(batch)
    return dict(success=sum(item["success"] for item in result), count=len(result),
                mean_final_error_deg=float(np.mean([item["final_error_deg"] for item in result])),
                mean_absolute_error_deg=float(np.mean([item["mean_error_deg"] for item in result])))


def run(args):
    assert json.loads(args.game_parity.read_text())["passed"]
    assert json.loads((args.bench / "parity_csr.json").read_text())["pass"]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    net, members, directions, az, _, _ = load_r5(args.r5)
    encoder = FrameEncoder(directions)
    engine = BatchedGraded(net, members, az, 4, initial=np.load(args.bench / "r5_reference_gray.npy"))
    train_seed, evaluation_seed = P["training_seed"], P["evaluation_seed"]
    development = static_layouts(train_seed, args.steps // 32, "training")
    evaluation = static_layouts(evaluation_seed, 20, "evaluation")
    map_dir = args.output / "wads"
    map_dir.mkdir()
    wads = {layout.name: layout_wad(layout, map_dir) for layout in [*development, *evaluation]}
    fields = ["input", "environment_steps", "loss", "mean_shaped_reward", "aligned_fraction",
              "move_left", "move_right", "no_turn", "tics_per_sec", "episode_length", "hits", "attack_applicable"]
    with (args.output / "training_curve.csv").open("x", newline="", encoding="utf-8") as log, GameBatch(4) as arenas:
        journal = csv.DictWriter(log, fieldnames=fields)
        journal.writeheader()
        for condition in ("neural", "shuffle", "photo"):
            policy = new_policy(train_seed)
            optimizer = torch.optim.Adam(policy.parameters(), lr=.015)
            rng = np.random.default_rng(train_seed)
            save_policy(args.output / f"{condition}_before.pt", policy, optimizer, condition, 0)
            before = evaluate(arenas, engine, encoder, evaluation, wads, args, policy, condition, "before")
            updates = 0
            for i in range(0, len(development), 4):
                run_batch(arenas, engine, encoder, development[i:i+4], wads, args.output, policy, condition, 32,
                          learn=(optimizer, rng, journal, updates, .8 - .5 * i / max(4, len(development) - 4)))
                updates += 128
                log.flush()
                if updates == args.steps // 2:
                    save_policy(args.output / f"{condition}_intermediate.pt", policy, optimizer, condition, updates)
            path = args.output / f"{condition}_after.pt"
            save_policy(path, policy, optimizer, condition, updates)
            recovered = new_policy(train_seed + 1)
            recovered.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["model"])
            assert max((a - b).abs().max().item() for a, b in zip(policy.parameters(), recovered.parameters())) == 0
            after = evaluate(arenas, engine, encoder, evaluation, wads, args, recovered, condition, "after")
            fixed = new_policy(train_seed)
            saved = torch.load(args.output / f"{condition}_before.pt", map_location=DEVICE, weights_only=True)
            fixed.load_state_dict(saved["model"])
            frozen = evaluate(arenas, engine, encoder, evaluation, wads, args, fixed, condition, "frozen")
            publish(args.output, f"{condition}.json", {
                "input": condition, "learnable_parameters": sum(p.numel() for p in policy.parameters()),
                "environment_steps": updates, "parameter_device": str(next(policy.parameters()).device),
                "gradient_device": str(next(policy.parameters()).grad.device),
                "param_delta_max": float(max((a - b).detach().abs().max().item()
                                             for a, b in zip(policy.parameters(), fixed.parameters()))),
                "before": before, "after": after, "frozen": frozen,
            })
            print(condition, before, after, frozen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=(256, 512), default=512)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    parser.add_argument("--bench", type=Path, default=Path("../../runs/bench"))
    parser.add_argument("--game-parity", type=Path, default=Path("../../runs/game_parity.json"))
    run(parser.parse_args())
