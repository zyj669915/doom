"""Replay a saved engineering turn policy on the R6 validation bank."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backend import BatchedGraded, load_r5
from game import GameBatch, layout_wad
from game_experiment import FrameEncoder, P, static_layouts
from train_game import DEVICE, evaluate, new_policy


def replay(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    target = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
    policy = new_policy(P["training_seed"])
    policy.load_state_dict(target["model"])
    net, units, directions, azimuth, _, _ = load_r5(args.r5)
    encoder = FrameEncoder(directions)
    initial = np.load(args.bench / "r5_reference_gray.npy")
    engine = BatchedGraded(net, units, azimuth, 4, initial=initial)
    settings = static_layouts(P["evaluation_seed"], 20, "evaluation")
    world = {item.name: layout_wad(item, args.output) for item in settings}
    with GameBatch(4) as arenas:
        result = evaluate(arenas, engine, encoder, settings, world, args, policy, target["input"], "replay")
    summary = json.dumps(result, indent=2)
    (args.output / "summary.json").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    parser.add_argument("--bench", type=Path, default=Path("../../runs/bench"))
    replay(parser.parse_args())
