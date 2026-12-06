"""Capture E2 bridge and feedback currents from the official CUDA engine."""
import argparse
from pathlib import Path

import numpy as np
import torch
from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import HybridTorch, LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe

from bench import publish


class InstrumentedHybrid(HybridTorch):
    def __init__(self, network):
        super().__init__(network, device="cuda:0")
        self.bridge_trace = []
        self.feedback_trace = []

    @staticmethod
    def capture(vector, journal):
        assert vector.device.type == "cuda"
        journal.append(torch.stack([vector.abs().max(), vector.abs().mean(),
                                    torch.count_nonzero(vector).to(torch.float32)]))
        return vector

    def _bridge(self, deviation):
        return self.capture(super()._bridge(deviation), self.bridge_trace)

    def _feedback(self, rate):
        return self.capture(super()._feedback(rate), self.feedback_trace)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    graph = read_compiled(args.r5 / "compiled", verify=True)
    lobe = build_optic_lobe(graph, load_ensemble(), model=0)
    network = build_hybrid(graph, lobe, LIFParams(), bridge_gain_hz=100)
    engine = InstrumentedHybrid(network)
    frame = np.full((20, network.graded.n_columns), .5)
    frame[:15] = 1.
    result = engine.run(frame)
    bridge = torch.stack(engine.bridge_trace).cpu().numpy()
    feedback = torch.stack(engine.feedback_trace).cpu().numpy()
    assert bridge.shape == feedback.shape == (20,3)
    assert np.isfinite(bridge).all() and np.isfinite(feedback).all()
    assert (bridge[:,0] > 0).any() and (feedback[:,0] > 0).any()
    np.savez_compressed(args.output / "currents.npz", bridge=bridge, feedback=feedback, stimulus=frame)
    publish(args.output, "coupling.json", {
        "device": str(engine.bridge.device), "steps": len(frame),
        "times_nonzero_bridge": int((bridge[:,0]>0).sum()),
        "times_nonzero_feedback": int((feedback[:,0]>0).sum()),
        "first_nonzero_feedback_step_0_based": int(np.flatnonzero(feedback[:,0]>0)[0]),
        "max_bridge_before_lif_dt": float(bridge[:,0].max()),
        "max_feedback_before_bridge_gain_scale": float(feedback[:,0].max()),
        "flash_spikes": len(result.spikes.neuron_index),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    run(parser.parse_args())
