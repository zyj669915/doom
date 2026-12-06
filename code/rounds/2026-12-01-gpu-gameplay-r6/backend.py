"""R5 optic-lobe dynamics with persistent FP32 batch state."""
from pathlib import Path
import sys

import numpy as np
import torch
from flycns.dynamics.graded import GradedNetwork, GradedReference, GradedTorch

DT = 0.005
SUBSTEPS = 20


def load_r5(path: Path):
    sys.path.insert(0, str(path))
    import visual_bridge_r5

    visual_bridge_r5.ROOT = path
    with np.load(path / "optic_lobe_r5_net.npz", allow_pickle=False) as data:
        net = GradedNetwork(data["bias"], data["tau"], data["source"], data["target"],
                            data["weight"], data["input_neuron"], data["input_column"],
                            int(data["n_columns"]))
        unit_col = data["column"]
    direction, azimuth, elevation, side = visual_bridge_r5.load_eye_directions()
    return net, unit_col, direction, azimuth, elevation, side


class BatchedGraded:
    """Share the official GradedTorch matrix and keep all lane state resident."""

    def __init__(self, net, unit_col, azimuth, batch, variant="csr", initial=None):
        self.engine = GradedTorch(net, DT, device="cuda:0")
        self.device = self.engine.bias.device
        self.batch = batch
        self.matrix = self.engine._matrix() if variant == "csr" else None
        if self.matrix is None and batch != 1:
            raise ValueError("official scatter benchmark is single-lane")
        self.state = self.engine.bias[:, None].repeat(1, batch)
        self.members = self.tensor(np.flatnonzero(unit_col >= 0), torch.long)
        self.member_columns = self.tensor(unit_col[unit_col >= 0], torch.long)
        counts = np.bincount(unit_col[unit_col >= 0], minlength=net.n_columns)
        self.counts = self.tensor(np.maximum(counts, 1))[:, None]
        self.azimuth = self.tensor(azimuth)[:, None]
        self.shuffle = self.tensor(np.random.default_rng(7).permutation(net.n_columns), torch.long)
        if initial is None:
            gray = self.current(self.tensor(np.full((batch, net.n_columns), 0.5)))
            for _ in range(int(1.0 / DT) + SUBSTEPS):
                self.integrate(gray)
        else:
            self.state[:] = self.tensor(initial)[:, None]
        self.gray = self.state[:, 0].clone()

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def reset(self, lanes=None):
        if lanes is None:
            self.state[:] = self.gray[:, None]
        else:
            self.state[:, lanes] = self.gray[:, None]

    def current(self, frames):
        return torch.zeros_like(self.state).index_add_(
            0, self.engine.input_neuron, frames[:, self.engine.input_column].T,
        )

    def integrate(self, current):
        engine = self.engine
        if self.matrix is None:
            self.state = engine.step(self.state[:, 0], current[:, 0])[:, None]
        else:
            synaptic = self.matrix @ torch.relu(self.state)
            self.state = self.state + engine.rate[:, None] * (
                -self.state + engine.bias[:, None] + synaptic + current
            ) * DT
        return self.state

    def columns(self, mean):
        pool = torch.zeros((self.engine.net.n_columns, self.batch), device=self.device)
        deviation = mean[self.members] - self.gray[self.members, None]
        return pool.index_add_(0, self.member_columns, deviation) / self.counts

    def readout(self, columns):
        positive = torch.where(columns > 0.06, columns, 0)
        mass = positive.sum(dim=0)
        bearing = (positive * self.azimuth).sum(dim=0) / mass.clamp_min(1e-12)
        active = (positive > 0).sum(dim=0)
        spread = (((self.azimuth - bearing) ** 2 * positive).sum(dim=0)
                  / mass.clamp_min(1e-12)).sqrt()
        peak = torch.amax(positive, dim=0)
        return torch.stack((bearing, active, mass, spread, peak), dim=1)

    def tic_mean(self, current):
        summed = torch.zeros_like(self.state)
        for _ in range(SUBSTEPS):
            summed.add_(self.integrate(current))
        return summed / SUBSTEPS

    def tic(self, frames, control="neural"):
        intensity = self.tensor(frames)
        if control == "black":
            intensity = torch.zeros_like(intensity)
        elif control == "gray":
            intensity = torch.full_like(intensity, 0.5)
        columns = self.columns(self.tic_mean(self.current(intensity)))
        if control == "shuffle":
            columns = columns[self.shuffle]
        elif control == "photo":
            # Same 1771 channels and five statistics as the neural policy.
            columns = intensity.T - 0.5
        return self.readout(columns).cpu().numpy()


def reference_initial(net):
    engine = GradedReference(net, DT)
    state = engine.steady_state(1.0, grey=0.5)
    gray = net.column_current(np.full(net.n_columns, 0.5))
    for _ in range(SUBSTEPS):
        state = engine.step(state, gray)
    return state
