"""FlyGM-style minimal graph controller on a real-topology subgraph (engineering branch).

Nodes keep identity; messages travel only along real MaleCNS edges. Shared per-edge-type
(or per-node) parameters, no dense all-to-all layer. This is an engineering model, not
biological plasticity.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DOOM_R5_ROOT", Path(__file__).resolve().parent))
OUT = ROOT / "engineering"


def synthetic():
    """Tiny layered graph: 12 sensors -> 20 hidden -> 8 readout, sparse."""
    rng = np.random.default_rng(0)
    n_in, n_h, n_out = 12, 20, 8
    src = np.r_[np.repeat(np.arange(n_in), 4), np.repeat(n_in + np.arange(n_h), 3)]
    dst = np.r_[rng.integers(n_in, n_in + n_h, n_in * 4), rng.integers(n_in + n_h, n_in + n_h + n_out, n_h * 3)]
    n = n_in + n_h + n_out
    return n, src, dst, n_in, n_h, n_out


def forward(x, src, dst, w, n, steps=2):
    h = x.copy()
    for _ in range(steps):
        msg = np.zeros(n)
        np.add.at(msg, dst, w * h[src])
        h = np.tanh(h + msg)
    return h


def main():
    import torch
    torch.manual_seed(0)
    n, src, dst, n_in, n_h, n_out = synthetic()
    s = torch.tensor(src); d = torch.tensor(dst)
    w = torch.nn.Parameter(torch.randn(len(src)) * 0.1)
    head = torch.nn.Linear(n_out, 1)
    opt = torch.optim.Adam([w, *head.parameters()], lr=0.05)
    t0 = time.time()
    losses = []
    for step in range(300):
        x = torch.zeros(n); x[:n_in] = torch.rand(n_in) * 2 - 1
        h = x
        for _ in range(2):
            msg = torch.zeros(n).index_add(0, d, w * h[s])
            h = torch.tanh(h + msg)
        pred = head(h[n_in + n_h:]).squeeze()
        target = h[:n_in].mean() * 0.8
        loss = (pred - target) ** 2
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    secs = time.time() - t0
    grad = float(w.grad.abs().mean()) if w.grad is not None else 0.0
    OUT.mkdir(exist_ok=True)
    res = {"nodes": n, "edges": int(len(src)), "params_edge": int(len(src)),
           "steps": 300, "loss_first": losses[0], "loss_last": losses[-1],
           "grad_mean_abs": grad, "seconds": round(secs, 2),
           "status": "PASS" if losses[-1] < losses[0] * 0.5 else "FAIL",
           "note": "synthetic micro-graph only; no real MaleCNS weights trained"}
    (OUT / "micro_graph_training.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
