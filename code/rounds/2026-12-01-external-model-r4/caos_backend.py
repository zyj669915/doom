"""Unified neural backend interface for the Doom adapter (graded optic lobe)."""
from __future__ import annotations

import numpy as np


class NeuralBackend:
    """reset(seed) -> None; step(frame, neural_ms) -> (readout, activity dict)."""

    def __init__(self, backend="graded"):
        if backend != "graded":
            raise ValueError("only the graded optic-lobe backend is implemented in R4")
        from doom_caos_loop import GradedBackend
        self._impl = GradedBackend()

    def reset(self, seed=None):
        self._impl.reset(seed or 0)

    def step(self, frame, neural_ms=100):
        score, detail = self._impl.step(frame, neural_ms)
        return score, {"left_field": detail["left"], "right_field": detail["right"]}

    def get_activity(self, neuron_ids):
        raise NotImplementedError("per-neuron graded readout is available via GradedBackend.state")
